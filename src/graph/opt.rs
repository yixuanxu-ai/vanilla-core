//! Graph optimization into vanilla's fused op set.
//!
//! * `Gemm`/`MatMul` with a constant weight -> `Linear` (`w: [out, in]`).
//! * `BatchNorm` after a conv (whose output nothing else reads) is folded into the conv's
//!   weights and bias, in f64; any other `BatchNorm` becomes a per-channel `Affine`.
//! * `Add(conv(..), r)` -> the conv takes `r` as a residual input.
//! * ReLU / ReLU6 / LeakyReLU / `Clip(0, inf)` move into the conv's or linear's activation,
//!   and a ReLU after an `Affine` into its `relu` flag.
//! * Unused weights are dropped.
//!
//! Optimizing an optimized graph changes nothing. Every rewrite is exact up to the f32
//! rounding of the folded weights (computed in f64 and rounded once).

use super::{Act, Graph, Node, Op};
use crate::tensor::Tensor;
use std::collections::{HashMap, HashSet};

type Result<T> = std::result::Result<T, String>;

fn transpose2(t: &Tensor) -> Tensor {
    let (r, c) = (t.dim(0), t.dim(1));
    let mut o = Tensor::empty([c, r]);
    let (s, d) = (t.data(), o.data_mut());
    for i in 0..r {
        for j in 0..c {
            d[j * r + i] = s[i * c + j];
        }
    }
    o
}

/// The fused activation an op stands for, if any.
pub fn act_of(op: &Op) -> Option<Act> {
    match op {
        Op::Relu => Some(Act::Relu),
        Op::LeakyRelu { alpha } => Some(Act::LeakyRelu(*alpha)),
        Op::Clip { min, max } if *min == 0.0 && *max == 6.0 => Some(Act::Relu6),
        Op::Clip { min, max } if *min == 0.0 && *max == f32::INFINITY => Some(Act::Relu),
        _ => None,
    }
}

struct W {
    map: HashMap<String, Tensor>,
    order: Vec<String>,
    n: usize,
}

impl W {
    fn get(&self, name: &str, node: &str) -> Result<Tensor> {
        self.map.get(name).cloned().ok_or_else(|| format!("{node}: input {name:?} must be a weight"))
    }
    fn is(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }
    /// Add a derived weight under a fresh name.
    fn add(&mut self, base: &str, t: Tensor) -> String {
        let mut name = base.to_string();
        while self.map.contains_key(&name) {
            self.n += 1;
            name = format!("{base}~{}", self.n);
        }
        self.map.insert(name.clone(), t);
        self.order.push(name.clone());
        name
    }
}

/// Is `name` a constant holding the single value `v` (to within 1 ulp-ish)?
fn is_scalar(w: &W, name: &str, v: f32) -> bool {
    w.map.get(name).is_some_and(|t| t.numel() == 1 && (t.data()[0] - v).abs() <= v.abs() * 2e-7)
}

/// Match `Mul(Mul(x, Add(Erf(Div(x, sqrt2)), 1)), 0.5)` in any operand order (also with the
/// 0.5 applied first) ending at `me`; returns `x` and the nodes to delete.
fn match_gelu(me: &Node, nodes: &[Option<Node>], producer: &HashMap<String, usize>, uses: &HashMap<String, usize>, w: &W) -> Option<(String, Vec<usize>)> {
    let single = |v: &str| uses.get(v).copied() == Some(1);
    let prod = |v: &str, op: &Op| -> Option<(usize, &Node)> {
        let &p = producer.get(v)?;
        let n = nodes[p].as_ref()?;
        (n.op == *op && single(v)).then_some((p, n))
    };
    let split = |n: &Node, f: &dyn Fn(&str) -> bool| -> Option<(String, String)> {
        let (a, b) = (&n.inputs[0], &n.inputs[1]);
        if f(b) {
            Some((a.clone(), b.clone()))
        } else if f(a) {
            Some((b.clone(), a.clone()))
        } else {
            None
        }
    };
    // me = Mul(u, 0.5) where u = Mul(x, add) ; or me = Mul(x', add) where x' = Mul(x, 0.5)
    let (u, _) = split(me, &|s| is_scalar(w, s, 0.5))?;
    let (pu, un) = prod(&u, &Op::Mul)?;
    for k in 0..2 {
        let (x, add) = (&un.inputs[k], &un.inputs[1 - k]);
        let Some((pa, an)) = prod(add, &Op::Add) else { continue };
        let Some((erf_out, _)) = split(an, &|s| is_scalar(w, s, 1.0)) else { continue };
        let Some((pe, en)) = prod(&erf_out, &Op::Erf) else { continue };
        let Some((pd, dn)) = prod(&en.inputs[0], &Op::Div) else { continue };
        if &dn.inputs[0] == x && is_scalar(w, &dn.inputs[1], std::f32::consts::SQRT_2) {
            return Some((x.clone(), vec![pu, pa, pe, pd]));
        }
    }
    None
}

pub fn optimize(g: &Graph) -> Result<Graph> {
    g.validate()?;
    let mut w = W { map: g.weights.iter().cloned().collect(), order: g.weights.iter().map(|(n, _)| n.clone()).collect(), n: 0 };
    let mut nodes: Vec<Option<Node>> = Vec::with_capacity(g.nodes.len());

    // 1. canonical forms: convs always carry a bias; constant-weight Gemm/MatMul -> Linear
    for n in &g.nodes {
        if n.outputs.len() != 1 {
            return Err(format!("{}: {} outputs (only single-output nodes are supported)", n.name, n.outputs.len()));
        }
        let mut n = n.clone();
        match n.op.clone() {
            Op::Conv { .. } => {
                if n.inputs.len() < 2 {
                    return Err(format!("{}: conv needs a weight", n.name));
                }
                let wt = w.get(&n.inputs[1], &n.name)?;
                if n.inputs.len() < 3 || n.inputs[2].is_empty() {
                    let b = w.add(&format!("{}.bias", n.name), Tensor::zeros([wt.dim(0)]));
                    n.inputs.truncate(2);
                    n.inputs.push(b);
                }
            }
            Op::ConvTranspose { .. } => {
                let wt = w.get(&n.inputs[1], &n.name)?;
                if wt.ndim() != 4 {
                    return Err(format!("{}: transposed conv weight must be 4-d", n.name));
                }
                if n.inputs.len() < 3 || n.inputs[2].is_empty() {
                    let b = w.add(&format!("{}.bias", n.name), Tensor::zeros([wt.dim(1)]));
                    n.inputs.truncate(2);
                    n.inputs.push(b);
                }
            }
            Op::Gemm { alpha, beta, trans_a: false, trans_b } if alpha == 1.0 && w.map.get(&n.inputs[1]).is_some_and(|t| t.ndim() == 2) => {
                let b0 = w.get(&n.inputs[1], &n.name)?;
                let out = if trans_b { b0.dim(0) } else { b0.dim(1) };
                let c = n.inputs.get(2).filter(|s| !s.is_empty()).cloned();
                let bias_ok = match &c {
                    None => true,
                    Some(c) => beta == 1.0 && w.map.get(c).is_some_and(|t| t.numel() == out),
                };
                if bias_ok {
                    let wn = if trans_b { n.inputs[1].clone() } else { w.add(&format!("{}.weight", n.name), transpose2(&b0)) };
                    let mut ins = vec![n.inputs[0].clone(), wn];
                    if let Some(c) = c {
                        let ct = w.get(&c, &n.name)?;
                        ins.push(if ct.ndim() == 1 { c } else { w.add(&format!("{}.bias", n.name), ct.reshape(&[out])) });
                    }
                    n.op = Op::Linear { act: Act::None };
                    n.inputs = ins;
                }
            }
            Op::MatMul if w.map.get(&n.inputs[1]).is_some_and(|t| t.ndim() == 2) => {
                let t = transpose2(&w.get(&n.inputs[1], &n.name)?);
                n.inputs[1] = w.add(&format!("{}.weight", n.name), t);
                n.op = Op::Linear { act: Act::None };
            }
            _ => {}
        }
        nodes.push(Some(n));
    }

    // 2. fusion
    let mut uses: HashMap<String, usize> = HashMap::new();
    for n in nodes.iter().flatten() {
        for i in &n.inputs {
            *uses.entry(i.clone()).or_default() += 1;
        }
    }
    for o in &g.outputs {
        *uses.entry(o.clone()).or_default() += 1;
    }
    let mut producer: HashMap<String, usize> = HashMap::new();
    for i in 0..nodes.len() {
        let me = nodes[i].clone().unwrap();
        // the producer of input k, if this node is its only reader
        let prod = |k: usize, nodes: &[Option<Node>]| -> Option<usize> {
            let v = me.inputs.get(k)?;
            let &p = producer.get(v)?;
            (uses.get(v).copied() == Some(1) && nodes[p].is_some()).then_some(p)
        };
        let mut absorbed = None;
        // x * 0.5 * (1 + erf(x / sqrt(2))) (PyTorch's GELU export below opset 20) -> gelu(x)
        if me.op == Op::Mul {
            if let Some((x, dead)) = match_gelu(&me, &nodes, &producer, &uses, &w) {
                for d in dead {
                    nodes[d] = None;
                }
                let n = nodes[i].as_mut().unwrap();
                n.op = Op::Gelu;
                n.inputs = vec![x];
                producer.insert(n.outputs[0].clone(), i);
                continue;
            }
        }
        // x * sigmoid(x) -> silu(x); x * hardsigmoid(x) (torch's 1/6, 1/2) -> hardswish(x)
        if me.op == Op::Mul {
            let mut gate = None;
            for k in 0..2 {
                if let Some(p) = prod(k, &nodes) {
                    let pn = nodes[p].as_ref().unwrap();
                    let x = &me.inputs[1 - k];
                    let hs = matches!(pn.op, Op::HardSigmoid { alpha, beta } if (alpha - 1.0 / 6.0).abs() < 1e-7 && beta == 0.5);
                    if (pn.op == Op::Sigmoid || hs) && &pn.inputs[0] == x {
                        gate = Some((p, if hs { Op::HardSwish } else { Op::Silu }, x.clone()));
                        break;
                    }
                }
            }
            if let Some((p, op, x)) = gate {
                nodes[p] = None;
                let n = nodes[i].as_mut().unwrap();
                n.op = op;
                n.inputs = vec![x];
                producer.insert(n.outputs[0].clone(), i);
                continue;
            }
        }
        match &me.op {
            Op::BatchNorm { eps } => {
                if me.inputs.len() != 5 {
                    return Err(format!("{}: BatchNorm needs 5 inputs", me.name));
                }
                let t: Vec<Tensor> = me.inputs[1..].iter().map(|s| w.get(s, &me.name)).collect::<Result<_>>()?;
                let c = t[0].numel();
                let s: Vec<f64> = (0..c).map(|i| t[0].data()[i] as f64 / (t[3].data()[i] as f64 + *eps as f64).sqrt()).collect();
                if let Some(p) = prod(0, &nodes) {
                    let pn = nodes[p].as_mut().unwrap();
                    if let Op::Conv { act: Act::None, .. } = pn.op {
                        let (cw, cb) = (w.get(&pn.inputs[1], &pn.name)?, w.get(&pn.inputs[2], &pn.name)?);
                        if pn.inputs.len() == 3 && cw.dim(0) == c {
                            let per = cw.numel() / c;
                            let (mut fw, mut fb) = (cw.clone(), cb.clone());
                            {
                                let (wd, bd) = (fw.data_mut(), fb.data_mut());
                                for ch in 0..c {
                                    for v in &mut wd[ch * per..(ch + 1) * per] {
                                        *v = (*v as f64 * s[ch]) as f32;
                                    }
                                    bd[ch] = ((cb.data()[ch] as f64 - t[2].data()[ch] as f64) * s[ch] + t[1].data()[ch] as f64) as f32;
                                }
                            }
                            let name = pn.name.clone();
                            pn.inputs[1] = w.add(&format!("{name}.weight"), fw);
                            pn.inputs[2] = w.add(&format!("{name}.bias"), fb);
                            absorbed = Some(p);
                        }
                    } else if let Op::ConvTranspose { act: Act::None, .. } = pn.op {
                        // w: [cin, cout, kh, kw]: the output channel is axis 1. The bias-only border (negative crop)
                        // goes through the batch norm as the folded bias does.
                        let (cw, cb) = (w.get(&pn.inputs[1], &pn.name)?, w.get(&pn.inputs[2], &pn.name)?);
                        if pn.inputs.len() == 3 && cw.ndim() == 4 && cw.dim(1) == c {
                            let k = cw.dim(2) * cw.dim(3);
                            let (mut fw, mut fb) = (cw.clone(), cb.clone());
                            {
                                let (wd, bd) = (fw.data_mut(), fb.data_mut());
                                for ci in 0..cw.dim(0) {
                                    for ch in 0..c {
                                        for v in &mut wd[(ci * c + ch) * k..(ci * c + ch + 1) * k] {
                                            *v = (*v as f64 * s[ch]) as f32;
                                        }
                                    }
                                }
                                for ch in 0..c {
                                    bd[ch] = ((cb.data()[ch] as f64 - t[2].data()[ch] as f64) * s[ch] + t[1].data()[ch] as f64) as f32;
                                }
                            }
                            let name = pn.name.clone();
                            pn.inputs[1] = w.add(&format!("{name}.weight"), fw);
                            pn.inputs[2] = w.add(&format!("{name}.bias"), fb);
                            absorbed = Some(p);
                        }
                    }
                }
                if absorbed.is_none() {
                    let scale = Tensor::from_vec(s.iter().map(|&v| v as f32).collect(), vec![c]);
                    let shift = Tensor::from_vec((0..c).map(|i| (t[1].data()[i] as f64 - t[2].data()[i] as f64 * s[i]) as f32).collect(), vec![c]);
                    let n = nodes[i].as_mut().unwrap();
                    let sc = w.add(&format!("{}.scale", n.name), scale);
                    let sh = w.add(&format!("{}.shift", n.name), shift);
                    n.op = Op::Affine { relu: false };
                    n.inputs = vec![n.inputs[0].clone(), sc, sh];
                }
            }
            Op::Add if !w.is(&me.inputs[0]) && !w.is(&me.inputs[1]) => {
                for k in 0..2 {
                    if let Some(p) = prod(k, &nodes) {
                        let pn = nodes[p].as_mut().unwrap();
                        if matches!(pn.op, Op::Conv { act: Act::None, .. }) && pn.inputs.len() == 3 {
                            pn.inputs.push(me.inputs[1 - k].clone());
                            absorbed = Some(p);
                            break;
                        }
                    }
                }
            }
            op if act_of(op).is_some() => {
                let a = act_of(op).unwrap();
                if let Some(p) = prod(0, &nodes) {
                    match &mut nodes[p].as_mut().unwrap().op {
                        Op::Conv { act: act @ Act::None, .. } | Op::ConvTranspose { act: act @ Act::None, .. } | Op::DeformConv { act: act @ Act::None, .. } | Op::Linear { act: act @ Act::None } => {
                            *act = a;
                            absorbed = Some(p);
                        }
                        Op::Affine { relu: relu @ false } if a == Act::Relu => {
                            *relu = true;
                            absorbed = Some(p);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        match absorbed {
            // the producer moves to this node's position and takes over its output
            Some(p) => {
                let mut pn = nodes[p].take().unwrap();
                producer.remove(&pn.outputs[0]);
                pn.outputs = me.outputs.clone();
                producer.insert(pn.outputs[0].clone(), i);
                nodes[i] = Some(pn);
            }
            None => {
                producer.insert(me.outputs[0].clone(), i);
            }
        }
    }

    // 3. keep only what is read
    let nodes: Vec<Node> = nodes.into_iter().flatten().collect();
    let used: HashSet<&String> = nodes.iter().flat_map(|n| n.inputs.iter()).chain(&g.outputs).collect();
    let weights: Vec<(String, Tensor)> = w.order.iter().filter(|n| used.contains(n)).map(|n| (n.clone(), w.map[n].clone())).collect();
    let inputs = g.inputs.iter().filter(|(n, _)| !w.map.contains_key(n)).cloned().collect();
    // a quantized weight stays quantized only if it came through unchanged
    let quant = g
        .quant
        .iter()
        .filter(|(n, _)| weights.iter().any(|(m, t): &(String, Tensor)| m == n && g.weight(n).is_some_and(|o| o.dims() == t.dims() && o.data() == t.data())))
        .cloned()
        .collect();
    let out = Graph { inputs, outputs: g.outputs.clone(), nodes, weights, meta: g.meta.clone(), quant };
    // weights passed through unchanged share their storage with the input's, already checked for NaN above
    let seen: HashSet<*const f32> = g.weights.iter().map(|(_, t)| t.as_ptr()).collect();
    out.validate_structure().and_then(|_| out.check_no_nan(|t| !seen.contains(&t.as_ptr()))).map_err(|e| format!("optimizer produced an invalid graph (engine bug): {e}"))?;
    Ok(out)
}
