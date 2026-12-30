//! Planned inference over a [`Graph`].
//!
//! [`Model::new`] does all the work once:
//! * folds BatchNorm into the conv before it (in f64), or turns a lone BatchNorm into a
//!   per-channel affine;
//! * fuses a residual `Add` and a following ReLU / ReLU6 / LeakyReLU / Clip into the conv's
//!   GEMM epilogue (`act(conv(x) + bias + residual)`), and activations into `Gemm`/`MatMul`;
//! * packs conv weights for the GEMM microkernels and for the channel-blocked x86 kernels;
//! * turns `Gemm`/`MatMul` with constant weights into prepared `linear` layers;
//! * assigns every value a slot and frees it right after its last use.
//!
//! At run time activations stay in the channel-blocked layout between the ops that support it
//! (convs, depthwise convs, max-pool, global pooling, residual adds and zero-preserving
//! activations) and convert only at the boundaries.

use super::{Graph, Op};
use crate::kernels::activation::{activation_, Activation};
use crate::kernels::blocked::{self, Blocked, Feat};
use crate::kernels::conv::{self, ConvParams, ConvShape};
use crate::kernels::elementwise::{binary, map, map_, BinOp};
use crate::kernels::gemm::Act;
use crate::kernels::{linalg, norm, pool, PoolParams};
use crate::nn::layers::FusedConv;
use crate::tensor::Tensor;
use std::collections::HashMap;

pub type Result<T> = std::result::Result<T, String>;

mod gpu;
pub use gpu::GpuModel;
#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::MetalModel;
mod opencl;
pub use opencl::ClModel;

#[derive(Clone)]
enum Src {
    Val(usize),
    Const(Tensor),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Unary {
    Relu,
    LeakyRelu(f32),
    Clip(f32, f32),
    Sigmoid,
    Tanh,
    Gelu,
    Erf,
    Silu,
    HardSigmoid(f32, f32),
    HardSwish,
}

impl Unary {
    /// f(0) == 0, so it can run on blocked storage (padded lanes stay zero).
    fn keeps_zero(self) -> bool {
        match self {
            Unary::Sigmoid | Unary::HardSigmoid(..) => false,
            Unary::Clip(lo, hi) => lo <= 0.0 && hi >= 0.0,
            _ => true,
        }
    }
    fn apply(self, t: Tensor) -> Tensor {
        match self {
            Unary::Relu => activation_(t, Activation::Relu),
            Unary::LeakyRelu(a) => activation_(t, Activation::LeakyRelu(a)),
            Unary::Clip(lo, hi) if lo == 0.0 && hi == 6.0 => activation_(t, Activation::Relu6),
            // max/min with NaN passing through, like ONNX Runtime and PyTorch
            Unary::Clip(lo, hi) => map_(t, |x| if x < lo { lo } else if x > hi { hi } else { x }),
            Unary::Sigmoid => activation_(t, Activation::Sigmoid),
            Unary::Tanh => activation_(t, Activation::Tanh),
            Unary::Gelu => activation_(t, Activation::Gelu),
            Unary::Erf => map_(t, crate::kernels::activation::erf_f32),
            Unary::Silu => activation_(t, Activation::Silu),
            Unary::HardSigmoid(a, b) => map_(t, |x| (a * x + b).clamp(0.0, 1.0)),
            Unary::HardSwish => map_(t, |x| x * (x * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0)),
        }
    }
}

enum Kern {
    /// inputs: x, [residual]
    Conv { fc: Box<FusedConv>, pad: Option<(Vec<usize>, Vec<usize>)>, residual: bool },
    /// `act(crop(convT(x, w)) + b)`, `w: [cin, cout, kh, kw]`; `wflip` for stride 1 (prepared at load)
    ConvTranspose { w: Tensor, wflip: Option<Tensor>, b: Vec<f32>, s: [usize; 2], d: [usize; 2], crop: [i64; 4], act: Act },
    /// runtime inputs: x, offset, [mask]
    DeformConv { w: Tensor, b: Option<Tensor>, p: crate::kernels::deform::DeformParams, act: Act, mask: bool },
    Affine { scale: Vec<f32>, shift: Vec<f32>, relu: bool },
    Unary(Unary),
    MaxPool { p: PoolParams, pad: Option<(Vec<usize>, Vec<usize>)> },
    AvgPool(PoolParams),
    GlobalAvgPool,
    ReduceMean(Vec<i64>, bool),
    Binary(BinOp),
    Concat(i64),
    /// A channel concat whose only use is a channel affine (DenseNet's concat -> batch norm -> ReLU), in one pass.
    ConcatAffine { axis: i64, scale: Vec<f32>, shift: Vec<f32>, relu: bool },
    Flatten(i64),
    Reshape(Vec<i64>),
    /// `act(x @ w^T + b)`, `w: [out, in]`
    Linear { w: Tensor, q: Option<std::sync::Arc<crate::kernels::quant::QTensor>>, b: Option<Tensor>, act: Act },
    /// general Gemm: inputs a, b, [c]
    Gemm { alpha: f32, beta: f32, ta: bool, tb: bool },
    MatMul,
    Softmax(i64),
    Identity,
    Slice { axis: i64, start: i64, end: i64 },
    Transpose(Vec<usize>),
    Resize { fh: usize, fw: usize },
    /// `reshape(x, [-1, c, h, 1, w, 1]) * ones[1, 1, 1, fh, 1, fw]` reshaped to `[-1, c, h*fh, w*fw]` (how pyvanilla
    /// writes nearest upsampling), as one copy that stays in the blocked layout. Same bits; an input of any other
    /// shape runs the three original ops.
    Upsample { c: usize, h: usize, w: usize, fh: usize, fw: usize, a: Vec<i64>, ones: Tensor, ones_first: bool, b: Vec<i64> },
}

struct Step {
    name: String,
    kern: Kern,
    ins: Vec<Src>,
    out: usize,
    /// Slots whose last use is this step.
    free: Vec<usize>,
}

/// A model ready to run.
pub struct Model {
    steps: Vec<Step>,
    n_slots: usize,
    inputs: Vec<(String, Vec<i64>, usize)>,
    outputs: Vec<(String, Src)>,
}

// ---------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------

fn spatial(nd: usize, v: &[usize], what: &str) -> Result<[usize; 3]> {
    if v.len() != nd || nd > 3 {
        return Err(format!("{what}: expected {nd} values (1-3 spatial axes), got {v:?}"));
    }
    let mut a = [if what == "pads" { 0 } else { 1 }; 3];
    a[3 - nd..].copy_from_slice(v);
    Ok(a)
}

/// Split ONNX pads (begins then ends) into a symmetric part and an explicit remainder.
fn split_pads(nd: usize, pads: &[usize]) -> Result<([usize; 3], Option<(Vec<usize>, Vec<usize>)>)> {
    let pads = if pads.is_empty() { vec![0; 2 * nd] } else { pads.to_vec() };
    if pads.len() != 2 * nd {
        return Err(format!("pads {pads:?} for {nd} spatial axes"));
    }
    let (b, e) = pads.split_at(nd);
    if b == e {
        return Ok((spatial(nd, b, "pads")?, None));
    }
    Ok(([0; 3], Some((b.to_vec(), e.to_vec()))))
}

fn conv_params(op: &Op, nd: usize) -> Result<(ConvParams, Option<(Vec<usize>, Vec<usize>)>)> {
    let Op::Conv { strides, pads, dilations, groups, .. } = op else { unreachable!() };
    let ones = vec![1; nd];
    let (padding, extra) = split_pads(nd, pads)?;
    let p = ConvParams {
        stride: spatial(nd, if strides.is_empty() { &ones } else { strides }, "strides")?,
        padding,
        dilation: spatial(nd, if dilations.is_empty() { &ones } else { dilations }, "dilations")?,
        groups: *groups,
    };
    for i in 3 - nd..3 {
        if p.stride[i] == 0 || p.dilation[i] == 0 {
            return Err("conv stride/dilation must be positive".into());
        }
    }
    Ok((p, extra))
}

fn unary_of(op: &Op) -> Option<Unary> {
    Some(match op {
        Op::Relu => Unary::Relu,
        Op::LeakyRelu { alpha } => Unary::LeakyRelu(*alpha),
        Op::Clip { min, max } => Unary::Clip(*min, *max),
        Op::Sigmoid => Unary::Sigmoid,
        Op::Tanh => Unary::Tanh,
        Op::Gelu => Unary::Gelu,
        Op::Erf => Unary::Erf,
        Op::Silu => Unary::Silu,
        Op::HardSigmoid { alpha, beta } => Unary::HardSigmoid(*alpha, *beta),
        Op::HardSwish => Unary::HardSwish,
        _ => return None,
    })
}

impl Model {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Model> {
        let g = super::vn::load(path).map_err(|e| e.to_string())?;
        Model::new(&g)
    }

    /// Optimize `g` (see [`super::opt`]) and prepare it for this machine.
    pub fn new(g: &Graph) -> Result<Model> {
        let g = super::opt::optimize(g)?;
        let weights: HashMap<&str, &Tensor> = g.weights.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let w = |name: &str, node: &str| -> Result<Tensor> { weights.get(name).map(|t| (*t).clone()).ok_or_else(|| format!("{node}: input {name:?} must be a weight")) };

        // 3. slots and steps
        let mut slot: HashMap<String, usize> = HashMap::new();
        let mut inputs = Vec::new();
        for (name, dims) in &g.inputs {
            if weights.contains_key(name.as_str()) {
                continue; // old ONNX files list initializers as inputs
            }
            let s = slot.len();
            slot.insert(name.clone(), s);
            inputs.push((name.clone(), dims.clone(), s));
        }
        // the convs' weights are prepared (packed, re-laid out, Winograd filters) in parallel up front: that is most
        // of the time spent here
        let conv_nodes: Vec<usize> = g.nodes.iter().enumerate().filter(|(_, n)| matches!(n.op, Op::Conv { .. })).map(|(i, _)| i).collect();
        let prepared: Vec<std::sync::Mutex<Option<Result<(Box<FusedConv>, Option<(Vec<usize>, Vec<usize>)>)>>>> = conv_nodes.iter().map(|_| std::sync::Mutex::new(None)).collect();
        crate::runtime::parallel::parallel_for(conv_nodes.len(), |k| {
            let n = &g.nodes[conv_nodes[k]];
            let Op::Conv { act, .. } = n.op else { unreachable!() };
            let r = (|| {
                let (wt, b) = (w(&n.inputs[1], &n.name)?, w(&n.inputs[2], &n.name)?);
                let nd = wt.ndim().checked_sub(2).filter(|d| (1..=3).contains(d)).ok_or_else(|| format!("{}: conv weight must be 3-5 d", n.name))?;
                let (p, pad) = conv_params(&n.op, nd)?;
                if wt.dim(0) % p.groups != 0 || b.numel() != wt.dim(0) {
                    return Err(format!("{}: bad conv weight/bias/groups", n.name));
                }
                Ok((Box::new(FusedConv::from_parts(wt, b, p, act)), pad))
            })();
            *prepared[k].lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        });
        let mut prepared: HashMap<usize, Result<(Box<FusedConv>, Option<(Vec<usize>, Vec<usize>)>)>> = conv_nodes.into_iter().zip(prepared).map(|(i, m)| (i, m.into_inner().unwrap_or_else(|e| e.into_inner()).expect("prepared"))).collect();
        let mut steps = Vec::new();
        for (ni, n) in g.nodes.iter().enumerate() {
            // inputs that are prepared at load time (weights of convs, linears, affines)
            let runtime_ins: Vec<String> = match &n.op {
                Op::Conv { .. } => std::iter::once(n.inputs[0].clone()).chain(n.inputs.get(3).cloned()).collect(),
                Op::ConvTranspose { .. } => n.inputs[..1].to_vec(),
                Op::DeformConv { .. } => [Some(&n.inputs[0]), Some(&n.inputs[2]), n.inputs.get(4)].into_iter().flatten().filter(|s| !s.is_empty()).cloned().collect(),
                Op::Linear { .. } | Op::Affine { .. } => n.inputs[..1].to_vec(),
                _ => n.inputs.clone(),
            };
            let mut ins = Vec::new();
            for v in &runtime_ins {
                if v.is_empty() {
                    continue;
                }
                ins.push(match (slot.get(v), weights.get(v.as_str())) {
                    (Some(&s), _) => Src::Val(s),
                    (None, Some(t)) => Src::Const((*t).clone()),
                    (None, None) => return Err(format!("{}: input {v:?} is not produced by any earlier node", n.name)),
                });
            }
            let kern = match n.op.clone() {
                Op::Conv { .. } => {
                    let (fc, pad) = prepared.remove(&ni).expect("conv prepared")?;
                    Kern::Conv { fc, pad, residual: n.inputs.len() > 3 }
                }
                Op::ConvTranspose { strides, dilations, crop, act } => {
                    let (wt, b) = (w(&n.inputs[1], &n.name)?, w(&n.inputs[2], &n.name)?);
                    if wt.ndim() != 4 || b.numel() != wt.dim(1) || strides.len() != 2 || dilations.len() != 2 || crop.len() != 4 {
                        return Err(format!("{}: bad transposed conv weight/bias/attributes", n.name));
                    }
                    let s = [strides[0], strides[1]];
                    let wflip = (s == [1, 1]).then(|| conv::flip_transpose_weights(&wt, 1));
                    Kern::ConvTranspose { w: wt, wflip, b: b.to_vec(), s, d: [dilations[0], dilations[1]], crop: [crop[0], crop[1], crop[2], crop[3]], act }
                }
                Op::DeformConv { strides, pads, dilations, groups, offset_groups, act } => {
                    let wt = w(&n.inputs[1], &n.name)?;
                    let b = n.inputs.get(3).filter(|s| !s.is_empty()).map(|b| w(b, &n.name)).transpose()?;
                    if wt.ndim() != 4 || b.as_ref().is_some_and(|b| b.numel() != wt.dim(0)) {
                        return Err(format!("{}: bad deformable conv weight/bias", n.name));
                    }
                    let p = crate::kernels::deform::DeformParams { stride: [strides[0], strides[1]], pad: [pads[0], pads[1]], dilation: [dilations[0], dilations[1]], groups, offset_groups };
                    Kern::DeformConv { w: wt, b, p, act, mask: n.inputs.get(4).is_some_and(|s| !s.is_empty()) }
                }
                Op::Affine { relu } => Kern::Affine { scale: w(&n.inputs[1], &n.name)?.to_vec(), shift: w(&n.inputs[2], &n.name)?.to_vec(), relu },
                Op::Linear { act } => {
                    let wt = w(&n.inputs[1], &n.name)?;
                    let b = n.inputs.get(2).filter(|s| !s.is_empty()).map(|b| w(b, &n.name)).transpose()?;
                    if wt.ndim() != 2 || b.as_ref().is_some_and(|b| b.numel() != wt.dim(0)) {
                        return Err(format!("{}: bad linear weight/bias", n.name));
                    }
                    Kern::Linear { w: wt, q: g.quant(&n.inputs[1]).cloned(), b, act }
                }
                Op::MaxPool { kernel, strides, pads, ceil } => {
                    let nd = kernel.len();
                    let (padding, pad) = split_pads(nd, &pads)?;
                    let p = PoolParams { kernel: spatial(nd, &kernel, "kernel")?, stride: spatial(nd, if strides.is_empty() { &kernel } else { &strides }, "strides")?, padding, ceil_mode: ceil, count_include_pad: false };
                    Kern::MaxPool { p, pad }
                }
                Op::AvgPool { kernel, strides, pads, ceil, count_include_pad } => {
                    let nd = kernel.len();
                    let (padding, pad) = split_pads(nd, &pads)?;
                    if pad.is_some() {
                        return Err(format!("{}: asymmetric average-pool padding is not supported", n.name));
                    }
                    Kern::AvgPool(PoolParams { kernel: spatial(nd, &kernel, "kernel")?, stride: spatial(nd, if strides.is_empty() { &kernel } else { &strides }, "strides")?, padding, ceil_mode: ceil, count_include_pad })
                }
                Op::GlobalAvgPool => Kern::GlobalAvgPool,
                Op::ReduceMean { axes, keepdims } => Kern::ReduceMean(axes, keepdims),
                Op::Add => Kern::Binary(BinOp::Add),
                Op::Sub => Kern::Binary(BinOp::Sub),
                Op::Mul => Kern::Binary(BinOp::Mul),
                Op::Div => Kern::Binary(BinOp::Div),
                Op::Concat { axis } => Kern::Concat(axis),
                Op::Flatten { axis } => Kern::Flatten(axis),
                Op::Reshape { shape } => Kern::Reshape(shape),
                Op::Gemm { alpha, beta, trans_a, trans_b } => Kern::Gemm { alpha, beta, ta: trans_a, tb: trans_b },
                Op::MatMul => Kern::MatMul,
                Op::Softmax { axis } => Kern::Softmax(axis),
                Op::Identity => Kern::Identity,
                Op::Slice { axis, start, end } => Kern::Slice { axis, start, end },
                Op::Transpose { perm } => Kern::Transpose(perm),
                Op::Upsample { scales } => match scales[..] {
                    [fh, fw] if fh > 0 && fw > 0 => Kern::Resize { fh, fw },
                    _ => return Err(format!("{}: upsample scales {scales:?} (two whole factors expected)", n.name)),
                },
                op => match unary_of(&op) {
                    Some(u) => Kern::Unary(u),
                    None => return Err(format!("{}: {} cannot run here (a BatchNorm whose statistics are not constant?)", n.name, op.name())),
                },
            };
            let s = slot.len();
            if slot.insert(n.outputs[0].clone(), s).is_some() {
                return Err(format!("value {:?} is produced twice", n.outputs[0]));
            }
            steps.push(Step { name: n.name.clone(), kern, ins, out: s, free: vec![] });
        }
        let graph_outputs: Vec<usize> = g.outputs.iter().filter_map(|o| slot.get(o).copied()).collect();
        fuse_upsample(&mut steps, &graph_outputs);
        fuse_concat_affine(&mut steps, &graph_outputs);
        let mut outputs = Vec::new();
        for o in &g.outputs {
            outputs.push((
                o.clone(),
                match (slot.get(o), weights.get(o.as_str())) {
                    (Some(&s), _) => Src::Val(s),
                    (None, Some(t)) => Src::Const((*t).clone()),
                    _ => return Err(format!("graph output {o:?} is never produced")),
                },
            ));
        }
        // 4. liveness
        let mut last = vec![usize::MAX; slot.len()];
        for (i, st) in steps.iter().enumerate() {
            for s in &st.ins {
                if let Src::Val(v) = s {
                    last[*v] = i;
                }
            }
        }
        for (_, o) in &outputs {
            if let Src::Val(v) = o {
                last[*v] = usize::MAX;
            }
        }
        for (v, &l) in last.iter().enumerate() {
            if l != usize::MAX {
                steps[l].free.push(v);
            }
        }
        Ok(Model { steps, n_slots: slot.len(), inputs, outputs })
    }

    /// One line per planned step (after fusion).
    pub fn summary(&self) -> String {
        let mut s = String::new();
        for st in &self.steps {
            let what = describe(&st.kern);
            s += &format!("{:<28} {what}\n", st.name);
        }
        s
    }
}

fn describe(k: &Kern) -> String {
    {
        {
            match k {
                Kern::Conv { fc, residual, pad, .. } => format!("Conv{:?} act={:?}{}{}{}", fc.weight.dims(), fc.act, if *residual { " +residual" } else { "" }, if fc.has_blocked() { " [blocked]" } else { "" }, if pad.is_some() { " +pad" } else { "" }),
                Kern::DeformConv { w, p, act, mask, .. } => format!("DeformConv{:?} s={:?} p={:?} d={:?} g={} og={} mask={mask} act={act:?}", w.dims(), p.stride, p.pad, p.dilation, p.groups, p.offset_groups),
                Kern::ConvTranspose { w, s, crop, act, .. } => format!("ConvTranspose{:?} s={s:?} crop={crop:?} act={act:?}", w.dims()),
                Kern::Affine { relu, .. } => format!("ChannelAffine relu={relu}"),
                Kern::Unary(u) => format!("{u:?}"),
                Kern::MaxPool { .. } => "MaxPool".into(),
                Kern::AvgPool(_) => "AvgPool".into(),
                Kern::GlobalAvgPool => "GlobalAvgPool".into(),
                Kern::ReduceMean(a, k) => format!("ReduceMean axes={a:?} keep={k}"),
                Kern::Binary(op) => format!("{op:?}"),
                Kern::Concat(a) => format!("Concat axis={a}"),
                Kern::ConcatAffine { axis, relu, .. } => format!("Concat+ChannelAffine axis={axis} relu={relu}"),
                Kern::Flatten(a) => format!("Flatten axis={a}"),
                Kern::Reshape(s) => format!("Reshape {s:?}"),
                Kern::Linear { w, q, act, .. } => format!("Linear{:?} act={act:?}{}", w.dims(), q.as_ref().map_or(String::new(), |q| format!(" [{}]", q.qt.name()))),
                Kern::Gemm { .. } => "Gemm".into(),
                Kern::MatMul => "MatMul".into(),
                Kern::Softmax(a) => format!("Softmax axis={a}"),
                Kern::Identity => "Identity".into(),
                Kern::Slice { axis, start, end } => format!("Slice axis={axis} {start}..{end}"),
                Kern::Transpose(p) => format!("Transpose {p:?}"),
                Kern::Resize { fh, fw } => format!("Resize nearest {fh}x{fw}"),
                Kern::Upsample { fh, fw, .. } => format!("Upsample {fh}x{fw}"),
            }
        }
    }
}

impl Model {

    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    pub fn input_names(&self) -> Vec<&str> {
        self.inputs.iter().map(|(n, _, _)| n.as_str()).collect()
    }

    /// Run a single-input, single-output model.
    pub fn run1(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.run(std::slice::from_ref(x))?.remove(0))
    }

    /// Run with the inputs in graph order; returns the outputs in graph order.
    pub fn run(&self, xs: &[Tensor]) -> Result<Vec<Tensor>> {
        self.run_inner(xs, None)
    }

    /// Like [`Model::run`], also returning each step's wall time in ms (with its description).
    pub fn run_profiled(&self, xs: &[Tensor]) -> Result<(Vec<Tensor>, Vec<(String, String, f64)>)> {
        let mut prof = Vec::with_capacity(self.steps.len());
        let out = self.run_inner(xs, Some(&mut prof))?;
        Ok((out, prof))
    }

    fn run_inner(&self, xs: &[Tensor], mut prof: Option<&mut Vec<(String, String, f64)>>) -> Result<Vec<Tensor>> {
        if xs.len() != self.inputs.len() {
            return Err(format!("model takes {} inputs, got {}", self.inputs.len(), xs.len()));
        }
        let mut vals: Vec<Option<Feat>> = vec![None; self.n_slots];
        for ((name, dims, s), x) in self.inputs.iter().zip(xs) {
            let ok = dims.is_empty() || (dims.len() == x.ndim() && dims.iter().zip(x.dims()).all(|(&d, &a)| d < 0 || d as usize == a));
            if !ok {
                return Err(format!("input {name:?}: expected shape {dims:?}, got {:?}", x.dims()));
            }
            vals[*s] = Some(Feat::Plain(x.clone()));
        }
        for st in &self.steps {
            let t0 = std::time::Instant::now();
            let out = exec(st, &mut vals).map_err(|e| format!("{}: {e}", st.name))?;
            if let Some(p) = prof.as_deref_mut() {
                let shape = match &out {
                    Feat::Plain(t) => format!("{:?}", t.dims()),
                    Feat::Blocked(b) => format!("{:?}b", b.dims()),
                };
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let gflops = match &st.kern {
                    Kern::Conv { fc, .. } => {
                        let od = out.dims();
                        let per_out = fc.weight.numel() / fc.weight.dim(0);
                        format!(" ({:.1} GFLOP/s)", 2.0 * (od.iter().product::<usize>() * per_out) as f64 / ms / 1e6)
                    }
                    _ => String::new(),
                };
                p.push((st.name.clone(), format!("{} -> {shape}{gflops}", describe(&st.kern)), ms));
            }
            vals[st.out] = Some(out);
            for &f in &st.free {
                vals[f] = None;
            }
        }
        Ok(self
            .outputs
            .iter()
            .map(|(_, o)| match o {
                Src::Val(v) => vals[*v].as_ref().unwrap().to_plain(),
                Src::Const(t) => t.clone(),
            })
            .collect())
    }
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

/// ONNX Reshape (`0` copies a dim, `-1` is inferred).
fn reshape(x: Tensor, shape: &[i64]) -> Result<Tensor> {
    let mut d = Vec::with_capacity(shape.len());
    for (i, &s) in shape.iter().enumerate() {
        d.push(match s {
            0 => *x.dims().get(i).ok_or("reshape: 0 copies a missing dim")?,
            -1 => usize::MAX,
            s if s > 0 => s as usize,
            _ => return Err(format!("reshape: bad dim {s}")),
        });
    }
    let known: usize = d.iter().filter(|&&v| v != usize::MAX).product();
    if (d.contains(&usize::MAX) && (known == 0 || x.numel() % known != 0)) || (!d.contains(&usize::MAX) && known != x.numel()) {
        return Err(format!("cannot reshape {:?} to {shape:?}", x.dims()));
    }
    Ok(x.reshape(&d))
}

/// A `Concat` followed by a `ChannelAffine` that is the concat's only use: one [`Kern::ConcatAffine`].
fn fuse_concat_affine(steps: &mut Vec<Step>, graph_outputs: &[usize]) {
    let uses = |steps: &[Step], v: usize| steps.iter().map(|s| s.ins.iter().filter(|i| matches!(i, Src::Val(x) if *x == v)).count()).sum::<usize>() + graph_outputs.iter().filter(|&&o| o == v).count();
    let mut i = 0;
    while i + 1 < steps.len() {
        let fused = match (&steps[i].kern, &steps[i + 1].kern) {
            (Kern::Concat(axis), Kern::Affine { scale, shift, relu })
                if matches!(steps[i + 1].ins[..], [Src::Val(v)] if v == steps[i].out) && uses(steps, steps[i].out) == 1 =>
            {
                Some(Kern::ConcatAffine { axis: *axis, scale: scale.clone(), shift: shift.clone(), relu: *relu })
            }
            _ => None,
        };
        if let Some(kern) = fused {
            let ins = steps[i].ins.clone();
            let (name, out) = (steps[i + 1].name.clone(), steps[i + 1].out);
            steps.drain(i..i + 2);
            steps.insert(i, Step { name, kern, ins, out, free: vec![] });
        }
        i += 1;
    }
}

/// Find `Reshape [-1, c, h, 1, w, 1] -> Mul (a constant [1, 1, 1, fh, 1, fw], every value exactly 1.0) -> Reshape
/// [-1, c, h*fh, w*fw]`, consecutive, with the two middle values used nowhere else, and make it one [`Kern::Upsample`].
fn fuse_upsample(steps: &mut Vec<Step>, graph_outputs: &[usize]) {
    let uses = |steps: &[Step], v: usize| steps.iter().map(|s| s.ins.iter().filter(|i| matches!(i, Src::Val(x) if *x == v)).count()).sum::<usize>() + graph_outputs.iter().filter(|&&o| o == v).count();
    let mut i = 0;
    while i + 2 < steps.len() {
        let found = {
            let (sa, sm, sb) = (&steps[i], &steps[i + 1], &steps[i + 2]);
            match (&sa.kern, &sm.kern, &sb.kern) {
                (Kern::Reshape(a), Kern::Binary(BinOp::Mul), Kern::Reshape(b)) if sa.ins.len() == 1 && sm.ins.len() == 2 && sb.ins.len() == 1 => {
                    let ones = match (&sm.ins[0], &sm.ins[1]) {
                        (Src::Val(v), Src::Const(t)) if *v == sa.out => Some((t, false)),
                        (Src::Const(t), Src::Val(v)) if *v == sa.out => Some((t, true)),
                        _ => None,
                    };
                    match (a.as_slice(), b.as_slice(), ones) {
                        (&[-1, c, h, 1, w, 1], &[-1, c2, oh, ow], Some((t, ones_first))) if c > 0 && h > 0 && w > 0 && c2 == c => match *t.dims() {
                            [1, 1, 1, fh, 1, fw]
                                if fh > 0
                                    && fw > 0
                                    && oh == h * fh as i64
                                    && ow == w * fw as i64
                                    && t.data().iter().all(|v| v.to_bits() == 1.0f32.to_bits())
                                    && matches!(sb.ins[0], Src::Val(v) if v == sm.out)
                                    && uses(steps, sa.out) == 1
                                    && uses(steps, sm.out) == 1 =>
                            {
                                Some(Kern::Upsample { c: c as usize, h: h as usize, w: w as usize, fh, fw, a: a.clone(), ones: t.clone(), ones_first, b: b.clone() })
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        if let Some(kern) = found {
            let x = steps[i].ins[0].clone();
            let name = steps[i].name.strip_suffix('a').unwrap_or(&steps[i].name).to_string();
            let out = steps[i + 2].out;
            steps.drain(i..i + 3);
            steps.insert(i, Step { name, kern, ins: vec![x], out, free: vec![] });
        }
        i += 1;
    }
}

fn get<'a>(vals: &'a [Option<Feat>], s: &'a Src) -> std::borrow::Cow<'a, Feat> {
    match s {
        Src::Val(v) => std::borrow::Cow::Borrowed(vals[*v].as_ref().expect("value used after it was freed")),
        Src::Const(t) => std::borrow::Cow::Owned(Feat::Plain(t.clone())),
    }
}

/// `act(full[.., t.., l..] + b[c])` cropped to `[n, c, H - t - bo, W - l - r]`; past `full` (a negative crop) only
/// the bias, as ONNX's output_padding.
fn conv_transpose_finish(full: &Tensor, b: &[f32], crop: [i64; 4], act: Act) -> Result<Tensor> {
    let (n, c, fh, fw) = (full.dim(0), full.dim(1), full.dim(2) as i64, full.dim(3) as i64);
    let [t, l, bo, r] = crop;
    let (oh, ow) = (fh - t - bo, fw - l - r);
    if oh <= 0 || ow <= 0 {
        return Err(format!("transposed conv crop {crop:?} leaves nothing of {fh}x{fw}"));
    }
    let (oh, ow) = (oh as usize, ow as usize);
    let mut out = Tensor::empty([n, c, oh, ow]);
    let (src, dst) = (crate::runtime::parallel::SyncConstPtr(full.as_ptr()), crate::runtime::parallel::SyncPtr(out.data_mut().as_mut_ptr()));
    crate::runtime::parallel::parallel_for(n * c, |pl| {
        let bias = b[pl % c];
        // SAFETY: plane `pl` of each tensor, read or written by this task only
        let (s, o) = unsafe { (std::slice::from_raw_parts(src.get().add(pl * (fh * fw) as usize), (fh * fw) as usize), std::slice::from_raw_parts_mut(dst.get().add(pl * oh * ow), oh * ow)) };
        for y in 0..oh {
            let sy = y as i64 + t;
            let row = &mut o[y * ow..(y + 1) * ow];
            if sy < 0 || sy >= fh {
                row.fill(act.apply(bias));
                continue;
            }
            for (xx, v) in row.iter_mut().enumerate() {
                let sx = xx as i64 + l;
                *v = act.apply(if sx < 0 || sx >= fw { bias } else { s[(sy * fw + sx) as usize] + bias });
            }
        }
    });
    Ok(out)
}

fn plain(vals: &[Option<Feat>], s: &Src) -> Tensor {
    get(vals, s).to_plain()
}

fn axis_of(axis: i64, nd: usize) -> Result<usize> {
    let a = if axis < 0 { axis + nd as i64 } else { axis };
    if a < 0 || a as usize > nd {
        return Err(format!("axis {axis} out of range for rank {nd}"));
    }
    Ok(a as usize)
}

/// Pad the spatial axes (2..) of `x` with `value`.
fn pad_spatial(x: &Tensor, begin: &[usize], end: &[usize], value: f32) -> Tensor {
    let d = x.dims();
    let nd = d.len() - 2;
    let mut od = d.to_vec();
    for i in 0..nd {
        od[2 + i] += begin[i] + end[i];
    }
    let mut y = Tensor::full(od.clone(), value);
    let inner_in = d[d.len() - 1];
    let rows = x.numel() / inner_in;
    let (xs, ys) = (x.data(), y.data_mut());
    for r in 0..rows {
        // decompose the row index over dims [0..len-1)
        let mut rem = r;
        let mut off = 0usize;
        let mut stride = od[od.len() - 1];
        for ax in (0..d.len() - 1).rev() {
            let idx = rem % d[ax];
            rem /= d[ax];
            let shift = if ax >= 2 { begin[ax - 2] } else { 0 };
            off += (idx + shift) * stride;
            stride *= od[ax];
        }
        off += begin[nd - 1];
        ys[off..off + inner_in].copy_from_slice(&xs[r * inner_in..(r + 1) * inner_in]);
    }
    y
}

fn concat(ts: &[Tensor], axis: usize) -> Result<Tensor> {
    let d0 = ts[0].dims().to_vec();
    let mut od = d0.clone();
    od[axis] = 0;
    for t in ts {
        if t.ndim() != d0.len() || t.dims().iter().enumerate().any(|(i, &v)| i != axis && v != d0[i]) {
            return Err(format!("concat: shapes {:?} and {:?} differ off axis {axis}", d0, t.dims()));
        }
        od[axis] += t.dims()[axis];
    }
    let outer: usize = d0[..axis].iter().product();
    let inner: usize = d0[axis + 1..].iter().product();
    let mut y = Tensor::empty(od.clone());
    let row = od[axis] * inner;
    let yd = y.data_mut();
    let mut at = 0;
    for t in ts {
        let len = t.dims()[axis] * inner;
        let td = t.data();
        for o in 0..outer {
            yd[o * row + at..o * row + at + len].copy_from_slice(&td[o * len..(o + 1) * len]);
        }
        at += len;
    }
    Ok(y)
}

fn softmax_axis(x: &Tensor, axis: usize) -> Tensor {
    let d = x.dims();
    let (outer, len, inner) = (d[..axis].iter().product::<usize>(), d[axis], d[axis + 1..].iter().product::<usize>());
    let mut y = Tensor::empty(d);
    let (xs, ys) = (x.data(), y.data_mut());
    for o in 0..outer {
        for i in 0..inner {
            let at = |k: usize| o * len * inner + k * inner + i;
            let m = (0..len).map(|k| xs[at(k)]).fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0f64;
            for k in 0..len {
                let e = (xs[at(k)] - m).exp();
                ys[at(k)] = e;
                s += e as f64;
            }
            let inv = (1.0 / s) as f32;
            for k in 0..len {
                ys[at(k)] *= inv;
            }
        }
    }
    y
}

/// Mean over sorted, distinct `axes`, accumulated in f64; keeps reduced axes as size 1.
fn reduce_mean(x: &Tensor, axes: &[usize]) -> Tensor {
    let d = x.dims();
    let mut od = d.to_vec();
    for &a in axes {
        od[a] = 1;
    }
    let mut sums = vec![0.0f64; od.iter().product()];
    let mut idx = vec![0usize; d.len()];
    for &v in x.data() {
        let mut o = 0;
        for (i, &n) in idx.iter().enumerate() {
            o = o * od[i] + if od[i] == 1 { 0 } else { n };
        }
        sums[o] += v as f64;
        for i in (0..d.len()).rev() {
            idx[i] += 1;
            if idx[i] < d[i] {
                break;
            }
            idx[i] = 0;
        }
    }
    let count = (x.numel() / sums.len().max(1)).max(1) as f64;
    Tensor::from_vec(sums.into_iter().map(|s| (s / count) as f32).collect(), od)
}

fn add_act(y: Tensor, act: Act) -> Tensor {
    if act == Act::None {
        y
    } else {
        map(&y, |v| act.apply(v))
    }
}

/// Input `k` by value: moved out of its slot when this step is its last reader (so the
/// kernel can work in place), shared otherwise.
fn take(st: &Step, vals: &mut [Option<Feat>], k: usize) -> Feat {
    match &st.ins[k] {
        Src::Val(v) if st.free.contains(v) && st.ins.iter().filter(|s| matches!(s, Src::Val(w) if w == v)).count() == 1 => vals[*v].take().expect("value used after it was freed"),
        s => get(vals, s).into_owned(),
    }
}

/// Per-channel scale vector if `t` is `[n|1, c, 1, ..]` for a `[n, c, ..]` activation.
fn channel_vector(t: &Tensor, n: usize, c: usize, rank: usize) -> Option<&[f32]> {
    let d = t.dims();
    if d.len() != rank && d.len() + 1 != rank {
        return None;
    }
    let full = d.len() == rank;
    let (lead, ch, rest) = if full { (d[0], d[1], &d[2..]) } else { (1, d[0], &d[1..]) };
    (ch == c && (lead == 1 || lead == n) && rest.iter().all(|&x| x == 1)).then(|| t.data())
}

fn exec(st: &Step, vals: &mut [Option<Feat>]) -> Result<Feat> {
    let ins = &st.ins;
    Ok(match &st.kern {
        Kern::Conv { fc, pad, residual } => {
            let x0 = get(vals, &ins[0]);
            let x = match pad {
                Some((b, e)) => std::borrow::Cow::Owned(Feat::Plain(pad_spatial(&x0.to_plain(), b, e, 0.0))),
                None => x0,
            };
            let xd = x.dims();
            if xd.len() != fc.weight.ndim() || xd[1] != fc.weight.dim(1) * fc.params.groups {
                return Err(format!("conv input {xd:?} does not match weight {:?}", fc.weight.dims()));
            }
            if *residual {
                let r = get(vals, &ins[1]);
                let od = ConvShape::new(&xd, fc.weight.dims(), &fc.params).out_dims();
                if r.dims() == od {
                    fc.run_feat_ref(&x, Some(&r))
                } else {
                    // broadcasting residual: unfused
                    let y = conv::conv_forward_fused(&x.to_plain(), &fc.weight, Some(&fc.bias), None, &fc.params, Act::None, None);
                    Feat::Plain(add_act(binary(BinOp::Add, &y, &r.to_plain()), fc.act))
                }
            } else {
                fc.run_feat_ref(&x, None)
            }
        }
        Kern::ConvTranspose { w, wflip, b, s, d, crop, act } => {
            let x = plain(vals, &ins[0]);
            if x.ndim() != 4 || x.dim(1) != w.dim(0) {
                return Err(format!("transposed conv input {:?} does not match weight {:?}", x.dims(), w.dims()));
            }
            let epi = (*crop == [0; 4]).then_some((&b[..], *act));
            let (full, done) = conv::conv_transpose_full(&x, w, *s, *d, wflip.as_ref(), epi);
            Feat::Plain(if done { full } else { conv_transpose_finish(&full, b, *crop, *act)? })
        }
        Kern::DeformConv { w, b, p, act, mask } => {
            let (x, off) = (plain(vals, &ins[0]), plain(vals, &ins[1]));
            let m = mask.then(|| plain(vals, &ins[2]));
            let y = crate::kernels::deform::deform_conv_forward(&x, w, &off, m.as_ref(), b.as_ref(), p)?;
            Feat::Plain(add_act(y, *act))
        }
        Kern::Affine { scale, shift, relu } => {
            if let Feat::Blocked(b) = &*get(vals, &ins[0]) {
                if b.c == scale.len() {
                    return Ok(Feat::Blocked(blocked::channel_affine(b, scale, shift, *relu)));
                }
            }
            let x = plain(vals, &ins[0]);
            if x.ndim() < 2 || x.dim(1) != scale.len() {
                return Err(format!("batch norm over {} channels got {:?}", scale.len(), x.dims()));
            }
            Feat::Plain(norm::channel_affine(&x, scale, shift, *relu))
        }
        Kern::Unary(u) => match take(st, vals, 0) {
            Feat::Blocked(b) if u.keeps_zero() => Feat::Blocked(Blocked { t: u.apply(b.t), c: b.c }),
            f => Feat::Plain(u.apply(f.into_plain())),
        },
        Kern::MaxPool { p, pad } => {
            let x = get(vals, &ins[0]);
            match (&*x, pad) {
                (Feat::Blocked(b), None) if blocked::pool_supported(p) => Feat::Blocked(blocked::max_pool(b, p)),
                (_, None) => Feat::Plain(pool::max_pool_forward(&x.to_plain(), p, false).0),
                (_, Some((b, e))) => {
                    let xp = x.to_plain();
                    let mut y = pool::max_pool_forward(&pad_spatial(&xp, b, e, f32::NEG_INFINITY), p, false).0;
                    if p.ceil_mode {
                        // ONNX/PyTorch drop a last window that starts in the end padding; on the padded input it
                        // would start inside and come out -inf
                        let nd = b.len();
                        for i in 0..nd {
                            let (n, k, st) = (xp.dims()[2 + i], p.kernel[3 - nd + i], p.stride[3 - nd + i]);
                            let mut o = (n + b[i] + e[i] - k).div_ceil(st) + 1;
                            if (o - 1) * st >= n + b[i] {
                                o -= 1;
                            }
                            if o < y.dims()[2 + i] {
                                y = slice_axis(&y, 2 + i, 0, o);
                            }
                        }
                    }
                    Feat::Plain(y)
                }
            }
        }
        Kern::AvgPool(p) => Feat::Plain(pool::avg_pool_forward(&plain(vals, &ins[0]), p)),
        Kern::ReduceMean(axes, keep) => {
            let x = get(vals, &ins[0]);
            let d = x.dims();
            let r = d.len();
            let mut ax: Vec<usize> = if axes.is_empty() { (0..r).collect() } else { axes.iter().map(|&a| axis_of(a, r).and_then(|a| if a < r { Ok(a) } else { Err(format!("axis {a} out of range")) })).collect::<Result<_>>()? };
            ax.sort_unstable();
            ax.dedup();
            let mut od: Vec<usize> = d.clone();
            for &a in &ax {
                od[a] = 1;
            }
            let spatial = r >= 3 && ax == (2..r).collect::<Vec<_>>();
            let y = if spatial {
                match &*x {
                    Feat::Blocked(b) => blocked::global_avg_pool(b).reshape(&od),
                    Feat::Plain(t) => pool::global_avg_pool(t).reshape(&od),
                }
            } else {
                reduce_mean(&x.to_plain(), &ax)
            };
            let y = if *keep { y } else { y.reshape(&d.iter().enumerate().filter(|(i, _)| !ax.contains(i)).map(|(_, &v)| v).collect::<Vec<_>>()) };
            Feat::Plain(y)
        }
        Kern::GlobalAvgPool => match &*get(vals, &ins[0]) {
            Feat::Blocked(b) => Feat::Plain(blocked::global_avg_pool(b).reshape(&[b.n(), b.c, 1, 1])),
            Feat::Plain(t) => Feat::Plain(pool::global_avg_pool(t)),
        },
        Kern::Binary(BinOp::Mul) if ins.len() == 2 && (0..2).any(|k| matches!(get(vals, &ins[k]).as_ref(), Feat::Blocked(_))) => {
            // squeeze-and-excitation gating: blocked x times a per-channel vector
            let k = if matches!(get(vals, &ins[0]).as_ref(), Feat::Blocked(_)) { 0 } else { 1 };
            let other = get(vals, &ins[1 - k]).to_plain();
            let dims = get(vals, &ins[k]).dims();
            match channel_vector(&other, dims[0], dims[1], dims.len()) {
                Some(sv) => {
                    let sv = sv.to_vec();
                    match take(st, vals, k) {
                        Feat::Blocked(b) => Feat::Blocked(blocked::channel_scale(b, &sv)),
                        Feat::Plain(_) => unreachable!(),
                    }
                }
                None => {
                    let (a, b) = (get(vals, &ins[0]), get(vals, &ins[1]));
                    match (&*a, &*b) {
                        (Feat::Blocked(x), Feat::Blocked(y)) if x.dims() == y.dims() => Feat::Blocked(Blocked { t: binary(BinOp::Mul, &x.t, &y.t), c: x.c }),
                        _ => Feat::Plain(binary(BinOp::Mul, &a.to_plain(), &b.to_plain())),
                    }
                }
            }
        }
        Kern::Binary(op) => {
            let (a, b) = (get(vals, &ins[0]), get(vals, &ins[1]));
            match (&*a, &*b, op) {
                (Feat::Blocked(x), Feat::Blocked(y), BinOp::Add | BinOp::Sub | BinOp::Mul) if x.dims() == y.dims() => Feat::Blocked(Blocked { t: binary(*op, &x.t, &y.t), c: x.c }),
                _ => Feat::Plain(binary(*op, &a.to_plain(), &b.to_plain())),
            }
        }
        Kern::ConcatAffine { axis, scale, shift, relu } => {
            let fs: Vec<_> = ins.iter().map(|s| get(vals, s)).collect();
            let whole = |f: &Feat| match f {
                Feat::Blocked(b) => b.c % blocked::CB == 0,
                Feat::Plain(t) => t.ndim() == 4 && t.dim(1) % blocked::CB == 0,
            };
            let any_blocked = fs.iter().any(|f| matches!(&**f, Feat::Blocked(_)));
            if any_blocked && fs.iter().all(|f| whole(f)) && axis_of(*axis, 4).ok() == Some(1) {
                let conv: Vec<Option<Blocked>> = fs.iter().map(|f| match &**f { Feat::Plain(t) => Some(blocked::to_blocked(t)), _ => None }).collect();
                let bs: Vec<&Blocked> = fs.iter().zip(&conv).map(|(f, c)| match (&**f, c) { (Feat::Blocked(b), _) => b, (_, Some(b)) => b, _ => unreachable!() }).collect();
                let (n, h, w) = (bs[0].n(), bs[0].h(), bs[0].w());
                let c: usize = bs.iter().map(|b| b.c).sum();
                if bs.iter().all(|b| (b.n(), b.h(), b.w()) == (n, h, w)) && c == scale.len() {
                    return Ok(Feat::Blocked(blocked::concat_affine(&bs, scale, shift, *relu)));
                }
            }
            drop(fs);
            // otherwise the two steps as they were
            let ts: Vec<Tensor> = ins.iter().map(|s| plain(vals, s)).collect();
            let a = axis_of(*axis, ts[0].ndim())?;
            let x = concat(&ts, a)?;
            if x.ndim() < 2 || x.dim(1) != scale.len() {
                return Err(format!("batch norm over {} channels got {:?}", scale.len(), x.dims()));
            }
            Feat::Plain(norm::channel_affine(&x, scale, shift, *relu))
        }
        Kern::Concat(axis) => {
            // blocked inputs along channels, each a whole number of blocks (no padding lanes): one copy per image, the
            // same values as the plain concat re-blocked
            // (plain 4-d inputs among them are blocked first: an exact copy, cheaper than unblocking the rest)
            let fs: Vec<_> = ins.iter().map(|s| get(vals, s)).collect();
            let whole = |f: &Feat| match f {
                Feat::Blocked(b) => b.c % blocked::CB == 0,
                Feat::Plain(t) => t.ndim() == 4 && t.dim(1) % blocked::CB == 0,
            };
            let any_blocked = fs.iter().any(|f| matches!(&**f, Feat::Blocked(_)));
            if any_blocked && fs.iter().all(|f| whole(f)) && axis_of(*axis, 4).ok() == Some(1) {
                let conv: Vec<Option<Blocked>> = fs.iter().map(|f| match &**f { Feat::Plain(t) => Some(blocked::to_blocked(t)), _ => None }).collect();
                let bs: Vec<&Blocked> = fs.iter().zip(&conv).map(|(f, c)| match (&**f, c) { (Feat::Blocked(b), _) => b, (_, Some(b)) => b, _ => unreachable!() }).collect();
                let (n, h, w) = (bs[0].n(), bs[0].h(), bs[0].w());
                if bs.iter().all(|b| (b.n(), b.h(), b.w()) == (n, h, w)) {
                    return Ok(Feat::Blocked(blocked::concat(&bs)));
                }
            }
            drop(fs);
            let ts: Vec<Tensor> = ins.iter().map(|s| plain(vals, s)).collect();
            let a = axis_of(*axis, ts[0].ndim())?;
            Feat::Plain(concat(&ts, a)?)
        }
        Kern::Flatten(axis) => {
            let x = plain(vals, &ins[0]);
            let a = axis_of(*axis, x.ndim())?;
            let outer: usize = x.dims()[..a].iter().product();
            Feat::Plain(x.reshape(&[outer, x.numel() / outer.max(1)]))
        }
        Kern::Reshape(shape) => Feat::Plain(reshape(plain(vals, &ins[0]), shape)?),
        Kern::Upsample { c, h, w, fh, fw, a, ones, ones_first, b } => {
            let x = get(vals, &ins[0]);
            let d = x.dims();
            if d.len() == 4 && d[1..] == [*c, *h, *w] && d[0] > 0 {
                match &*x {
                    Feat::Blocked(bx) => Feat::Blocked(blocked::upsample(bx, *fh, *fw)),
                    Feat::Plain(t) => Feat::Plain(Tensor::from_vec(blocked::upsample_planes(t.data(), d[0] * c, *h, *w, 1, *fh, *fw), vec![d[0], *c, h * fh, w * fw])),
                }
            } else {
                // any other shape: the three original ops
                let t = reshape(x.to_plain(), a)?;
                let t = if *ones_first { binary(BinOp::Mul, ones, &t) } else { binary(BinOp::Mul, &t, ones) };
                Feat::Plain(reshape(t, b)?)
            }
        }
        Kern::Linear { w, q, b, act } => {
            let x = plain(vals, &ins[0]);
            if x.dim(-1) != w.dim(1) {
                return Err(format!("linear: input {:?} vs weight {:?}", x.dims(), w.dims()));
            }
            // a few rows are bound by weight bandwidth: read the compact form directly
            match q {
                Some(q) if x.numel() / w.dim(1) <= linalg::GEMV_MAX_ROWS => Feat::Plain(crate::kernels::quant::linear_q(&x, q, b.as_ref(), *act)),
                _ => Feat::Plain(linalg::linear(&x, w, b.as_ref(), *act)),
            }
        }
        Kern::Gemm { alpha, beta, ta, tb } => {
            let (a, b) = (plain(vals, &ins[0]), plain(vals, &ins[1]));
            let mut y = linalg::matmul_t(&a, &b, *ta, *tb);
            if *alpha != 1.0 {
                y = map(&y, |v| v * alpha);
            }
            if let Some(c) = ins.get(2) {
                let c = plain(vals, c);
                let c = if *beta != 1.0 { map(&c, |v| v * beta) } else { c };
                y = binary(BinOp::Add, &y, &c);
            }
            Feat::Plain(y)
        }
        Kern::MatMul => Feat::Plain(linalg::matmul(&plain(vals, &ins[0]), &plain(vals, &ins[1]))),
        Kern::Softmax(axis) => {
            let x = plain(vals, &ins[0]);
            let a = axis_of(*axis, x.ndim())?;
            Feat::Plain(softmax_axis(&x, a.min(x.ndim() - 1)))
        }
        Kern::Identity => get(vals, &ins[0]).into_owned(),
        Kern::Slice { axis, start, end } => {
            let x = plain(vals, &ins[0]);
            let (a, s, e) = slice_range(x.dims(), *axis, *start, *end)?;
            Feat::Plain(slice_axis(&x, a, s, e))
        }
        Kern::Transpose(perm) => Feat::Plain(transpose(&plain(vals, &ins[0]), perm)?),
        Kern::Resize { fh, fw } => {
            let x = get(vals, &ins[0]);
            let d = x.dims().to_vec();
            if d.len() < 2 {
                return Err(format!("resize of {d:?}"));
            }
            match &*x {
                Feat::Blocked(bx) => Feat::Blocked(blocked::upsample(bx, *fh, *fw)),
                Feat::Plain(t) => {
                    let (h, w) = (d[d.len() - 2], d[d.len() - 1]);
                    let planes = t.numel() / (h * w).max(1);
                    let mut od = d.clone();
                    od[d.len() - 2] *= fh;
                    od[d.len() - 1] *= fw;
                    Feat::Plain(Tensor::from_vec(blocked::upsample_planes(t.data(), planes, h, w, 1, *fh, *fw), od))
                }
            }
        }
    })
}

/// The axis and `start..end` of a Slice on `dims` (ONNX rules: negatives from the end, clamped; empty is an error).
pub(crate) fn slice_range(dims: &[usize], axis: i64, start: i64, end: i64) -> Result<(usize, usize, usize)> {
    let a = axis_of(axis, dims.len())?;
    let d = dims[a] as i64;
    let fix = |v: i64| (if v < 0 { v + d } else { v }).clamp(0, d) as usize;
    let (s, e) = (fix(start), fix(end));
    if e <= s {
        return Err(format!("slice {start}..{end} of a dim of {d} is empty"));
    }
    Ok((a, s, e))
}

fn slice_axis(x: &Tensor, a: usize, s: usize, e: usize) -> Tensor {
    let d = x.dims();
    let inner: usize = d[a + 1..].iter().product();
    let outer: usize = d[..a].iter().product();
    let (n, m) = (d[a] * inner, (e - s) * inner);
    let src = x.data();
    let mut out = Vec::with_capacity(outer * m);
    for o in 0..outer {
        out.extend_from_slice(&src[o * n + s * inner..][..m]);
    }
    let mut od = d.to_vec();
    od[a] = e - s;
    Tensor::from_vec(out, od)
}

/// Output dim `i` is input dim `perm[i]`.
pub(crate) fn transpose(x: &Tensor, perm: &[usize]) -> Result<Tensor> {
    let d = x.dims();
    let nd = d.len();
    let mut seen = vec![false; nd];
    if perm.len() != nd || perm.iter().any(|&p| p >= nd || std::mem::replace(&mut seen[p], true)) {
        return Err(format!("transpose perm {perm:?} of {d:?}"));
    }
    let mut stride = vec![1usize; nd];
    for i in (0..nd.saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * d[i + 1];
    }
    let od: Vec<usize> = perm.iter().map(|&p| d[p]).collect();
    let os: Vec<usize> = perm.iter().map(|&p| stride[p]).collect();
    let src = x.data();
    let mut out = Vec::with_capacity(x.numel());
    let mut idx = vec![0usize; nd];
    for _ in 0..x.numel() {
        out.push(src[idx.iter().zip(&os).map(|(i, s)| i * s).sum::<usize>()]);
        for k in (0..nd).rev() {
            idx[k] += 1;
            if idx[k] < od[k] {
                break;
            }
            idx[k] = 0;
        }
    }
    Ok(Tensor::from_vec(out, od))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{export::export, vn, Node};
    use crate::nn::{models, Module};
    use crate::tensor::rng::Rng;

    fn randomize_bn(m: &dyn Module, seed: u64) {
        let mut rng = Rng::new(seed);
        m.visit_buffers("", &mut |n, b| {
            let mut t = b.lock().unwrap();
            let c = t.numel();
            *t = if n.ends_with("running_var") { Tensor::rand_uniform([c], 0.5, 2.0, &mut rng) } else { Tensor::randn([c], &mut rng) };
        });
    }

    fn through_vn(g: &Graph) -> Model {
        Model::new(&vn::from_bytes(&vn::to_bytes(g).unwrap()).unwrap()).unwrap()
    }

    #[test]
    fn exported_models_match_modules() {
        let x = Tensor::randn([2, 3, 32, 32], &mut Rng::new(5));
        let r = models::ResNet::cifar(1, 10);
        randomize_bn(&r, 1);
        r.set_training(false);
        r.prepare_inference();
        let m = through_vn(&export(&r, &[-1, 3, 32, 32]).unwrap());
        // stem + 3 stages x (2 convs [+ downsample]) + GAP + flatten + fc, everything fused
        assert_eq!(m.num_steps(), 1 + 3 * 2 + 2 + 3, "{}", m.summary());
        let (want, got) = (r.infer(&x), m.run1(&x).unwrap());
        assert!(got.allclose(&want, 1e-5, 1e-5), "resnet: {}", got.max_abs_diff(&want));

        let s = models::simple_cnn(3, 10, 32);
        randomize_bn(&s, 2);
        s.set_training(false);
        s.prepare_inference();
        let m = through_vn(&export(&s, &[-1, 3, 32, 32]).unwrap());
        let (want, got) = (s.infer(&x), m.run1(&x).unwrap());
        assert!(got.allclose(&want, 1e-5, 1e-5), "simple_cnn: {}", got.max_abs_diff(&want));
        assert!(m.run1(&Tensor::zeros([1, 3, 16, 16])).is_err(), "wrong input shape must be rejected");
    }

    #[test]
    fn reduce_mean_any_axes() {
        let x = Tensor::randn([2, 3, 4, 5], &mut Rng::new(1));
        let y = reduce_mean(&x, &[1, 3]);
        assert_eq!(y.dims(), &[2, 1, 4, 1]);
        for a in 0..2 {
            for c in 0..4 {
                let mut s = 0.0f64;
                for b in 0..3 {
                    for d in 0..5 {
                        s += x.data()[((a * 3 + b) * 4 + c) * 5 + d] as f64;
                    }
                }
                assert!((y.data()[a * 4 + c] as f64 - s / 15.0).abs() < 1e-6);
            }
        }
    }

    /// Transposed convs (kernels 1-4, strides 1-3, dilations, crops incl. negative = bias-only border) followed by a
    /// batch norm and ReLU: folded into one step, through .vn and the ONNX writer/reader, against a float64
    /// transposed conv written out from its definition.
    /// A DCNv2 block as a graph: offsets and mask predicted by convs from x, the deformable conv with a fused ReLU;
    /// through .vn and through ONNX (opset 19), against the autograd/kernel path computed directly. With
    /// VANILLA_DUMP_DEFORM=DIR the ONNX file and the input/output are written there (for ONNX Runtime).
    #[test]
    fn deform_conv_graph() {
        use crate::kernels::deform::{deform_conv_forward, DeformParams};
        let mut rng = Rng::new(10);
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let (n, c, cout, h, w, og) = (2, 8, 6, 9, 10, 2);
        let x = Tensor::randn([n, c, h, w], &mut rng);
        let wo = Tensor::from_vec(Tensor::randn([2 * og * 9 * c * 9], &mut rng).data().iter().map(|v| v * 0.3).collect(), [2 * og * 9, c, 3, 3]);
        let bo = Tensor::randn([2 * og * 9], &mut rng);
        let wm = Tensor::randn([og * 9, c, 3, 3], &mut rng);
        let bm = Tensor::randn([og * 9], &mut rng);
        let wd = Tensor::randn([cout, c / 2, 3, 3], &mut rng);
        let bd = Tensor::randn([cout], &mut rng);
        let conv = |act| Op::Conv { strides: vec![1, 1], pads: vec![1; 4], dilations: vec![1, 1], groups: 1, act };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, c as i64, h as i64, w as i64])],
            outputs: vec!["y".into()],
            nodes: vec![
                nd("off", conv(Act::None), &["x", "wo", "bo"], "off"),
                nd("mc", conv(Act::None), &["x", "wm", "bm"], "mc"),
                nd("ms", Op::Sigmoid, &["mc"], "m"),
                nd("dc", Op::DeformConv { strides: vec![1, 1], pads: vec![1; 4], dilations: vec![1, 1], groups: 2, offset_groups: og, act: Act::None }, &["x", "wd", "off", "bd", "m"], "d"),
                nd("r", Op::Relu, &["d"], "y"),
            ],
            weights: vec![("wo".into(), wo.clone()), ("bo".into(), bo.clone()), ("wm".into(), wm.clone()), ("bm".into(), bm.clone()), ("wd".into(), wd.clone()), ("bd".into(), bd.clone())],
            meta: vec![],
            quant: vec![],
        };
        let cp = crate::kernels::conv::ConvParams::uniform(2, 1, 1, 1, 1);
        let off = crate::kernels::conv::conv_forward(&x, &wo, Some(&bo), &cp);
        let m = map(&crate::kernels::conv::conv_forward(&x, &wm, Some(&bm), &cp), |v| 1.0 / (1.0 + (-v).exp()));
        let p = DeformParams { pad: [1, 1], groups: 2, offset_groups: og, ..Default::default() };
        let want = map(&deform_conv_forward(&x, &wd, &off, Some(&m), Some(&bd), &p).unwrap(), |v| v.max(0.0));
        let scale = want.data().iter().fold(0f32, |a, v| a.max(v.abs()));
        let check = |m: &Model, what: &str| {
            let got = m.run1(&x).unwrap();
            assert_eq!(got.dims(), want.dims(), "{what}");
            let e = got.max_abs_diff(&want) / scale;
            assert!(e < 1e-5, "{what}: max diff {e:.2e}");
        };
        let mv = through_vn(&g);
        assert!(mv.summary().contains("DeformConv") && mv.summary().contains("act=Relu"), "ReLU fused into the deformable conv:\n{}", mv.summary());
        check(&mv, "vn");
        let onnx = crate::graph::onnx::export(&crate::graph::opt::optimize(&g).unwrap()).unwrap();
        check(&Model::new(&crate::graph::onnx::import(&onnx).unwrap()).unwrap(), "onnx");
        if let Ok(dir) = std::env::var("VANILLA_DUMP_DEFORM") {
            let raw = |t: &Tensor| t.data().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
            std::fs::write(format!("{dir}/dcn.onnx"), &onnx).unwrap();
            std::fs::write(format!("{dir}/dcn_x.f32"), raw(&x)).unwrap();
            std::fs::write(format!("{dir}/dcn_y.f32"), raw(&mv.run1(&x).unwrap())).unwrap();
        }
    }

    #[test]
    fn conv_transpose_matches_float64() {
        let mut rng = Rng::new(9);
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        // (k, s, d, crop t l b r)
        let cases = [(2, 2, 1, [0, 0, 0, 0]), (4, 2, 1, [1, 1, 1, 1]), (3, 2, 1, [1, 1, 0, 0]), (3, 1, 1, [1, 1, 1, 1]), (3, 2, 2, [0, 0, 0, 0]), (1, 3, 1, [0, 0, -2, -2]), (3, 2, 1, [1, 1, 0, -1]), (5, 1, 1, [2, 1, 2, 3])];
        for (ci, &(k, s, d, crop)) in cases.iter().enumerate() {
            let (n, cin, cout, h, w) = (2, 8, 5, 7, 6);
            let x = Tensor::randn([n, cin, h, w], &mut rng);
            let wt = Tensor::randn([cin, cout, k, k], &mut rng);
            let b = Tensor::randn([cout], &mut rng);
            let (g1, b1, m1) = (Tensor::rand_uniform([cout], 0.5, 1.5, &mut rng), Tensor::randn([cout], &mut rng), Tensor::randn([cout], &mut rng));
            let v1 = Tensor::rand_uniform([cout], 0.5, 2.0, &mut rng);
            let g = Graph {
                inputs: vec![("x".into(), vec![-1, cin as i64, h as i64, w as i64])],
                outputs: vec!["y".into()],
                nodes: vec![
                    nd("t", Op::ConvTranspose { strides: vec![s, s], dilations: vec![d, d], crop: crop.to_vec(), act: Act::None }, &["x", "w", "b"], "a"),
                    nd("bn", Op::BatchNorm { eps: 1e-5 }, &["a", "g1", "b1", "m1", "v1"], "c"),
                    nd("r", Op::Relu, &["c"], "y"),
                ],
                weights: vec![("w".into(), wt.clone()), ("b".into(), b.clone()), ("g1".into(), g1.clone()), ("b1".into(), b1.clone()), ("m1".into(), m1.clone()), ("v1".into(), v1.clone())],
                meta: vec![],
                quant: vec![],
            };
            // float64 reference
            let (fh, fw) = ((h - 1) * s + d * (k - 1) + 1, (w - 1) * s + d * (k - 1) + 1);
            let mut full = vec![0.0f64; n * cout * fh * fw];
            for i in 0..n {
                for c in 0..cin {
                    for iy in 0..h {
                        for ix in 0..w {
                            let xv = x.data()[((i * cin + c) * h + iy) * w + ix] as f64;
                            for o in 0..cout {
                                for ky in 0..k {
                                    for kx in 0..k {
                                        full[((i * cout + o) * fh + iy * s + ky * d) * fw + ix * s + kx * d] += xv * wt.data()[((c * cout + o) * k + ky) * k + kx] as f64;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let [t, l, bo, r] = crop;
            let (oh, ow) = ((fh as i64 - t - bo) as usize, (fw as i64 - l - r) as usize);
            let mut want = vec![0.0f64; n * cout * oh * ow];
            for i in 0..n {
                for o in 0..cout {
                    let bn = |v: f64| (((v - m1.data()[o] as f64) / (v1.data()[o] as f64 + 1e-5).sqrt()) * g1.data()[o] as f64 + b1.data()[o] as f64).max(0.0);
                    for y in 0..oh {
                        for xx in 0..ow {
                            let (sy, sx) = (y as i64 + t, xx as i64 + l);
                            let inside = sy >= 0 && sx >= 0 && (sy as usize) < fh && (sx as usize) < fw;
                            let v = if inside { full[((i * cout + o) * fh + sy as usize) * fw + sx as usize] } else { 0.0 } + b.data()[o] as f64;
                            want[((i * cout + o) * oh + y) * ow + xx] = bn(v);
                        }
                    }
                }
            }
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
            let check = |m: &Model, what: &str| {
                let got = m.run1(&x).unwrap();
                assert_eq!(got.dims(), &[n, cout, oh, ow], "case {ci} {what}");
                let e = got.data().iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max) / scale;
                assert!(e < 2e-6, "case {ci} (k{k} s{s} d{d} crop {crop:?}) {what}: rel err {e:.2e}");
            };
            let m = through_vn(&g);
            assert_eq!(m.num_steps(), 1, "case {ci}: batch norm and ReLU folded into the transposed conv\n{}", m.summary());
            check(&m, "vn");
            if crop[0] >= 0 && crop[1] >= 0 {
                let onnx = crate::graph::onnx::export(&crate::graph::opt::optimize(&g).unwrap()).unwrap();
                check(&Model::new(&crate::graph::onnx::import(&onnx).unwrap()).unwrap(), "onnx");
            }
        }
    }

    /// x * sigmoid(x) and x * hardsigmoid(x) collapse into one op; SE gating stays blocked.
    #[test]
    fn gating_patterns_fuse_and_match() {
        let mut rng = Rng::new(2);
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, 16, 5, 5])],
            outputs: vec!["y".into()],
            nodes: vec![
                nd("c", Op::Conv { strides: vec![1, 1], pads: vec![1, 1, 1, 1], dilations: vec![1, 1], groups: 1, act: Act::None }, &["x", "w", "b"], "a"),
                nd("s", Op::Sigmoid, &["a"], "sa"),
                nd("m", Op::Mul, &["a", "sa"], "silu"),
                nd("h", Op::HardSigmoid { alpha: 1.0 / 6.0, beta: 0.5 }, &["silu"], "hs"),
                nd("m2", Op::Mul, &["hs", "silu"], "hsw"),
                nd("gap", Op::GlobalAvgPool, &["hsw"], "p"),
                nd("sq", Op::Sigmoid, &["p"], "gate"),
                nd("se", Op::Mul, &["hsw", "gate"], "y"),
            ],
            weights: vec![("w".into(), Tensor::randn([16, 16, 3, 3], &mut rng)), ("b".into(), Tensor::randn([16], &mut rng))],
            meta: vec![],
            quant: vec![],
        };
        let o = crate::graph::opt::optimize(&g).unwrap();
        let ops: Vec<&str> = o.nodes.iter().map(|n| n.op.name()).collect();
        assert_eq!(ops, ["Conv", "Silu", "HardSwish", "GlobalAvgPool", "Sigmoid", "Mul"]);
        let x = Tensor::randn([2, 16, 5, 5], &mut rng);
        let got = Model::new(&g).unwrap().run1(&x).unwrap();
        // reference, op by op on plain tensors
        let a = conv::conv_forward(&x, g.weight("w").unwrap(), g.weight("b"), &ConvParams::conv2d(1, 1));
        let silu = map(&a, |v| v / (1.0 + (-v).exp()));
        let hsw = map(&silu, |v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0));
        let gate = map(&pool::global_avg_pool(&hsw), |v| 1.0 / (1.0 + (-v).exp()));
        let want = binary(BinOp::Mul, &hsw, &gate);
        assert!(got.allclose(&want, 1e-5, 1e-6), "max diff {}", got.max_abs_diff(&want));
    }

    /// The `reshape * ones -> reshape` upsampling pyvanilla writes becomes one step, and its output has the same
    /// bits as the three ops: blocked and plain inputs, special values, and an input shape the fast path does not take.
    #[test]
    fn upsample_pattern_fuses_bit_identically() {
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let conv = |pad: usize| Op::Conv { strides: vec![1, 1], pads: vec![pad; 4], dilations: vec![1, 1], groups: 1, act: Act::None };
        let mut rng = Rng::new(9);
        let (c, h, w) = (12, 5, 6);
        let weights: Vec<(String, Tensor)> = vec![
            ("w1".into(), Tensor::randn([c, c, 3, 3], &mut rng)),
            ("b1".into(), Tensor::randn([c], &mut rng)),
            ("w2".into(), Tensor::randn([c, c, 1, 1], &mut rng)),
            ("b2".into(), Tensor::randn([c], &mut rng)),
            ("w3".into(), Tensor::randn([5, c, 1, 1], &mut rng)),
            ("b3".into(), Tensor::randn([5], &mut rng)),
            ("ones".into(), Tensor::from_vec(vec![1.0; 6], vec![1, 1, 1, 2, 1, 3])),
        ];
        // blocked: conv -> conv -> upsample -> conv; plain: the graph input itself is upsampled
        let graph = |up_in: &str, input: Vec<i64>, extra_out: bool| {
            let mut outputs = vec!["y".to_string(), "u".to_string()];
            if extra_out {
                outputs.push("ua".into()); // the middle value is used elsewhere: nothing may be fused
            }
            Graph {
                inputs: vec![("x".into(), input)],
                outputs,
                nodes: vec![
                    nd("c1", conv(1), &["x", "w1", "b1"], "a"),
                    nd("c2", conv(0), &["a", "w2", "b2"], "bb"),
                    nd("upa", Op::Reshape { shape: vec![-1, c as i64, h as i64, 1, w as i64, 1] }, &[up_in], "ua"),
                    nd("upb", Op::Mul, &["ua", "ones"], "ub"),
                    nd("upc", Op::Reshape { shape: vec![-1, c as i64, 2 * h as i64, 3 * w as i64] }, &["ub"], "u"),
                    nd("c3", conv(0), &["u", "w3", "b3"], "y"),
                ],
                weights: weights.clone(),
                meta: vec![],
                quant: vec![],
            }
        };
        let bits = |t: &Tensor| t.data().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let mut x = Tensor::randn([2, c, h, w], &mut rng);
        let specials = [f32::NAN, f32::from_bits(0x7f80_0001), f32::from_bits(0xff80_1234), -0.0, 1e-41, -1e-45, f32::INFINITY, f32::NEG_INFINITY, f32::MAX];
        for (i, v) in specials.iter().enumerate() {
            x.data_mut()[i * 37] = *v;
        }
        for (up_in, input) in [("bb", vec![-1, c as i64, h as i64, w as i64]), ("x", vec![-1, c as i64, h as i64, w as i64]), ("x", vec![])] {
            let fused = Model::new(&graph(up_in, input.clone(), false)).unwrap();
            let plain = Model::new(&graph(up_in, input.clone(), true)).unwrap();
            assert!(fused.summary().contains("Upsample 2x3"), "{}", fused.summary());
            assert!(!plain.summary().contains("Upsample"), "{}", plain.summary());
            let xs = if input.is_empty() { x.reshape(&[2, c * h * w]) } else { x.clone() }; // [2, 360]: the fallback
            if input.is_empty() {
                // the convs cannot take a 2-d input, so only check the upsample's own output
                let g = |extra| {
                    let mut g = graph(up_in, input.clone(), extra);
                    g.nodes.retain(|n| n.name.starts_with("up"));
                    g.outputs = if extra { vec!["u".into(), "ua".into()] } else { vec!["u".into()] };
                    Model::new(&g).unwrap()
                };
                let (a, b) = (g(false).run(&[xs.clone()]).unwrap(), g(true).run(&[xs.clone()]).unwrap());
                assert_eq!(bits(&a[0]), bits(&b[0]), "fallback");
                continue;
            }
            let (a, b) = (fused.run(&[xs.clone()]).unwrap(), plain.run(&[xs]).unwrap());
            for k in 0..2 {
                assert_eq!(a[k].dims(), b[k].dims());
                assert_eq!(bits(&a[k]), bits(&b[k]), "{up_in}: output {k}");
            }
        }
        // a constant that is not exactly 1.0 is never taken for ones
        let mut g = graph("bb", vec![-1, c as i64, h as i64, w as i64], false);
        g.weights.last_mut().unwrap().1 = Tensor::from_vec(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0000001], vec![1, 1, 1, 2, 1, 3]);
        assert!(!Model::new(&g).unwrap().summary().contains("Upsample"));
    }

    /// Slice / Transpose / Upsample against index-by-index references, and unchanged through .vn and ONNX.
    #[test]
    fn data_ops_match_references() {
        let mut rng = Rng::new(11);
        let (n, c, h, w) = (2, 6, 3, 5);
        let x = Tensor::randn([n, c, h, w], &mut rng);
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, c as i64, h as i64, w as i64])],
            outputs: vec!["a".into(), "t".into(), "u".into(), "e".into()],
            nodes: vec![
                nd("a", Op::Slice { axis: 1, start: 1, end: -2 }, &["x"], "a"),
                nd("t", Op::Transpose { perm: vec![2, 0, 3, 1] }, &["x"], "t"),
                nd("u", Op::Upsample { scales: vec![2, 3] }, &["x"], "u"),
                nd("e", Op::Slice { axis: -1, start: -100, end: 100 }, &["x"], "e"),
            ],
            weights: vec![],
            meta: vec![],
            quant: vec![],
        };
        let at = |t: &Tensor, i: [usize; 4]| {
            let d = t.dims();
            t.data()[((i[0] * d[1] + i[1]) * d[2] + i[2]) * d[3] + i[3]]
        };
        let models = [
            through_vn(&g),
            Model::new(&crate::graph::onnx::import(&crate::graph::onnx::export(&g).unwrap()).unwrap()).unwrap(),
        ];
        for (k, m) in models.iter().enumerate() {
            let out = m.run(std::slice::from_ref(&x)).unwrap();
            assert_eq!(out[0].dims(), &[n, 3, h, w], "path {k}");
            assert_eq!(out[1].dims(), &[h, n, w, c], "path {k}");
            assert_eq!(out[2].dims(), &[n, c, 2 * h, 3 * w], "path {k}");
            assert_eq!(out[3].data(), x.data(), "path {k}: a slice clamped to the whole axis");
            for b in 0..n {
                for ch in 0..c {
                    for y in 0..h {
                        for xx in 0..w {
                            let v = at(&x, [b, ch, y, xx]);
                            if (1..4).contains(&ch) {
                                assert_eq!(at(&out[0], [b, ch - 1, y, xx]), v);
                            }
                            assert_eq!(at(&out[1], [y, b, xx, ch]), v);
                            for dy in 0..2 {
                                for dx in 0..3 {
                                    assert_eq!(at(&out[2], [b, ch, 2 * y + dy, 3 * xx + dx]), v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Ops the exporter never produces, against straightforward references.
    #[test]
    fn misc_ops_match_references() {
        let mut rng = Rng::new(7);
        let x = Tensor::randn([2, 16, 9, 9], &mut rng);
        let w = Tensor::randn([16, 1, 3, 3], &mut rng);
        let w2 = Tensor::randn([8, 32, 1, 1], &mut rng);
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, 16, 9, 9])],
            outputs: vec!["y".into(), "p".into()],
            nodes: vec![
                // depthwise conv with asymmetric padding (TF "SAME" style), then hardswish
                nd("dw", Op::Conv { strides: vec![2, 2], pads: vec![0, 0, 1, 1], dilations: vec![1, 1], groups: 16, act: Act::None }, &["x", "w", ""], "a"),
                nd("hs", Op::HardSwish, &["a"], "b"),
                nd("sig", Op::Sigmoid, &["x"], "c"),
                nd("mp", Op::MaxPool { kernel: vec![3, 3], strides: vec![2, 2], pads: vec![0, 0, 1, 1], ceil: false }, &["c"], "d"),
                nd("cat", Op::Concat { axis: 1 }, &["b", "d"], "e"),
                nd("pw", Op::Conv { strides: vec![1, 1], pads: vec![0, 0, 0, 0], dilations: vec![1, 1], groups: 1, act: Act::None }, &["e", "w2", ""], "f"),
                nd("clip", Op::Clip { min: -0.5, max: 0.5 }, &["f"], "y"),
                nd("gap", Op::GlobalAvgPool, &["f"], "g"),
                nd("fl", Op::Flatten { axis: 1 }, &["g"], "h"),
                nd("sm", Op::Softmax { axis: 1 }, &["h"], "p"),
            ],
            weights: vec![("w".into(), w.clone()), ("w2".into(), w2.clone())],
            meta: vec![],
            quant: vec![],
        };
        let outs = through_vn(&g).run(std::slice::from_ref(&x)).unwrap();
        // reference
        let xp = pad_spatial(&x, &[0, 0], &[1, 1], 0.0);
        let a = conv::conv_forward(&xp, &w, None, &ConvParams { stride: [1, 2, 2], padding: [0; 3], dilation: [1; 3], groups: 16 });
        let b = map(&a, |v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0));
        let c = map(&x, |v| 1.0 / (1.0 + (-v).exp()));
        let d = pool::max_pool_forward(&pad_spatial(&c, &[0, 0], &[1, 1], f32::NEG_INFINITY), &PoolParams::uniform(2, 3, 2, 0), false).0;
        let e = concat(&[b, d], 1).unwrap();
        let f = conv::conv_forward(&e, &w2, None, &ConvParams::conv2d(1, 0));
        let y = map(&f, |v| v.clamp(-0.5, 0.5));
        assert!(outs[0].allclose(&y, 1e-5, 1e-5), "y: {}", outs[0].max_abs_diff(&y));
        let g = pool::global_avg_pool(&f).flatten_from(1);
        let p = softmax_axis(&g, 1);
        assert!(outs[1].allclose(&p, 1e-5, 1e-6), "p: {}", outs[1].max_abs_diff(&p));
    }
}
