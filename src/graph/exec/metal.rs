//! Running a planned [`Model`] on the Apple GPU (Metal).
//!
//! The same steps as on the CPU (BatchNorm folded, residual adds and ReLU-like activations already in the convs), plus
//! the GPU fusion of an activation step right after a conv into its epilogue. Weights are uploaded once, in
//! [`Model::metal`]. A whole run is one command buffer: every step is encoded, then committed once. A step the GPU
//! cannot run (listed by [`MetalModel::cpu_steps`]) commits the work so far, runs on the CPU (memory is shared: no
//! copies to and from a device), and encoding goes on in a new command buffer.

use super::gpu::{broadcast4, reshape_dims};
use super::*;
use crate::kernels::metal::{bytes, conv_direct, conv_igemm, conv_wino, linear_small, ops, wino_filters, wino_uses, run_n, run_simd, take, Act2, Bin4, ConvP, PBuf, PermP, PoolP};
use crate::runtime::metal::{Arg, Batch, Buf, Gpu};
use std::sync::Arc;

#[derive(Clone)]
struct GVal {
    buf: Arc<PBuf>,
    dims: Vec<usize>,
}

impl GVal {
    fn b(&self) -> &Buf {
        self.buf.buf()
    }
    fn numel(&self) -> usize {
        self.dims.iter().product()
    }
    fn to_tensor(&self) -> Tensor {
        Tensor::from_vec(self.b().as_slice()[..self.numel()].to_vec(), self.dims.clone())
    }
}

fn e<T>(r: crate::runtime::metal::Result<T>) -> Result<T> {
    r.map_err(|e| e.to_string())
}

fn alloc(dims: Vec<usize>) -> Result<GVal> {
    let n = dims.iter().product::<usize>();
    Ok(GVal { buf: Arc::new(e(take(n))?), dims })
}

fn upload(t: &Tensor) -> Result<GVal> {
    let g = alloc(t.dims().to_vec())?;
    g.b().write(t.data());
    Ok(g)
}

fn u(v: usize) -> Arg<'static> {
    Arg::U32(v as u32)
}

/// Activation codes of the shaders (as the CPU and CUDA kernels).
fn code_of_act(a: Act) -> (u32, f32, f32) {
    match a {
        Act::None => (0, 0.0, 0.0),
        Act::Relu => (1, 0.0, 0.0),
        Act::Relu6 => (2, 0.0, 0.0),
        Act::LeakyRelu(s) => (3, s, 0.0),
    }
}

fn code_of_unary(un: Unary) -> (u32, f32, f32) {
    match un {
        Unary::Relu => (1, 0.0, 0.0),
        Unary::LeakyRelu(a) => (3, a, 0.0),
        Unary::Clip(lo, hi) if lo == 0.0 && hi == 6.0 => (2, 0.0, 0.0),
        Unary::Clip(lo, hi) => (4, lo, hi),
        Unary::Sigmoid => (5, 0.0, 0.0),
        Unary::Tanh => (6, 0.0, 0.0),
        Unary::Gelu => (7, 0.0, 0.0),
        Unary::Erf => (8, 0.0, 0.0),
        Unary::Silu => (9, 0.0, 0.0),
        Unary::HardSigmoid(a, b) => (10, a, b),
        Unary::HardSwish => (11, 0.0, 0.0),
    }
}

enum Prep {
    /// a 2-d conv: weights `[cout, cin/groups * kh * kw]`, bias, both activations; `dense` = groups 1 (the GEMM);
    /// `wino`: the Winograd-transformed filters of a 3x3 stride-1 conv (used where [`wino_uses`] says so)
    Conv { w: Buf, b: Buf, dense: bool, wino: Option<Buf>, acts: Act2 },
    Affine { scale: Buf, shift: Buf },
    ConcatAffine { scale: Buf, shift: Buf },
    Linear { w: Buf, b: Buf, acts: Act2 },
    Cpu,
    Plain,
}

pub struct MetalModel<'m> {
    m: &'m Model,
    prep: Vec<Prep>,
    consts: Vec<Vec<Option<GVal>>>,
    out_of: Vec<usize>,
    skip: Vec<bool>,
    free: Vec<Vec<usize>>,
}

impl Model {
    /// Prepare this model for the Apple GPU: kernels compiled, weights uploaded. Fails without a Metal device.
    pub fn metal(&self) -> Result<MetalModel<'_>> {
        let g = e(Gpu::get())?;
        e(ops())?;
        let n = self.steps.len();
        let mut uses = vec![0usize; self.n_slots];
        for st in &self.steps {
            for s in &st.ins {
                if let Src::Val(v) = s {
                    uses[*v] += 1;
                }
            }
        }
        for (_, o) in &self.outputs {
            if let Src::Val(v) = o {
                uses[*v] += 1;
            }
        }
        let (mut prep, mut out_of, mut skip) = (Vec::with_capacity(n), (0..n).collect::<Vec<_>>(), vec![false; n]);
        let free: Vec<Vec<usize>> = self.steps.iter().map(|s| s.free.clone()).collect();
        let mut consts = Vec::with_capacity(n);
        for (i, st) in self.steps.iter().enumerate() {
            consts.push(st.ins.iter().map(|s| if let Src::Const(t) = s { upload(t).map(Some) } else { Ok(None) }).collect::<Result<Vec<_>>>()?);
            // an activation step right after a conv or linear, reading only its output: in its epilogue
            // (the skipped step's free list still runs: the loops visit every step's)
            let fuse = |i: usize, skip: &mut Vec<bool>, out_of: &mut Vec<usize>| -> (u32, f32, f32) {
                if let Some(next) = self.steps.get(i + 1) {
                    if let (Kern::Unary(un), [Src::Val(v)]) = (&next.kern, next.ins.as_slice()) {
                        if *v == self.steps[i].out && uses[*v] == 1 && !skip[i] {
                            out_of[i] = i + 1;
                            skip[i + 1] = true;
                            return code_of_unary(*un);
                        }
                    }
                }
                (0, 0.0, 0.0)
            };
            prep.push(match &st.kern {
                Kern::Conv { fc, .. } => {
                    let wd = fc.weight.dims();
                    let p = &fc.params;
                    if wd.len() != 4 || p.stride[0] != 1 || p.dilation[0] != 1 || p.padding[0] != 0 {
                        Prep::Cpu
                    } else {
                        let (c1, a1, b1) = code_of_act(fc.act);
                        let (c2, a2, b2) = fuse(i, &mut skip, &mut out_of);
                        {
                            let wd = fc.weight.dims();
                            let wino = if wd[2] == 3 && wd[3] == 3 && p.stride[1..] == [1, 1] && p.dilation[1..] == [1, 1] && p.groups == 1 && p.padding[1] == p.padding[2] && p.padding[1] <= 1 && wd[1] >= 16 && wd[0] >= 16 {
                                Some(e(g.upload(&wino_filters(fc.weight.data(), wd[0], wd[1])))?)
                            } else {
                                None
                            };
                            Prep::Conv { w: e(g.upload(fc.weight.data()))?, b: e(g.upload(fc.bias.data()))?, dense: p.groups == 1, wino, acts: Act2 { c1, a1, b1, c2, a2, b2 } }
                        }
                    }
                }
                Kern::Affine { scale, shift, .. } => Prep::Affine { scale: e(g.upload(scale))?, shift: e(g.upload(shift))? },
                Kern::ConcatAffine { scale, shift, .. } => Prep::ConcatAffine { scale: e(g.upload(scale))?, shift: e(g.upload(shift))? },
                Kern::Linear { w, b, act, .. } if w.ndim() == 2 => {
                    let (c1, a1, b1) = code_of_act(*act);
                    let (c2, a2, b2) = fuse(i, &mut skip, &mut out_of);
                    let bias = b.clone().unwrap_or_else(|| Tensor::zeros([w.dim(0)]));
                    Prep::Linear { w: e(g.upload(w.data()))?, b: e(g.upload(bias.data()))?, acts: Act2 { c1, a1, b1, c2, a2, b2 } }
                }
                Kern::Linear { .. } | Kern::Gemm { .. } | Kern::MatMul | Kern::ConvTranspose { .. } | Kern::DeformConv { .. } => Prep::Cpu,
                _ => Prep::Plain,
            });
        }
        Ok(MetalModel { m: self, prep, consts, out_of, skip, free })
    }
}

/// The command buffer being encoded, replaced after a CPU step.
struct Enc(Option<Batch>);

impl Enc {
    fn b(&mut self) -> &mut Batch {
        self.0.get_or_insert_with(|| Gpu::get().unwrap().batch())
    }
    /// Run what is encoded (before the CPU reads a value, or at the end).
    fn flush(&mut self) -> Result<()> {
        match self.0.take() {
            Some(b) => e(b.run()),
            None => Ok(()),
        }
    }
}

impl MetalModel<'_> {
    /// Steps that run on the CPU.
    pub fn cpu_steps(&self) -> Vec<&str> {
        self.m.steps.iter().zip(&self.prep).filter(|(_, p)| matches!(p, Prep::Cpu)).map(|(s, _)| s.name.as_str()).collect()
    }

    pub fn run1(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.run(std::slice::from_ref(x))?.remove(0))
    }

    /// Run with the inputs in graph order; the outputs in graph order.
    pub fn run(&self, xs: &[Tensor]) -> Result<Vec<Tensor>> {
        let ins = self.upload_inputs(xs)?;
        let outs = self.run_device(&ins)?;
        Ok(outs.into_iter().map(|o| o.map_or_else(|t| t, |g| g.to_tensor())).collect())
    }

    /// Median and best wall time of one run in ms (encode, commit, wait), inputs already in GPU buffers, over at
    /// least `min_runs` runs and `seconds`.
    pub fn bench(&self, xs: &[Tensor], seconds: f64, min_runs: usize) -> Result<(f64, f64)> {
        let ins = self.upload_inputs(xs)?;
        for _ in 0..3 {
            self.run_device(&ins)?;
        }
        let (mut ts, end) = (Vec::new(), std::time::Instant::now() + std::time::Duration::from_secs_f64(seconds));
        while std::time::Instant::now() < end || ts.len() < min_runs {
            let t0 = std::time::Instant::now();
            self.run_device(&ins)?;
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok((ts[ts.len() / 2], ts[0]))
    }

    /// GPU time of every step in ms (each its own command buffer), averaged over `reps` runs: (name, what, shape, ms).
    #[allow(clippy::type_complexity)]
    pub fn profile(&self, xs: &[Tensor], reps: usize) -> Result<Vec<(String, String, Vec<usize>, f64)>> {
        let ins = self.upload_inputs(xs)?;
        let m = self.m;
        let mut acc: Vec<(String, String, Vec<usize>, f64)> = Vec::new();
        for r in 0..reps + 1 {
            let mut vals: Vec<Option<GVal>> = vec![None; m.n_slots];
            for ((_, _, s), x) in m.inputs.iter().zip(&ins) {
                vals[*s] = Some(x.clone());
            }
            let mut k = 0;
            for (i, st) in m.steps.iter().enumerate() {
                if !self.skip[i] {
                    let mut enc = Enc(None);
                    let t0 = std::time::Instant::now();
                    let y = self.step(i, &vals, &mut enc).map_err(|err| format!("{}: {err}", st.name))?;
                    let ms = match enc.0.take() {
                        Some(b) => e(b.run_timed())?,
                        None => t0.elapsed().as_secs_f64() * 1e3,
                    };
                    if r == 1 {
                        let mut what = describe(&st.kern);
                        if self.out_of[i] != i {
                            what += " +act";
                        }
                        acc.push((st.name.clone(), what, y.dims.clone(), 0.0));
                    }
                    if r > 0 {
                        acc[k].3 += ms / reps as f64;
                    }
                    k += 1;
                    vals[m.steps[self.out_of[i]].out] = Some(y);
                }
                for v in &self.free[i] {
                    vals[*v] = None;
                }
            }
        }
        Ok(acc)
    }

    fn upload_inputs(&self, xs: &[Tensor]) -> Result<Vec<GVal>> {
        let m = self.m;
        if xs.len() != m.inputs.len() {
            return Err(format!("model takes {} inputs, got {}", m.inputs.len(), xs.len()));
        }
        m.inputs
            .iter()
            .zip(xs)
            .map(|((name, dims, _), x)| {
                let ok = dims.is_empty() || (dims.len() == x.ndim() && dims.iter().zip(x.dims()).all(|(&d, &a)| d < 0 || d as usize == a));
                if !ok {
                    return Err(format!("input {name:?}: expected shape {dims:?}, got {:?}", x.dims()));
                }
                upload(x)
            })
            .collect()
    }

    fn run_device(&self, ins: &[GVal]) -> Result<Vec<std::result::Result<GVal, Tensor>>> {
        let m = self.m;
        let mut vals: Vec<Option<GVal>> = vec![None; m.n_slots];
        for ((_, _, s), x) in m.inputs.iter().zip(ins) {
            vals[*s] = Some(x.clone());
        }
        let mut enc = Enc(None);
        for (i, st) in m.steps.iter().enumerate() {
            if !self.skip[i] {
                let y = self.step(i, &vals, &mut enc).map_err(|err| format!("{}: {err}", st.name))?;
                vals[m.steps[self.out_of[i]].out] = Some(y);
            }
            for v in &self.free[i] {
                vals[*v] = None;
            }
        }
        enc.flush()?;
        m.outputs
            .iter()
            .map(|(_, o)| match o {
                Src::Val(v) => vals[*v].clone().map(Ok).ok_or_else(|| "graph output was never produced".to_string()),
                Src::Const(t) => Ok(Err(t.clone())),
            })
            .collect()
    }

    fn input<'a>(&'a self, i: usize, k: usize, vals: &'a [Option<GVal>]) -> Result<&'a GVal> {
        match &self.m.steps[i].ins[k] {
            Src::Val(v) => vals[*v].as_ref().ok_or_else(|| "value used after it was freed".to_string()),
            Src::Const(_) => Ok(self.consts[i][k].as_ref().unwrap()),
        }
    }

    /// The CPU step, after the GPU work so far (shared memory: the inputs are read in place).
    fn on_cpu(&self, i: usize, vals: &[Option<GVal>], enc: &mut Enc) -> Result<GVal> {
        enc.flush()?;
        let st = &self.m.steps[i];
        let mut host: Vec<Option<Feat>> = vec![None; self.m.n_slots];
        for s in &st.ins {
            if let Src::Val(v) = s {
                let g = vals[*v].as_ref().ok_or("value used after it was freed")?;
                host[*v] = Some(Feat::Plain(g.to_tensor()));
            }
        }
        let mut y = exec(st, &mut host)?.into_plain();
        if self.out_of[i] != i {
            // the fused activation step, on the CPU too
            let next = &self.m.steps[self.out_of[i]];
            let mut h2: Vec<Option<Feat>> = vec![None; self.m.n_slots];
            h2[st.out] = Some(Feat::Plain(y));
            y = exec(next, &mut h2)?.into_plain();
        }
        upload(&y)
    }

    fn pad(&self, x: &GVal, bg: &[usize], en: &[usize], fill: f32, enc: &mut Enc) -> Result<GVal> {
        let o = e(ops())?;
        let d = &x.dims;
        let (oh, ow) = (d[2] + bg[0] + en[0], d[3] + bg[1] + en[1]);
        let y = alloc(vec![d[0], d[1], oh, ow])?;
        run_n(enc.b(), &o.pad, y.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(y.numel()), u(d[2]), u(d[3]), u(oh), u(ow), u(bg[0]), u(bg[1]), Arg::F32(fill)]);
        Ok(y)
    }

    fn step(&self, i: usize, vals: &[Option<GVal>], enc: &mut Enc) -> Result<GVal> {
        let st = &self.m.steps[i];
        let o = e(ops())?;
        if matches!(self.prep[i], Prep::Cpu) {
            return self.on_cpu(i, vals, enc);
        }
        Ok(match (&st.kern, &self.prep[i]) {
            (Kern::Conv { fc, pad, residual }, Prep::Conv { w, b, dense, wino, acts }) => {
                let x0 = self.input(i, 0, vals)?;
                if x0.dims.len() != 4 {
                    return self.on_cpu(i, vals, enc);
                }
                let x = match pad {
                    Some((bg, en)) => self.pad(x0, bg, en, 0.0, enc)?,
                    None => x0.clone(),
                };
                let res = if *residual { Some(self.input(i, 1, vals)?) } else { None };
                let [n, c, h, wd] = [x.dims[0], x.dims[1], x.dims[2], x.dims[3]];
                let p = &fc.params;
                let wdims = fc.weight.dims();
                let (cout, kh, kw) = (wdims[0], wdims[2], wdims[3]);
                if c != wdims[1] * p.groups {
                    return Err(format!("conv expects {} channels, got {c}", wdims[1] * p.groups));
                }
                let oh = (h + 2 * p.padding[1] - p.dilation[1] * (kh - 1) - 1) / p.stride[1] + 1;
                let ow = (wd + 2 * p.padding[2] - p.dilation[2] * (kw - 1) - 1) / p.stride[2] + 1;
                let y = alloc(vec![n, cout, oh, ow])?;
                let cp = ConvP {
                    n: n as u32,
                    c: c as u32,
                    h: h as u32,
                    w: wd as u32,
                    cout: cout as u32,
                    oh: oh as u32,
                    ow: ow as u32,
                    kh: kh as u32,
                    kw: kw as u32,
                    sy: p.stride[1] as u32,
                    sx: p.stride[2] as u32,
                    py: p.padding[1] as u32,
                    px: p.padding[2] as u32,
                    dy: p.dilation[1] as u32,
                    dx: p.dilation[2] as u32,
                    groups: p.groups as u32,
                    k: (wdims[1] * kh * kw) as u32,
                    npix: (n * oh * ow) as u32,
                    has_res: res.is_some() as u32,
                    a: *acts,
                };
                if let Some(u) = wino.as_ref().filter(|_| wino_uses(&cp)) {
                    e(conv_wino(enc.b(), x.b(), u, b, res.map(|r| r.b()), y.b(), &cp))?;
                } else if *dense {
                    e(conv_igemm(enc.b(), x.b(), w, b, res.map(|r| r.b()), y.b(), &cp))?;
                } else {
                    e(conv_direct(enc.b(), x.b(), w, b, res.map(|r| r.b()), y.b(), &cp))?;
                }
                y
            }
            (Kern::Linear { w: wt, .. }, Prep::Linear { w, b, acts }) => {
                // a 1x1 conv: x [rows, in] is [rows, in, 1, 1]
                let x = self.input(i, 0, vals)?;
                let (out_f, in_f) = (wt.dim(0), wt.dim(1));
                if x.dims.last() != Some(&in_f) {
                    return Err(format!("linear: input {:?} vs weight {:?}", x.dims, wt.dims()));
                }
                let rows = x.numel() / in_f;
                let mut od = x.dims.clone();
                *od.last_mut().unwrap() = out_f;
                let y = alloc(od)?;
                let cp = ConvP { n: rows as u32, c: in_f as u32, h: 1, w: 1, cout: out_f as u32, oh: 1, ow: 1, kh: 1, kw: 1, sy: 1, sx: 1, dy: 1, dx: 1, groups: 1, k: in_f as u32, npix: rows as u32, a: *acts, ..Default::default() };
                if rows <= 8 {
                    e(linear_small(enc.b(), x.b(), w, b, y.b(), &cp))?;
                } else {
                    e(conv_igemm(enc.b(), x.b(), w, b, None, y.b(), &cp))?;
                }
                y
            }
            (Kern::Affine { relu, .. }, Prep::Affine { scale, shift }) => {
                let x = self.input(i, 0, vals)?;
                if x.dims.len() < 2 || x.dims[1] != scale.n {
                    return Err(format!("batch norm over {} channels got {:?}", scale.n, x.dims));
                }
                let y = alloc(x.dims.clone())?;
                let hw = x.numel() / (x.dims[0] * x.dims[1]).max(1);
                run_n(enc.b(), &o.affine, x.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), Arg::Buf(scale, 0), Arg::Buf(shift, 0), u(x.numel()), u(x.dims[1]), u(hw), u(*relu as usize)]);
                y
            }
            (Kern::Unary(un), _) => {
                let x = self.input(i, 0, vals)?;
                let y = alloc(x.dims.clone())?;
                let (c, a, bb) = code_of_unary(*un);
                run_n(enc.b(), &o.unary, x.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(x.numel()), Arg::U32(c), Arg::F32(a), Arg::F32(bb)]);
                y
            }
            (Kern::MaxPool { .. } | Kern::AvgPool(_), _) => {
                let (p, pad, is_max) = match &st.kern {
                    Kern::MaxPool { p, pad } => (p, pad.clone(), true),
                    Kern::AvgPool(p) => (p, None, false),
                    _ => unreachable!(),
                };
                let x0 = self.input(i, 0, vals)?;
                if x0.dims.len() != 4 || p.kernel[0] != 1 || p.stride[0] != 1 || p.padding[0] != 0 {
                    return self.on_cpu(i, vals, enc);
                }
                let x = match &pad {
                    Some((bg, en)) => self.pad(x0, bg, en, f32::NEG_INFINITY, enc)?,
                    None => x0.clone(),
                };
                let (h, w) = (x.dims[2], x.dims[3]);
                if p.padding[1] * 2 > p.kernel[1] || p.padding[2] * 2 > p.kernel[2] || h + 2 * p.padding[1] < p.kernel[1] || w + 2 * p.padding[2] < p.kernel[2] {
                    return self.on_cpu(i, vals, enc);
                }
                // ceil mode keeps a last window only if it starts inside the input or its start padding: with the
                // asymmetric pads applied above, that is the original size plus the start pad (ONNX/PyTorch)
                let lim = |ax: usize, inp: usize, pd: usize| match &pad {
                    Some((bg, _)) => x0.dims[2 + ax] + bg[ax],
                    None => inp + pd,
                };
                let out = |ax: usize, inp: usize, k: usize, s: usize, pd: usize| {
                    let num = inp + 2 * pd - k;
                    let mut o = if p.ceil_mode { num.div_ceil(s) } else { num / s } + 1;
                    if p.ceil_mode && (o - 1) * s >= lim(ax, inp, pd) {
                        o -= 1;
                    }
                    o
                };
                let (oh, ow) = (out(0, h, p.kernel[1], p.stride[1], p.padding[1]), out(1, w, p.kernel[2], p.stride[2], p.padding[2]));
                let y = alloc(vec![x.dims[0], x.dims[1], oh, ow])?;
                let pp = PoolP {
                    n: y.numel() as u32,
                    h: h as u32,
                    w: w as u32,
                    oh: oh as u32,
                    ow: ow as u32,
                    kh: p.kernel[1] as u32,
                    kw: p.kernel[2] as u32,
                    sy: p.stride[1] as u32,
                    sx: p.stride[2] as u32,
                    py: p.padding[1] as u32,
                    px: p.padding[2] as u32,
                    count_pad: p.count_include_pad as u32,
                };
                let k = if is_max { &o.maxpool } else { &o.avgpool };
                run_n(enc.b(), k, y.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), Arg::Bytes(bytes(&pp))]);
                y
            }
            (Kern::GlobalAvgPool, _) | (Kern::ReduceMean(..), _) => {
                let x = self.input(i, 0, vals)?;
                let r = x.dims.len();
                let dims = match &st.kern {
                    Kern::ReduceMean(axes, keep) => {
                        let mut ax: Vec<usize> = axes.iter().map(|&a| if a < 0 { (a + r as i64) as usize } else { a as usize }).collect();
                        ax.sort_unstable();
                        ax.dedup();
                        if r < 3 || ax != (2..r).collect::<Vec<_>>() {
                            return self.on_cpu(i, vals, enc);
                        }
                        if *keep { [vec![x.dims[0], x.dims[1]], vec![1; r - 2]].concat() } else { vec![x.dims[0], x.dims[1]] }
                    }
                    _ if r < 3 => return self.on_cpu(i, vals, enc),
                    _ => vec![x.dims[0], x.dims[1], 1, 1],
                };
                let planes = x.dims[0] * x.dims[1];
                let y = alloc(dims)?;
                run_simd(enc.b(), &o.plane_mean, planes, &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(planes), u(x.numel() / planes.max(1))]);
                y
            }
            (Kern::Binary(op), _) => {
                let (a, b) = (self.input(i, 0, vals)?, self.input(i, 1, vals)?);
                let Some((od, sa, sb)) = broadcast4(&a.dims, &b.dims) else { return self.on_cpu(i, vals, enc) };
                let r = a.dims.len().max(b.dims.len());
                let at = |d: &[usize], k: usize| if k + d.len() >= r { d[k + d.len() - r] } else { 1 };
                let y = alloc((0..r).map(|k| at(&a.dims, k).max(at(&b.dims, k))).collect())?;
                let code = match op {
                    BinOp::Add => 0,
                    BinOp::Sub => 1,
                    BinOp::Mul => 2,
                    BinOp::Div => 3,
                };
                if a.dims == b.dims {
                    run_n(enc.b(), &o.binary_same, a.numel(), &[Arg::Buf(a.b(), 0), Arg::Buf(b.b(), 0), Arg::Buf(y.b(), 0), Arg::U32(code), u(a.numel())]);
                } else {
                    let s = |v: [usize; 4]| v.map(|x| x as u32);
                    let bp = Bin4 { op: code, n: y.numel() as u32, d1: od[1] as u32, d2: od[2] as u32, d3: od[3] as u32, sa: s(sa), sb: s(sb) };
                    run_n(enc.b(), &o.binary4, y.numel(), &[Arg::Buf(a.b(), 0), Arg::Buf(b.b(), 0), Arg::Buf(y.b(), 0), Arg::Bytes(bytes(&bp))]);
                }
                y
            }
            (Kern::Concat(axis), _) | (Kern::ConcatAffine { axis, .. }, _) => {
                let xs: Vec<&GVal> = (0..st.ins.len()).map(|k| self.input(i, k, vals)).collect::<Result<_>>()?;
                let r = xs[0].dims.len();
                let a = axis_of(*axis, r)?;
                if a >= r || xs.iter().any(|x| x.dims.len() != r || x.dims[..a] != xs[0].dims[..a] || x.dims[a + 1..] != xs[0].dims[a + 1..]) {
                    return Err(format!("concat: shapes {:?}", xs.iter().map(|x| x.dims.clone()).collect::<Vec<_>>()));
                }
                let mut od = xs[0].dims.clone();
                od[a] = xs.iter().map(|x| x.dims[a]).sum();
                let y = alloc(od.clone())?;
                let inner_y: usize = od[a..].iter().product();
                let mut off = 0;
                for x in &xs {
                    let inner_x: usize = x.dims[a..].iter().product();
                    run_n(enc.b(), &o.concat_part, x.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(x.numel()), u(inner_x), u(inner_y), u(off)]);
                    off += inner_x;
                }
                if let (Kern::ConcatAffine { relu, .. }, Prep::ConcatAffine { scale, shift }) = (&st.kern, &self.prep[i]) {
                    if a != 1 || od[1] != scale.n {
                        return self.on_cpu(i, vals, enc);
                    }
                    let hw = y.numel() / (od[0] * od[1]).max(1);
                    run_n(enc.b(), &o.affine, y.numel(), &[Arg::Buf(y.b(), 0), Arg::Buf(y.b(), 0), Arg::Buf(scale, 0), Arg::Buf(shift, 0), u(y.numel()), u(od[1]), u(hw), u(*relu as usize)]);
                }
                y
            }
            (Kern::Flatten(axis), _) => {
                let x = self.input(i, 0, vals)?;
                let a = axis_of(*axis, x.dims.len())?;
                let outer: usize = x.dims[..a].iter().product();
                GVal { buf: x.buf.clone(), dims: vec![outer, x.numel() / outer.max(1)] }
            }
            (Kern::Reshape(shape), _) => {
                let x = self.input(i, 0, vals)?;
                GVal { buf: x.buf.clone(), dims: reshape_dims(&x.dims, shape)? }
            }
            (Kern::Identity, _) => self.input(i, 0, vals)?.clone(),
            (Kern::Upsample { c, h, w, fh, fw, .. }, _) => {
                let x = self.input(i, 0, vals)?;
                if x.dims.len() != 4 || x.dims[1..] != [*c, *h, *w] {
                    return self.on_cpu(i, vals, enc);
                }
                let y = alloc(vec![x.dims[0], *c, h * fh, w * fw])?;
                run_n(enc.b(), &o.upsample, y.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(y.numel()), u(*h), u(*w), u(*fh), u(*fw)]);
                y
            }
            (Kern::Resize { fh, fw }, _) => {
                let x = self.input(i, 0, vals)?;
                let nd = x.dims.len();
                if nd < 2 {
                    return self.on_cpu(i, vals, enc);
                }
                let (h, w) = (x.dims[nd - 2], x.dims[nd - 1]);
                let mut od = x.dims.clone();
                od[nd - 2] *= fh;
                od[nd - 1] *= fw;
                let y = alloc(od)?;
                run_n(enc.b(), &o.upsample, y.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(y.numel()), u(h), u(w), u(*fh), u(*fw)]);
                y
            }
            (Kern::Slice { axis, start, end }, _) => {
                let x = self.input(i, 0, vals)?;
                let (a, s, e2) = crate::graph::exec::slice_range(&x.dims, *axis, *start, *end)?;
                let inner: usize = x.dims[a + 1..].iter().product();
                let mut od = x.dims.clone();
                od[a] = e2 - s;
                let y = alloc(od)?;
                run_n(enc.b(), &o.slice, y.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(y.numel()), u(x.dims[a] * inner), u((e2 - s) * inner), u(s * inner)]);
                y
            }
            (Kern::Transpose(perm), _) => {
                let x = self.input(i, 0, vals)?;
                let nd = x.dims.len();
                if perm.len() != nd || nd > 6 {
                    return self.on_cpu(i, vals, enc);
                }
                let mut stv = vec![1usize; nd];
                for k in (0..nd.saturating_sub(1)).rev() {
                    stv[k] = stv[k + 1] * x.dims[k + 1];
                }
                let od: Vec<usize> = perm.iter().map(|&p| x.dims[p]).collect();
                let y = alloc(od.clone())?;
                let pad = 6 - nd;
                let mut pp = PermP { n: y.numel() as u32, d: [1; 6], s: [0; 6] };
                for k in 0..nd {
                    pp.d[pad + k] = od[k] as u32;
                    pp.s[pad + k] = stv[perm[k]] as u32;
                }
                run_n(enc.b(), &o.permute6, y.numel(), &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), Arg::Bytes(bytes(&pp))]);
                y
            }
            (Kern::Softmax(axis), _) => {
                let x = self.input(i, 0, vals)?;
                let a = axis_of(*axis, x.dims.len())?;
                if a + 1 != x.dims.len() {
                    return self.on_cpu(i, vals, enc);
                }
                let cols = x.dims[a];
                let rows = x.numel() / cols.max(1);
                let y = alloc(x.dims.clone())?;
                run_simd(enc.b(), &o.softmax_rows, rows, &[Arg::Buf(x.b(), 0), Arg::Buf(y.b(), 0), u(rows), u(cols)]);
                y
            }
            _ => return self.on_cpu(i, vals, enc),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{vn, Act, Graph, Node, Op};
    use crate::tensor::rng::Rng;

    fn nd(name: &str, op: Op, ins: &[&str], out: &str) -> Node {
        Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] }
    }

    /// Metal against the CPU plan, through the .vn format; max difference relative to the output's largest value.
    fn check(g: &Graph, xs: &[Tensor], tol: f32, what: &str) {
        let m = Model::new(&vn::from_bytes(&vn::to_bytes(g).unwrap()).unwrap()).unwrap();
        if !Gpu::available() {
            eprintln!("no Metal device: skipped");
            return;
        }
        let gm = m.metal().unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(gm.cpu_steps().is_empty(), "{what}: steps on the CPU: {:?}", gm.cpu_steps());
        let (want, got) = (m.run(xs).unwrap_or_else(|e| panic!("{what}: cpu: {e}")), gm.run(xs).unwrap_or_else(|e| panic!("{what}: metal: {e}")));
        let big = |t: &Tensor| t.data().iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
        for (w, gv) in want.iter().zip(&got) {
            assert_eq!(w.dims(), gv.dims(), "{what}");
            assert!(gv.data().iter().all(|v| v.is_finite()), "{what}: non-finite output");
            let d = gv.max_abs_diff(w) / big(w);
            eprintln!("{what}: max diff {d:.2e}");
            assert!(d < tol, "{what}: max diff {d:.2e}");
        }
    }

    #[test]
    fn convs_match_cpu() {
        let mut r = Rng::new(3);
        // (cin, cout, h, w, k, stride, pad, dilation, groups, residual)
        let cases = [
            (3, 16, 17, 19, 3, 1, 1, 1, 1, false),
            (16, 32, 14, 14, 3, 2, 1, 1, 1, true),
            (64, 64, 9, 9, 1, 1, 0, 1, 1, true),
            (24, 40, 13, 11, 5, 1, 2, 2, 1, false),
            (130, 70, 7, 7, 3, 1, 1, 1, 1, false),
            (32, 32, 15, 15, 3, 1, 1, 1, 32, false),
            (24, 24, 16, 16, 5, 2, 2, 1, 24, true),
            (32, 64, 9, 9, 3, 1, 1, 1, 8, false),
            // Winograd (see wino_uses): fewer than 128 channels with 256-1024 tiles, odd sizes, padding 0 and 1
            (32, 48, 33, 31, 3, 1, 1, 1, 1, false),
            (40, 24, 30, 30, 3, 1, 0, 1, 1, true),
            // 128+ channels (batch 3 only: 50k tiles x channels)
            (128, 64, 30, 30, 3, 1, 1, 1, 1, true),
        ];
        let acts = [Act::None, Act::Relu, Act::Relu6, Act::LeakyRelu(0.1)];
        for (ci, &(cin, cout, h, w, k, s, p, d, gr, res)) in cases.iter().enumerate() {
            for batch in [1, 3] {
                let act = acts[ci % acts.len()];
                let conv = Op::Conv { strides: vec![s; 2], pads: vec![p; 4], dilations: vec![d; 2], groups: gr, act };
                let x = Tensor::randn([batch, cin, h, w], &mut r);
                let wt = Tensor::from_vec(Tensor::randn([cout, cin / gr, k, k], &mut r).data().iter().map(|v| v * 0.2).collect(), [cout, cin / gr, k, k]);
                let b = Tensor::randn([cout], &mut r);
                let oh = (h + 2 * p - d * (k - 1) - 1) / s + 1;
                let ow = (w + 2 * p - d * (k - 1) - 1) / s + 1;
                let mut ins = vec!["x", "w", "b"];
                let mut inputs = vec![("x".to_string(), vec![-1, cin as i64, h as i64, w as i64])];
                if res {
                    ins.push("r");
                    inputs.push(("r".into(), vec![-1, cout as i64, oh as i64, ow as i64]));
                }
                let g = Graph { inputs, outputs: vec!["y".into()], nodes: vec![nd("c", conv, &ins, "y")], weights: vec![("w".into(), wt), ("b".into(), b)], ..Default::default() };
                let mut xs = vec![x];
                if res {
                    xs.push(Tensor::randn([batch, cout, oh, ow], &mut r));
                }
                check(&g, &xs, 2e-5, &format!("conv {cin}->{cout} {h}x{w} k{k} s{s} p{p} d{d} g{gr} res {res} b{batch}"));
            }
        }
    }

    /// Linear layers: the small-batch kernel (rows <= 8; in features a multiple of 4 and not) and the GEMM past it.
    #[test]
    fn linears_match_cpu() {
        let mut r = Rng::new(5);
        for &(rows, inf, outf, act) in &[(1, 2048, 37, Act::Relu), (3, 1030, 100, Act::None), (8, 4096, 64, Act::Relu6), (9, 300, 70, Act::None), (2, 7, 5, Act::LeakyRelu(0.1))] {
            let w = Tensor::from_vec(Tensor::randn([outf, inf], &mut r).data().iter().map(|v| v / (inf as f32).sqrt()).collect(), [outf, inf]);
            let b = Tensor::randn([outf], &mut r);
            let g = Graph {
                inputs: vec![("x".into(), vec![-1, inf as i64])],
                outputs: vec!["y".into()],
                nodes: vec![nd("fc", Op::Linear { act }, &["x", "w", "b"], "y")],
                weights: vec![("w".into(), w), ("b".into(), b)],
                ..Default::default()
            };
            check(&g, &[Tensor::randn([rows, inf], &mut r)], 2e-5, &format!("linear {rows}x{inf}->{outf} {act:?}"));
        }
    }

    #[test]
    fn layers_match_cpu() {
        let mut r = Rng::new(4);
        let x = Tensor::randn([2, 16, 12, 12], &mut r);
        let wt = Tensor::from_vec(Tensor::randn([16, 16, 3, 3], &mut r).data().iter().map(|v| v * 0.2).collect(), [16, 16, 3, 3]);
        let b = Tensor::randn([16], &mut r);
        let wf = Tensor::randn([10, 16], &mut r);
        let bf = Tensor::randn([10], &mut r);
        let se = Tensor::randn([1, 16, 1, 1], &mut r);
        for un in [Op::Silu, Op::Sigmoid, Op::HardSwish, Op::Tanh, Op::Gelu, Op::Clip { min: -0.5, max: 0.5 }] {
            let conv = Op::Conv { strides: vec![1; 2], pads: vec![1; 4], dilations: vec![1; 2], groups: 1, act: Act::None };
            let g = Graph {
                inputs: vec![("x".into(), vec![-1, 16, 12, 12])],
                outputs: vec!["y".into(), "p".into()],
                nodes: vec![
                    nd("c", conv, &["x", "w", "b"], "c"),
                    nd("a", un.clone(), &["c"], "a"),
                    nd("m", Op::Mul, &["a", "se"], "m"),
                    nd("mp", Op::MaxPool { kernel: vec![3, 3], strides: vec![2, 2], pads: vec![1; 4], ceil: false }, &["m"], "mp"),
                    nd("ap", Op::AvgPool { kernel: vec![2, 2], strides: vec![2, 2], pads: vec![0; 4], ceil: false, count_include_pad: false }, &["mp"], "ap"),
                    nd("cat", Op::Concat { axis: 1 }, &["ap", "ap"], "cat"),
                    nd("sl", Op::Slice { axis: 1, start: 8, end: 24 }, &["cat"], "sl"),
                    nd("gap", Op::GlobalAvgPool, &["sl"], "gp"),
                    nd("fl", Op::Flatten { axis: 1 }, &["gp"], "f"),
                    nd("fc", Op::Linear { act: Act::None }, &["f", "wf", "bf"], "y"),
                    nd("sm", Op::Softmax { axis: -1 }, &["y"], "p"),
                ],
                weights: vec![("w".into(), wt.clone()), ("b".into(), b.clone()), ("wf".into(), wf.clone()), ("bf".into(), bf.clone()), ("se".into(), se.clone())],
                ..Default::default()
            };
            check(&g, std::slice::from_ref(&x), 2e-5, &format!("layers with {un:?}"));
        }
    }
}
