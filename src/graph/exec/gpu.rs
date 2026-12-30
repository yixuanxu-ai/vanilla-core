//! Running a planned [`Model`] on a CUDA GPU.
//!
//! The same steps as on the CPU (BatchNorm already folded, residual adds and ReLU-like activations already in the convs),
//! plus one GPU-only fusion: an activation step right after a conv (SiLU, sigmoid, hard-swish, ...) runs in that conv's
//! epilogue. Weights are uploaded once, in [`Model::cuda`]. A step the GPU cannot run yet (a 3-d conv, a general MatMul,
//! a softmax over another axis, ...) runs on the CPU with its inputs copied over and back, so every model runs; the
//! steps that did are listed by [`GpuModel::cpu_steps`].

use super::*;
use crate::kernels::cuda::{launch_n, launch_warps, ops, ActCode, IgemmConv, WinoConv};
use crate::runtime::cuda::{Arg, DevBuf, DevPtr, Gpu};
use std::sync::Arc;

#[derive(Clone)]
struct GVal {
    buf: Arc<DevBuf>,
    dims: Vec<usize>,
}

impl GVal {
    fn ptr(&self) -> DevPtr {
        self.buf.ptr
    }
    fn numel(&self) -> usize {
        self.dims.iter().product()
    }
}

enum Prep {
    /// Dense 2-d conv (GEMM path) or grouped/depthwise (direct kernel); `acts` run after the epilogue, in order.
    /// `pair`: the dense conv's two fused activations (for the small-output kernel, which needs `w` and `b` too)
    Conv { dense: Option<IgemmConv>, wino: Option<WinoConv>, w: Option<DevBuf>, b: Option<DevBuf>, first: ActCode, acts: Vec<ActCode>, pair: [ActCode; 2] },
    Affine { scale: DevBuf, shift: DevBuf },
    Linear { conv: IgemmConv },
    /// Runs on the CPU.
    Cpu,
    Plain,
}

pub struct GpuModel<'m> {
    m: &'m Model,
    prep: Vec<Prep>,
    /// Constant inputs, uploaded once: `consts[step][input]`.
    consts: Vec<Vec<Option<GVal>>>,
    /// The step whose output this step writes (its activation step, fused), or itself.
    out_of: Vec<usize>,
    skip: Vec<bool>,
    /// This conv reads the input of the step before it (a batch norm fused into its loads).
    pre_in: Vec<bool>,
    /// Values freed after each step (the graph's, with a fused step's moved to the step that absorbed it).
    free: Vec<Vec<usize>>,
}

fn e<T>(r: crate::runtime::cuda::Result<T>) -> Result<T> {
    r.map_err(|e| e.0)
}

fn act_of_unary(u: Unary) -> ActCode {
    let c = |code, a, b| ActCode { code, a, b };
    match u {
        Unary::Relu => c(1, 0.0, 0.0),
        Unary::LeakyRelu(a) => c(3, a, 0.0),
        Unary::Clip(lo, hi) if lo == 0.0 && hi == 6.0 => c(2, 0.0, 0.0),
        Unary::Clip(lo, hi) => c(4, lo, hi),
        Unary::Sigmoid => c(5, 0.0, 0.0),
        Unary::Tanh => c(6, 0.0, 0.0),
        Unary::Gelu => c(7, 0.0, 0.0),
        Unary::Erf => c(8, 0.0, 0.0),
        Unary::Silu => c(9, 0.0, 0.0),
        Unary::HardSigmoid(a, b) => c(10, a, b),
        Unary::HardSwish => c(11, 0.0, 0.0),
    }
}

fn upload(t: &Tensor) -> Result<GVal> {
    let g = e(Gpu::get())?;
    Ok(GVal { buf: Arc::new(e(g.upload(t.data()))?), dims: t.dims().to_vec() })
}

fn alloc(dims: Vec<usize>) -> Result<GVal> {
    let g = e(Gpu::get())?;
    Ok(GVal { buf: Arc::new(e(g.alloc(dims.iter().product()))?), dims })
}

fn u(v: usize) -> Arg {
    Arg::U32(v as u32)
}

impl Model {
    /// Prepare this model for the GPU: weights uploaded, kernels loaded. Fails if there is no usable CUDA GPU.
    pub fn cuda(&self) -> Result<GpuModel<'_>> {
        e(Gpu::get())?;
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
        let mut pre_in = vec![false; n];
        let mut free: Vec<Vec<usize>> = self.steps.iter().map(|s| s.free.clone()).collect();
        let mut consts = Vec::with_capacity(n);
        for (i, st) in self.steps.iter().enumerate() {
            consts.push(st.ins.iter().map(|s| if let Src::Const(t) = s { upload(t).map(Some) } else { Ok(None) }).collect::<Result<Vec<_>>>()?);
            // a batch norm (+ relu) whose only reader is the dense conv right after it: applied in that conv's loads
            if let (Kern::Affine { scale, .. }, Some(next)) = (&st.kern, self.steps.get(i + 1)) {
                if let (Kern::Conv { fc, pad: None, .. }, Some(Src::Val(v))) = (&next.kern, next.ins.first()) {
                    let wd = fc.weight.dims();
                    let p = &fc.params;
                    if *v == st.out && uses[st.out] == 1 && !skip[i] && wd.len() == 4 && p.groups == 1 && wd[1] == scale.len()
                        && p.stride[0] == 1 && p.dilation[0] == 1 && p.padding[0] == 0 && matches!(st.ins.first(), Some(Src::Val(_)))
                    {
                        skip[i] = true;
                        pre_in[i + 1] = true;
                        let moved = std::mem::take(&mut free[i]);
                        free[i + 1].extend(moved);
                    }
                }
            }
            prep.push(match &st.kern {
                Kern::Conv { fc, .. } => {
                    let wd = fc.weight.dims();
                    if wd.len() != 4 || fc.params.stride[0] != 1 || fc.params.dilation[0] != 1 || fc.params.padding[0] != 0 {
                        Prep::Cpu
                    } else {
                        let mut acts = Vec::new();
                        // an activation step right after, reading only this conv's output: fused
                        if let Some(next) = self.steps.get(i + 1) {
                            if let (Kern::Unary(un), [Src::Val(v)]) = (&next.kern, next.ins.as_slice()) {
                                if *v == st.out && uses[st.out] == 1 && !skip[i] {
                                    acts.push(act_of_unary(*un));
                                    out_of[i] = i + 1;
                                    skip[i + 1] = true;
                                }
                            }
                        }
                        if fc.params.groups == 1 {
                            // the conv's own activation, then the fused one: both in the epilogue
                            let own = ActCode::of_act(fc.act);
                            let pair = [own, acts.first().copied().unwrap_or(ActCode::NONE)];
                            let mut dense = e(IgemmConv::new(&fc.weight, &fc.bias, &fc.params, pair))?;
                            let wd = fc.weight.dims();
                            let mut wino = if WinoConv::fits(&fc.weight, &fc.params) && wd[0] >= 32 && wd[1] >= 64 {
                                Some(e(WinoConv::new(&fc.weight, &fc.bias, &fc.params, pair))?)
                            } else {
                                None
                            };
                            if pre_in[i] {
                                let Kern::Affine { scale, shift, relu } = &self.steps[i - 1].kern else { unreachable!() };
                                e(dense.set_pre(scale, shift, *relu))?;
                                if let Some(w) = wino.as_mut() {
                                    e(w.set_pre(scale, shift, *relu))?;
                                }
                            }
                            // 3x3 with 4, 8 or 16 outputs: the tiled small-conv kernel (the same sums as the GEMM), needs w, b
                            let small = wd[2] == 3 && wd[3] == 3 && matches!(wd[0], 4 | 8 | 16) && !pre_in[i];
                            let (w, b) = if small {
                                let g = e(Gpu::get())?;
                                (Some(e(g.upload(fc.weight.data()))?), Some(e(g.upload(fc.bias.data()))?))
                            } else {
                                (None, None)
                            };
                            Prep::Conv { dense: Some(dense), wino, w, b, first: ActCode::NONE, acts: vec![], pair }
                        } else {
                            let g = e(Gpu::get())?;
                            let first = ActCode::of_act(fc.act);
                            Prep::Conv { dense: None, wino: None, pair: [ActCode::NONE; 2], w: Some(e(g.upload(fc.weight.data()))?), b: Some(e(g.upload(fc.bias.data()))?), first, acts }
                        }
                    }
                }
                Kern::Affine { scale, shift, relu } => {
                    let g = e(Gpu::get())?;
                    let _ = relu;
                    Prep::Affine { scale: e(g.upload(scale))?, shift: e(g.upload(shift))? }
                }
                Kern::Linear { w, b, act, .. } if w.ndim() == 2 => {
                    let (o, k) = (w.dim(0), w.dim(1));
                    let w4 = Tensor::from_vec(w.data().to_vec(), [o, k, 1, 1]);
                    let bias = b.clone().unwrap_or_else(|| Tensor::zeros([o]));
                    let p = ConvParams::uniform(2, 1, 0, 1, 1);
                    Prep::Linear { conv: e(IgemmConv::new(&w4, &bias, &p, [ActCode::of_act(*act), ActCode::NONE]))? }
                }
                Kern::Gemm { .. } => Prep::Cpu,
                _ => Prep::Plain,
            });
        }
        Ok(GpuModel { m: self, prep, consts, out_of, skip, pre_in, free })
    }
}

impl GpuModel<'_> {
    /// Steps that run on the CPU (none, for the models the GPU fully supports).
    pub fn cpu_steps(&self) -> Vec<&str> {
        self.m.steps.iter().zip(&self.prep).filter(|(_, p)| matches!(p, Prep::Cpu)).map(|(s, _)| s.name.as_str()).collect()
    }

    pub fn run1(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.run(std::slice::from_ref(x))?.remove(0))
    }

    /// Run with the inputs in graph order; returns the outputs in graph order.
    pub fn run(&self, xs: &[Tensor]) -> Result<Vec<Tensor>> {
        let ins = self.upload_inputs(xs)?;
        let outs = self.run_device(&ins)?;
        outs.into_iter()
            .map(|o| match o {
                Ok(g) => Ok(Tensor::from_vec(e(g.buf.to_vec())?[..g.numel()].to_vec(), g.dims.clone())),
                Err(t) => Ok(t),
            })
            .collect()
    }

    /// Median GPU time of one run in ms, the input already on the GPU and the outputs left there (as the other engines
    /// are timed), over at least `min_runs` runs and `seconds`.
    pub fn bench(&self, xs: &[Tensor], seconds: f64, min_runs: usize) -> Result<(f64, f64)> {
        let ins = self.upload_inputs(xs)?;
        let gpu = e(Gpu::get())?;
        for _ in 0..3 {
            self.run_device(&ins)?;
        }
        e(gpu.synchronize())?;
        let (mut ts, end) = (Vec::new(), std::time::Instant::now() + std::time::Duration::from_secs_f64(seconds));
        while std::time::Instant::now() < end || ts.len() < min_runs {
            let t0 = std::time::Instant::now();
            self.run_device(&ins)?;
            e(gpu.synchronize())?;
            ts.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        Ok((ts[ts.len() / 2], ts[0]))
    }

    /// GPU time of every step in ms (each synchronised, so the sum exceeds a normal run), averaged over `reps` runs:
    /// (name, what it is, output shape, ms).
    pub fn profile(&self, xs: &[Tensor], reps: usize) -> Result<Vec<(String, String, Vec<usize>, f64)>> {
        let ins = self.upload_inputs(xs)?;
        let gpu = e(Gpu::get())?;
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
                    e(gpu.synchronize())?;
                    let t0 = std::time::Instant::now();
                    let y = self.step(i, &vals).map_err(|err| format!("{}: {err}", st.name))?;
                    e(gpu.synchronize())?;
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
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

    /// The steps, on inputs already on the GPU; outputs stay there (a constant output comes back as itself).
    fn run_device(&self, ins: &[GVal]) -> Result<Vec<std::result::Result<GVal, Tensor>>> {
        let m = self.m;
        let mut vals: Vec<Option<GVal>> = vec![None; m.n_slots];
        for ((_, _, s), x) in m.inputs.iter().zip(ins) {
            vals[*s] = Some(x.clone());
        }
        for (i, st) in m.steps.iter().enumerate() {
            if !self.skip[i] {
                let y = self.step(i, &vals).map_err(|err| format!("{}: {err}", st.name))?;
                vals[m.steps[self.out_of[i]].out] = Some(y);
            }
            for v in &self.free[i] {
                vals[*v] = None;
            }
        }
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

    /// Unsupported here: inputs to the host, the CPU step, the result back.
    fn on_cpu(&self, i: usize, vals: &[Option<GVal>]) -> Result<GVal> {
        let st = &self.m.steps[i];
        let mut host: Vec<Option<Feat>> = vec![None; self.m.n_slots];
        for s in &st.ins {
            if let Src::Val(v) = s {
                let g = vals[*v].as_ref().ok_or("value used after it was freed")?;
                host[*v] = Some(Feat::Plain(Tensor::from_vec(e(g.buf.to_vec())?[..g.numel()].to_vec(), g.dims.clone())));
            }
        }
        let y = exec(st, &mut host)?.into_plain();
        upload(&y)
    }

    fn apply_acts(&self, y: &GVal, acts: &[ActCode]) -> Result<()> {
        let o = e(ops())?;
        for a in acts.iter().filter(|a| a.code != 0) {
            e(launch_n(&o.unary, y.numel(), &[Arg::Ptr(y.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), Arg::U32(a.code as u32), Arg::F32(a.a), Arg::F32(a.b)]))?;
        }
        Ok(())
    }

    fn step(&self, i: usize, vals: &[Option<GVal>]) -> Result<GVal> {
        let st = &self.m.steps[i];
        let o = e(ops())?;
        if matches!(self.prep[i], Prep::Cpu) {
            return self.on_cpu(i, vals);
        }
        Ok(match (&st.kern, &self.prep[i]) {
            (Kern::Conv { fc, pad, residual }, Prep::Conv { dense, wino, w, b, first, acts, pair }) => {
                // with a fused batch norm, the conv reads that step's input (and must run here, on the dense path)
                let x0 = if self.pre_in[i] { self.input(i - 1, 0, vals)? } else { self.input(i, 0, vals)? };
                if x0.dims.len() != 4 {
                    if self.pre_in[i] {
                        return Err(format!("conv with a fused batch norm got {:?}", x0.dims));
                    }
                    return self.on_cpu(i, vals);
                }
                let x = match pad {
                    Some((bg, en)) => {
                        let d = &x0.dims;
                        let (oh, ow) = (d[2] + bg[0] + en[0], d[3] + bg[1] + en[1]);
                        let y = alloc(vec![d[0], d[1], oh, ow])?;
                        e(launch_n(&o.pad, y.numel(), &[Arg::Ptr(x0.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), u(d[2]), u(d[3]), u(oh), u(ow), u(bg[0]), u(bg[1]), Arg::F32(0.0)]))?;
                        y
                    }
                    None => x0.clone(),
                };
                let res = if *residual { Some(self.input(i, 1, vals)?.ptr()) } else { None };
                let [n, c, h, wd] = [x.dims[0], x.dims[1], x.dims[2], x.dims[3]];
                let p = &fc.params;
                let wdims = fc.weight.dims();
                let (cout, kh, kw) = (wdims[0], wdims[2], wdims[3]);
                let oh = (h + 2 * p.padding[1] - p.dilation[1] * (kh - 1) - 1) / p.stride[1] + 1;
                let ow = (wd + 2 * p.padding[2] - p.dilation[2] * (kw - 1) - 1) / p.stride[2] + 1;
                if c != wdims[1] * p.groups {
                    return Err(format!("conv expects {} channels, got {c}", wdims[1] * p.groups));
                }
                let y = alloc(vec![n, cout, oh, ow])?;
                match dense {
                    // Winograd (chosen from the shape only: >= 64 channels in, >= 32 out, >= 64 tiles) or direct
                    Some(_) if w.is_some() && gconv_t_bytes(p, kh, kw, c, cout) <= 46 * 1024 => {
                        // few outputs: tiled, every output of a pixel in one thread; the GEMM's sums (one group)
                        let (w, b) = (w.as_ref().unwrap(), b.as_ref().unwrap());
                        let (tx, ty) = (ow.div_ceil(16), oh.div_ceil(16));
                        let kern = &o.gconv3[match cout { 4 => 0, 8 => 1, _ => 2 }];
                        let [p1, p2] = *pair;
                        e(kern.launch(
                            [(tx * ty) as u32, 1, n as u32],
                            [256, 1, 1],
                            gconv_t_bytes(p, kh, kw, c, cout) as u32,
                            &[Arg::Ptr(x.ptr()), Arg::Ptr(w.ptr), Arg::Ptr(b.ptr), Arg::Ptr(res.unwrap_or(0)), Arg::Ptr(y.ptr()), u(c), u(h), u(wd), u(cout), u(oh), u(ow), u(c), u(p.stride[1]), u(p.stride[2]), u(p.padding[1]), u(p.padding[2]), u(p.dilation[1]), u(p.dilation[2]), u(tx), Arg::U32(p1.code as u32), Arg::F32(p1.a), Arg::F32(p1.b), Arg::U32(p2.code as u32), Arg::F32(p2.a), Arg::F32(p2.b)],
                        ))?
                    }
                    Some(_) if wino.is_some() && n * oh.div_ceil(2) * ow.div_ceil(2) >= 64 => e(wino.as_ref().unwrap().run_into(x.ptr(), [n, c, h, wd], res, y.ptr()))?,
                    Some(g) => e(g.run_into(x.ptr(), [n, c, h, wd], res, y.ptr()))?,
                    None if p.groups == c && cout == c && wdims[1] == 1 && dw_tile_bytes(p, kh, kw) <= 40 * 1024 && dw_tile_w(p, kw) <= 96 => {
                        // depthwise: tiles staged in shared memory; both activations in the kernel
                        let (w, b) = (w.as_ref().unwrap(), b.as_ref().unwrap());
                        let second = acts.first().copied().unwrap_or(ActCode::NONE);
                        let (tx, ty) = (ow.div_ceil(32), oh.div_ceil(32));
                        let (sy, sx) = (p.stride[1], p.stride[2]);
                        let kern = match (kh, kw, sy, sx) {
                            (3, 3, s, t) if s == t && (s == 1 || s == 2) => &o.dwconv_k[0][s - 1],
                            (5, 5, s, t) if s == t && (s == 1 || s == 2) => &o.dwconv_k[1][s - 1],
                            _ => &o.dwconv,
                        };
                        e(kern.launch(
                            [(tx * ty) as u32, c as u32, n as u32],
                            [256, 1, 1],
                            dw_tile_bytes(p, kh, kw) as u32,
                            &[Arg::Ptr(x.ptr()), Arg::Ptr(w.ptr), Arg::Ptr(b.ptr), Arg::Ptr(res.unwrap_or(0)), Arg::Ptr(y.ptr()), u(c), u(h), u(wd), u(oh), u(ow), u(kh), u(kw), u(p.stride[1]), u(p.stride[2]), u(p.padding[1]), u(p.padding[2]), u(p.dilation[1]), u(p.dilation[2]), u(tx), Arg::U32(first.code as u32), Arg::F32(first.a), Arg::F32(first.b), Arg::U32(second.code as u32), Arg::F32(second.a), Arg::F32(second.b)],
                        ))?;
                        self.apply_acts(&y, &acts[acts.len().min(1)..])?;
                        return Ok(y);
                    }
                    None if kh == 3 && kw == 3 && matches!(cout / p.groups, 4 | 8 | 16) && gconv_t_bytes(p, kh, kw, c / p.groups, cout / p.groups) <= 46 * 1024 => {
                        // few channels per group: tiled, both activations in the kernel
                        let (w, b) = (w.as_ref().unwrap(), b.as_ref().unwrap());
                        let second = acts.first().copied().unwrap_or(ActCode::NONE);
                        let (tx, ty) = (ow.div_ceil(16), oh.div_ceil(16));
                        let kern = &o.gconv3[match cout / p.groups { 4 => 0, 8 => 1, _ => 2 }];
                        e(kern.launch(
                            [(tx * ty) as u32, p.groups as u32, n as u32],
                            [256, 1, 1],
                            gconv_t_bytes(p, kh, kw, c / p.groups, cout / p.groups) as u32,
                            &[Arg::Ptr(x.ptr()), Arg::Ptr(w.ptr), Arg::Ptr(b.ptr), Arg::Ptr(res.unwrap_or(0)), Arg::Ptr(y.ptr()), u(c), u(h), u(wd), u(cout), u(oh), u(ow), u(c / p.groups), u(p.stride[1]), u(p.stride[2]), u(p.padding[1]), u(p.padding[2]), u(p.dilation[1]), u(p.dilation[2]), u(tx), Arg::U32(first.code as u32), Arg::F32(first.a), Arg::F32(first.b), Arg::U32(second.code as u32), Arg::F32(second.a), Arg::F32(second.b)],
                        ))?;
                        self.apply_acts(&y, &acts[acts.len().min(1)..])?;
                        return Ok(y);
                    }
                    None => {
                        let (w, b) = (w.as_ref().unwrap(), b.as_ref().unwrap());
                        e(launch_n(
                            &o.gconv,
                            y.numel(),
                            &[Arg::Ptr(x.ptr()), Arg::Ptr(w.ptr), Arg::Ptr(b.ptr), Arg::Ptr(res.unwrap_or(0)), Arg::Ptr(y.ptr()), u(y.numel()), u(c), u(h), u(wd), u(cout), u(oh), u(ow), u(kh), u(kw), u(p.stride[1]), u(p.stride[2]), u(p.padding[1]), u(p.padding[2]), u(p.dilation[1]), u(p.dilation[2]), u(p.groups), Arg::U32(first.code as u32), Arg::F32(first.a), Arg::F32(first.b)],
                        ))?
                    }
                }
                self.apply_acts(&y, acts)?;
                y
            }
            (Kern::Affine { relu, .. }, Prep::Affine { scale, shift }) => {
                let x = self.input(i, 0, vals)?;
                if x.dims.len() < 2 || x.dims[1] != scale.len {
                    return Err(format!("batch norm over {} channels got {:?}", scale.len, x.dims));
                }
                let y = alloc(x.dims.clone())?;
                let hw = x.numel() / (x.dims[0] * x.dims[1]).max(1);
                e(launch_n(&o.affine, x.numel(), &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), Arg::Ptr(scale.ptr), Arg::Ptr(shift.ptr), u(x.numel()), u(x.dims[1]), u(hw), Arg::U32(*relu as u32)]))?;
                y
            }
            (Kern::Unary(un), _) => {
                let x = self.input(i, 0, vals)?;
                let y = alloc(x.dims.clone())?;
                let a = act_of_unary(*un);
                e(launch_n(&o.unary, x.numel(), &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(x.numel()), Arg::U32(a.code as u32), Arg::F32(a.a), Arg::F32(a.b)]))?;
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
                    return self.on_cpu(i, vals);
                }
                let x = match &pad {
                    Some((bg, en)) => {
                        let d = &x0.dims;
                        let (oh, ow) = (d[2] + bg[0] + en[0], d[3] + bg[1] + en[1]);
                        let y = alloc(vec![d[0], d[1], oh, ow])?;
                        e(launch_n(&o.pad, y.numel(), &[Arg::Ptr(x0.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), u(d[2]), u(d[3]), u(oh), u(ow), u(bg[0]), u(bg[1]), Arg::F32(f32::NEG_INFINITY)]))?;
                        y
                    }
                    None => x0.clone(),
                };
                let (h, w) = (x.dims[2], x.dims[3]);
                if p.padding[1] * 2 > p.kernel[1] || p.padding[2] * 2 > p.kernel[2] || h + 2 * p.padding[1] < p.kernel[1] || w + 2 * p.padding[2] < p.kernel[2] {
                    return self.on_cpu(i, vals);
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
                let mut args = vec![Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), u(h), u(w), u(oh), u(ow), u(p.kernel[1]), u(p.kernel[2]), u(p.stride[1]), u(p.stride[2]), u(p.padding[1]), u(p.padding[2])];
                if is_max {
                    e(launch_n(&o.maxpool, y.numel(), &args))?;
                } else {
                    args.push(u(p.count_include_pad as usize));
                    e(launch_n(&o.avgpool, y.numel(), &args))?;
                }
                y
            }
            (Kern::GlobalAvgPool, _) => {
                let x = self.input(i, 0, vals)?;
                if x.dims.len() < 3 {
                    return self.on_cpu(i, vals);
                }
                let planes = x.dims[0] * x.dims[1];
                let y = alloc(vec![x.dims[0], x.dims[1], 1, 1])?;
                e(launch_warps(&o.plane_mean, planes, &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(planes), u(x.numel() / planes.max(1))]))?;
                y
            }
            (Kern::ReduceMean(axes, keep), _) => {
                let x = self.input(i, 0, vals)?;
                let r = x.dims.len();
                let mut ax: Vec<usize> = axes.iter().map(|&a| if a < 0 { (a + r as i64) as usize } else { a as usize }).collect();
                ax.sort_unstable();
                ax.dedup();
                if r < 3 || ax != (2..r).collect::<Vec<_>>() {
                    return self.on_cpu(i, vals);
                }
                let planes = x.dims[0] * x.dims[1];
                let dims = if *keep { [vec![x.dims[0], x.dims[1]], vec![1; r - 2]].concat() } else { vec![x.dims[0], x.dims[1]] };
                let y = alloc(dims)?;
                e(launch_warps(&o.plane_mean, planes, &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(planes), u(x.numel() / planes.max(1))]))?;
                y
            }
            (Kern::Binary(op), _) => {
                let (a, b) = (self.input(i, 0, vals)?, self.input(i, 1, vals)?);
                let Some((od, sa, sb)) = broadcast4(&a.dims, &b.dims) else { return self.on_cpu(i, vals) };
                let r = a.dims.len().max(b.dims.len());
                let at = |d: &[usize], k: usize| if k + d.len() >= r { d[k + d.len() - r] } else { 1 };
                let y = alloc((0..r).map(|k| at(&a.dims, k).max(at(&b.dims, k))).collect())?;
                let code = match op {
                    BinOp::Add => 0,
                    BinOp::Sub => 1,
                    BinOp::Mul => 2,
                    BinOp::Div => 3,
                };
                if a.dims == b.dims && a.numel() % 4 == 0 {
                    e(launch_n(&o.binary_same4, a.numel() / 4, &[Arg::Ptr(a.ptr()), Arg::Ptr(b.ptr()), Arg::Ptr(y.ptr()), Arg::U32(code), u(a.numel() / 4)]))?;
                    return Ok(y);
                }
                e(launch_n(
                    &o.binary4,
                    y.numel(),
                    &[Arg::Ptr(a.ptr()), Arg::Ptr(b.ptr()), Arg::Ptr(y.ptr()), Arg::U32(code), u(y.numel()), u(od[1]), u(od[2]), u(od[3]), u(sa[0]), u(sa[1]), u(sa[2]), u(sa[3]), u(sb[0]), u(sb[1]), u(sb[2]), u(sb[3])],
                ))?;
                y
            }
            (Kern::Concat(axis), _) => {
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
                let vec4 = inner_y % 4 == 0 && xs.iter().all(|x| x.dims[a..].iter().product::<usize>() % 4 == 0);
                for x in xs {
                    let inner_x: usize = x.dims[a..].iter().product();
                    if vec4 {
                        e(launch_n(&o.concat_part4, x.numel() / 4, &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(x.numel() / 4), u(inner_x / 4), u(inner_y / 4), u(off / 4)]))?;
                        off += inner_x;
                        continue;
                    }
                    e(launch_n(&o.concat_part, x.numel(), &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(x.numel()), u(inner_x), u(inner_y), u(off)]))?;
                    off += inner_x;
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
                    return self.on_cpu(i, vals);
                }
                let y = alloc(vec![x.dims[0], *c, h * fh, w * fw])?;
                if (w * fw) % 4 == 0 {
                    e(launch_n(&o.upsample4, y.numel() / 4, &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel() / 4), u(*h), u(*w), u(*fh), u(*fw)]))?;
                    return Ok(y);
                }
                e(launch_n(&o.upsample, y.numel(), &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), u(*h), u(*w), u(*fh), u(*fw)]))?;
                y
            }
            (Kern::Slice { axis, start, end }, _) => {
                let x = self.input(i, 0, vals)?;
                let (a, s, e2) = crate::graph::exec::slice_range(&x.dims, *axis, *start, *end)?;
                let inner: usize = x.dims[a + 1..].iter().product();
                let mut od = x.dims.clone();
                od[a] = e2 - s;
                let y = alloc(od)?;
                if inner % 4 == 0 {
                    e(launch_n(&o.slice4, y.numel() / 4, &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel() / 4), u(x.dims[a] * inner / 4), u((e2 - s) * inner / 4), u(s * inner / 4)]))?;
                    return Ok(y);
                }
                e(launch_n(&o.slice, y.numel(), &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), u(x.dims[a] * inner), u((e2 - s) * inner), u(s * inner)]))?;
                y
            }
            (Kern::Transpose(perm), _) => {
                let x = self.input(i, 0, vals)?;
                let nd = x.dims.len();
                if perm.len() != nd || nd > 6 {
                    return self.on_cpu(i, vals);
                }
                let mut st = vec![1usize; nd];
                for k in (0..nd.saturating_sub(1)).rev() {
                    st[k] = st[k + 1] * x.dims[k + 1];
                }
                let od: Vec<usize> = perm.iter().map(|&p| x.dims[p]).collect();
                let y = alloc(od.clone())?;
                permute(&x, &y, &od, &perm.iter().map(|&p| st[p]).collect::<Vec<_>>())?;
                y
            }
            (Kern::Resize { fh, fw }, _) => {
                let x = self.input(i, 0, vals)?;
                let nd = x.dims.len();
                if nd < 2 {
                    return self.on_cpu(i, vals);
                }
                let (h, w) = (x.dims[nd - 2], x.dims[nd - 1]);
                let mut od = x.dims.clone();
                od[nd - 2] *= fh;
                od[nd - 1] *= fw;
                let y = alloc(od)?;
                e(launch_n(&o.upsample, y.numel(), &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel()), u(h), u(w), u(*fh), u(*fw)]))?;
                y
            }
            (Kern::MatMul, _) => {
                // same-shaped batches only ([.., M, K] . [.., K, N]); anything else on the CPU
                let (a, b) = (self.input(i, 0, vals)?, self.input(i, 1, vals)?);
                let (na, nb) = (a.dims.len(), b.dims.len());
                if na < 2 || na != nb || a.dims[..na - 2] != b.dims[..nb - 2] || a.dims[na - 1] != b.dims[nb - 2] {
                    return self.on_cpu(i, vals);
                }
                let (m, k, n) = (a.dims[na - 2], a.dims[na - 1], b.dims[nb - 1]);
                let batch: usize = a.dims[..na - 2].iter().product();
                // a^T per batch: [batch, K, M]
                let at = alloc(vec![batch, k, m])?;
                permute(a, &at, &[1, 1, 1, batch, k, m], &[0, 0, 0, m * k, 1, k])?;
                let mut od = a.dims.clone();
                od[na - 1] = n;
                let y = alloc(od)?;
                e(crate::kernels::cuda::batched_matmul(at.ptr(), b.ptr(), y.ptr(), batch, m, n, k))?;
                y
            }
            (Kern::Softmax(axis), _) => {
                let x = self.input(i, 0, vals)?;
                let a = axis_of(*axis, x.dims.len())?;
                if a + 1 != x.dims.len() {
                    return self.on_cpu(i, vals);
                }
                let cols = x.dims[a];
                let rows = x.numel() / cols.max(1);
                let y = alloc(x.dims.clone())?;
                e(launch_warps(&o.softmax, rows, &[Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(rows), u(cols)]))?;
                y
            }
            (Kern::Linear { w: wt, .. }, Prep::Linear { conv }) => {
                // as a 1x1 convolution: x [rows, in] is [rows, in, 1, 1]; y [rows, out] is [rows, out, 1, 1]
                let x = self.input(i, 0, vals)?;
                let (out_f, in_f) = (wt.dim(0), wt.dim(1));
                if x.dims.last() != Some(&in_f) {
                    return Err(format!("linear: input {:?} vs weight {:?}", x.dims, wt.dims()));
                }
                let rows = x.numel() / in_f;
                let mut od = x.dims.clone();
                *od.last_mut().unwrap() = out_f;
                let y = alloc(od)?;
                e(conv.run_into(x.ptr(), [rows, in_f, 1, 1], None, y.ptr()))?;
                y
            }
            _ => return self.on_cpu(i, vals),
        })
    }
}

/// `y` (dims `od`, up to 6) from `x` read with element strides `st` per output dim.
fn permute(x: &GVal, y: &GVal, od: &[usize], st: &[usize]) -> Result<()> {
    let o = e(ops())?;
    let pad = 6 - od.len();
    let d: Vec<usize> = std::iter::repeat(1).take(pad).chain(od.iter().copied()).collect();
    let s: Vec<usize> = std::iter::repeat(0).take(pad).chain(st.iter().copied()).collect();
    let mut args = vec![Arg::Ptr(x.ptr()), Arg::Ptr(y.ptr()), u(y.numel())];
    args.extend(d[1..].iter().map(|&v| u(v)));
    args.extend(s.iter().map(|&v| u(v)));
    e(launch_n(&o.permute, y.numel(), &args))
}

/// Shared memory of vk_gconv3_*: the group's input tile for 16x16 outputs, and its weights.
fn gconv_t_bytes(p: &ConvParams, kh: usize, kw: usize, cig: usize, cog: usize) -> usize {
    let th = 15 * p.stride[1] + (kh - 1) * p.dilation[1] + 1;
    let tw = 15 * p.stride[2] + (kw - 1) * p.dilation[2] + 1;
    (cig * th * tw + cog * cig * kh * kw) * 4
}

fn dw_tile_w(p: &ConvParams, kw: usize) -> usize {
    31 * p.stride[2] + (kw - 1) * p.dilation[2] + 1
}

/// Shared memory for one 32x32 output tile of the depthwise kernel (the input tile with its halo).
fn dw_tile_bytes(p: &ConvParams, kh: usize, kw: usize) -> usize {
    let th = 31 * p.stride[1] + (kh - 1) * p.dilation[1] + 1;
    let tw = 31 * p.stride[2] + (kw - 1) * p.dilation[2] + 1;
    th * tw * 4
}

/// `od` (4 dims), and element strides of `a` and `b` in it (0 where broadcast), after merging dims; `None` if more than 4
/// dims remain.
pub(super) fn broadcast4(a: &[usize], b: &[usize]) -> Option<([usize; 4], [usize; 4], [usize; 4])> {
    let r = a.len().max(b.len());
    let pad = |d: &[usize]| [vec![1; r - d.len()], d.to_vec()].concat();
    let (a, b) = (pad(a), pad(b));
    let mut dims: Vec<(usize, bool, bool)> = Vec::new(); // (size, a has it, b has it)
    for k in 0..r {
        let o = a[k].max(b[k]);
        if (a[k] != o && a[k] != 1) || (b[k] != o && b[k] != 1) {
            return None;
        }
        if o == 1 {
            continue;
        }
        let (ha, hb) = (a[k] == o, b[k] == o);
        match dims.last_mut() {
            Some(l) if l.1 == ha && l.2 == hb => l.0 *= o,
            _ => dims.push((o, ha, hb)),
        }
    }
    if dims.len() > 4 {
        return None;
    }
    while dims.len() < 4 {
        dims.insert(0, (1, false, false)); // size 1: stride 0
    }
    let od = [dims[0].0, dims[1].0, dims[2].0, dims[3].0];
    let strides = |own: &dyn Fn(&(usize, bool, bool)) -> bool| {
        let mut s = [0usize; 4];
        let mut acc = 1;
        for k in (0..4).rev() {
            if own(&dims[k]) {
                s[k] = acc;
                acc *= dims[k].0;
            }
        }
        s
    };
    Some((od, strides(&|d| d.1), strides(&|d| d.2)))
}

/// ONNX Reshape on dims (`0` copies a dim, `-1` is inferred).
pub(super) fn reshape_dims(dims: &[usize], shape: &[i64]) -> Result<Vec<usize>> {
    let numel: usize = dims.iter().product();
    let mut d = Vec::with_capacity(shape.len());
    let mut infer = None;
    for (i, &s) in shape.iter().enumerate() {
        d.push(match s {
            0 => *dims.get(i).ok_or("reshape: 0 copies a missing dim")?,
            -1 => {
                infer = Some(i);
                1
            }
            s if s > 0 => s as usize,
            _ => return Err(format!("reshape: bad dim {s}")),
        });
    }
    let known: usize = d.iter().product();
    match infer {
        Some(k) if known > 0 && numel % known == 0 => d[k] = numel / known,
        None if known == numel => {}
        _ => return Err(format!("cannot reshape {dims:?} to {shape:?}")),
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{vn, Act, Graph, Node, Op};
    use crate::tensor::rng::Rng;

    fn nd(name: &str, op: Op, ins: &[&str], out: &str) -> Node {
        Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] }
    }

    /// GPU against the CPU plan on `x`, through the .vn format; relative to the output's largest value (or, with
    /// `scale_of`, to the largest value of that output: for a squashing activation, the conv before it).
    fn check(g: &Graph, xs: &[Tensor], tol: f32, what: &str) {
        check_scaled(g, xs, tol, what, None)
    }

    fn check_scaled(g: &Graph, xs: &[Tensor], tol: f32, what: &str, scale_of: Option<usize>) {
        let m = Model::new(&vn::from_bytes(&vn::to_bytes(g).unwrap()).unwrap()).unwrap();
        let gm = m.cuda().unwrap();
        let (want, got) = (m.run(xs).unwrap_or_else(|e| panic!("{what}: cpu: {e}")), gm.run(xs).unwrap_or_else(|e| panic!("{what}: gpu: {e}")));
        let big = |t: &Tensor| t.data().iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
        for (w, gv) in want.iter().zip(&got) {
            assert_eq!(w.dims(), gv.dims(), "{what}");
            assert!(gv.data().iter().all(|v| v.is_finite()), "{what}: non-finite output");
            let scale = scale_of.map_or(big(w), |k| big(&want[k]));
            let d = gv.max_abs_diff(w) / scale;
            assert!(d < tol, "{what}: max diff {d:.2e} of {scale}");
        }
    }

    fn pick<T: Copy>(rng: &mut Rng, xs: &[T]) -> T {
        xs[(rng.next_u64() % xs.len() as u64) as usize]
    }

    /// Random convolutions through every GPU path (dense GEMM / 1x1 / Winograd / few outputs / depthwise / grouped /
    /// direct), with or without a batch norm before (fused into the loads), a residual and activations after.
    #[test]
    fn random_convs_match_cpu() {
        if Gpu::get().is_err() {
            return;
        }
        let mut rng = Rng::new(2026);
        let acts = [None, Some(Op::Relu), Some(Op::Silu), Some(Op::Sigmoid), Some(Op::HardSwish), Some(Op::Clip { min: 0.0, max: 6.0 }), Some(Op::LeakyRelu { alpha: 0.1 }), Some(Op::Tanh), Some(Op::Gelu)];
        let mut ran = 0;
        for case in 0..600 {
            let kind = case % 5; // 0 dense, 1 depthwise, 2 grouped, 3 1x1, 4 Winograd-sized dense 3x3
            let (k, groups, cin, cout) = match kind {
                0 => (pick(&mut rng, &[1, 2, 3, 4, 5, 6, 7]), 1, pick(&mut rng, &[1, 3, 8, 16, 24, 40, 64]), pick(&mut rng, &[4, 8, 16, 24, 32, 48, 96])),
                1 => {
                    let c = pick(&mut rng, &[8, 16, 24, 48, 96]);
                    (pick(&mut rng, &[2, 3, 4, 5, 6, 7]), c, c, c)
                }
                2 => {
                    let gs = pick(&mut rng, &[2, 3, 4, 6]);
                    (pick(&mut rng, &[1, 2, 3, 5]), gs, gs * pick(&mut rng, &[2, 4, 8]), gs * pick(&mut rng, &[4, 8, 16, 5]))
                }
                3 => (1, 1, pick(&mut rng, &[8, 32, 64, 100, 256]), pick(&mut rng, &[16, 32, 64, 96, 200])),
                _ => (3, 1, pick(&mut rng, &[64, 96, 128]), pick(&mut rng, &[32, 64, 128])),
            };
            let stride = if kind == 4 { 1 } else { pick(&mut rng, &[1, 1, 2]) };
            let dil = if kind == 0 && k == 3 { pick(&mut rng, &[1, 1, 2]) } else { 1 };
            let pad = pick(&mut rng, &[0, k / 2, k / 2]) * dil;
            let (h, w) = (pick(&mut rng, &[1, 5, 7, 14, 17, 28, 33]), pick(&mut rng, &[1, 6, 7, 14, 19, 28, 31]));
            if h + 2 * pad < dil * (k - 1) + 1 || w + 2 * pad < dil * (k - 1) + 1 {
                continue;
            }
            let n = pick(&mut rng, &[1, 2, 3]);
            let pre = groups == 1 && rng.next_u64() % 3 == 0;
            let act = acts[rng.below(acts.len())].clone();
            let conv = Op::Conv { strides: vec![stride; 2], pads: vec![pad; 4], dilations: vec![dil; 2], groups, act: Act::None };
            let mut nodes = Vec::new();
            let mut weights = vec![
                ("w".to_string(), Tensor::randn([cout, cin / groups, k, k], &mut rng)),
                ("b".to_string(), Tensor::randn([cout], &mut rng)),
            ];
            let mut src = "x";
            if pre {
                weights.push(("s".into(), Tensor::rand_uniform([cin], 0.5, 1.5, &mut rng)));
                weights.push(("t".into(), Tensor::randn([cin], &mut rng)));
                nodes.push(nd("bn", Op::Affine { relu: true }, &["x", "s", "t"], "xa"));
                src = "xa";
            }
            let residual = rng.next_u64() % 3 == 0;
            if residual {
                // a second conv of the same shape gives the residual
                weights.push(("w2".into(), Tensor::randn([cout, cin / groups, k, k], &mut rng)));
                nodes.push(nd("r", conv.clone(), &["x", "w2", ""], "r"));
                nodes.push(nd("c", conv, &[src, "w", "b", "r"], "y0"));
            } else {
                // with or without a bias
                let b = if rng.below(3) == 0 { "" } else { "b" };
                nodes.push(nd("c", conv, &[src, "w", b], "y0"));
            }
            let act_name = format!("{act:?}");
            let squash = act.is_some();
            let out = match act {
                Some(a) => {
                    nodes.push(nd("act", a, &["y0"], "y"));
                    "y"
                }
                None => "y0",
            };
            // the conv's own output too: an activation's error is measured against the conv's scale (|act'| <= ~1.1)
            let outputs = if squash { vec![out.to_string(), "y0".to_string()] } else { vec![out.to_string()] };
            let g = Graph { inputs: vec![("x".into(), vec![-1, cin as i64, h as i64, w as i64])], outputs, nodes, weights, meta: vec![], quant: vec![] };
            let x = Tensor::randn([n, cin, h, w], &mut rng);
            let what = format!("case {case}: n{n} {cin}->{cout} k{k} s{stride} p{pad} d{dil} g{groups} {h}x{w} pre={pre} res={residual} act={act_name}");
            check_scaled(&g, &[x], 3e-5, &what, if squash { Some(1) } else { None });
            ran += 1;
        }
        assert!(ran > 400, "only {ran} cases ran");
        eprintln!("random_convs_match_cpu: {ran} cases");
    }

    /// Every weight format (f16, q8, q4, q2, q1): the GPU runs the quantized model's values, as the CPU does.
    #[test]
    fn quantized_models_match_cpu() {
        if Gpu::get().is_err() {
            return;
        }
        let mut rng = Rng::new(9);
        let conv = |s: usize| Op::Conv { strides: vec![s; 2], pads: vec![1; 4], dilations: vec![1; 2], groups: 1, act: Act::Relu };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, 3, 20, 20])],
            outputs: vec!["y".into()],
            nodes: vec![
                nd("c1", conv(2), &["x", "w1", "b1"], "a"),
                nd("c2", conv(1), &["a", "w2", "b2"], "b"),
                nd("c3", conv(1), &["b", "w3", "b3"], "c"),
                nd("gap", Op::GlobalAvgPool, &["c"], "d"),
                nd("fl", Op::Flatten { axis: 1 }, &["d"], "e"),
                nd("fc", Op::Linear { act: Act::None }, &["e", "wf", "bf"], "y"),
            ],
            weights: vec![
                ("w1".into(), Tensor::randn([32, 3, 3, 3], &mut rng)),
                ("b1".into(), Tensor::randn([32], &mut rng)),
                ("w2".into(), Tensor::randn([64, 32, 3, 3], &mut rng)),
                ("b2".into(), Tensor::randn([64], &mut rng)),
                ("w3".into(), Tensor::randn([64, 64, 3, 3], &mut rng)),
                ("b3".into(), Tensor::randn([64], &mut rng)),
                ("wf".into(), Tensor::randn([10, 64], &mut rng)),
                ("bf".into(), Tensor::randn([10], &mut rng)),
            ],
            meta: vec![],
            quant: vec![],
        };
        for qt in crate::kernels::quant::QType::ALL {
            let q = g.quantized(qt).unwrap();
            assert!(!q.quant.is_empty());
            for n in [1, 4] {
                let x = Tensor::randn([n, 3, 20, 20], &mut rng);
                check(&q, &[x], 2e-5, &format!("{} batch {n}", qt.name()));
            }
        }
    }

    /// Random shapes for the data-movement and elementwise ops.
    #[test]
    fn random_data_ops_match_cpu() {
        if Gpu::get().is_err() {
            return;
        }
        let mut rng = Rng::new(77);
        for case in 0..60 {
            let (n, c, h, w) = (pick(&mut rng, &[1, 2, 3]), pick(&mut rng, &[2, 4, 6, 12]), pick(&mut rng, &[1, 3, 8, 10]), pick(&mut rng, &[1, 4, 7, 16]));
            let half = c / 2;
            let (fh, fw) = (pick(&mut rng, &[1, 2, 3]), pick(&mut rng, &[1, 2]));
            let perm = pick(&mut rng, &[[0, 1, 3, 2], [0, 2, 3, 1], [0, 3, 1, 2], [1, 0, 2, 3], [3, 2, 1, 0]]);
            let nodes = vec![
                nd("s1", Op::Slice { axis: 1, start: 0, end: half as i64 }, &["x"], "a"),
                nd("s2", Op::Slice { axis: -3, start: half as i64, end: i64::MAX }, &["x"], "b"),
                nd("mul", Op::Mul, &["a", "b"], "ab"),
                nd("cat", Op::Concat { axis: 1 }, &["ab", "x"], "cat"),
                nd("up", Op::Upsample { scales: vec![fh, fw] }, &["cat"], "up"),
                nd("tr", Op::Transpose { perm: perm.to_vec() }, &["up"], "tr"),
                nd("sm", Op::Softmax { axis: -1 }, &["tr"], "sm"),
                // [n, c, h, w] . [n, c, w, h]: batched matmul with batch n*c
                nd("xt", Op::Transpose { perm: vec![0, 1, 3, 2] }, &["x"], "xt"),
                nd("mm", Op::MatMul, &["x", "xt"], "mm"),
                nd("sub", Op::Sub, &["mm", "bias"], "y2"),
            ];
            let g = Graph {
                inputs: vec![("x".into(), vec![-1, c as i64, h as i64, w as i64])],
                outputs: vec!["sm".into(), "y2".into()],
                nodes,
                weights: vec![("bias".into(), Tensor::randn([1, 1, 1, h], &mut rng))],
                meta: vec![],
                quant: vec![],
            };
            let x = Tensor::randn([n, c, h, w], &mut rng);
            check(&g, &[x], 2e-5, &format!("case {case}: {n}x{c}x{h}x{w} up {fh}x{fw} perm {perm:?}"));
        }
    }

    #[test]
    fn broadcast_shapes_merge() {
        // squeeze-and-excitation: [2,16,7,7] * [2,16,1,1] -> two dims
        let (od, sa, sb) = broadcast4(&[2, 16, 7, 7], &[2, 16, 1, 1]).unwrap();
        assert_eq!(od, [1, 1, 32, 49]);
        assert_eq!((sa, sb), ([0, 0, 49, 1], [0, 0, 1, 0]));
        let (od, sa, sb) = broadcast4(&[3, 4], &[4]).unwrap();
        assert_eq!(od, [1, 1, 3, 4]);
        assert_eq!((sa, sb), ([0, 0, 4, 1], [0, 0, 0, 1]));
        assert!(broadcast4(&[2, 3], &[4]).is_none());
        assert_eq!(reshape_dims(&[2, 3, 4], &[0, -1]).unwrap(), vec![2, 12]);
    }

    /// Every gate-style op on the GPU against the CPU plan. Runs only where a CUDA GPU is present.
    #[test]
    fn gpu_plan_matches_cpu() {
        if Gpu::get().is_err() {
            return;
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/out/gate");
        let mut ran = 0;
        for f in ["every-layer.vn", "pedestrians.vn", "quickstart.vn", "scoop-blocks.vn"] {
            let Ok(m) = Model::load(dir.join(f)) else { continue };
            let gm = m.cuda().unwrap();
            assert!(gm.cpu_steps().is_empty(), "{f}: on the CPU: {:?}", gm.cpu_steps());
            let dims: Vec<usize> = m.inputs[0].1.iter().map(|&d| if d < 0 { 2 } else { d as usize }).collect();
            let x = Tensor::randn(dims, &mut crate::tensor::rng::Rng::new(4));
            let (want, got) = (m.run(std::slice::from_ref(&x)).unwrap(), gm.run(std::slice::from_ref(&x)).unwrap());
            for (w, g) in want.iter().zip(&got) {
                assert_eq!(w.dims(), g.dims(), "{f}");
                let scale = w.data().iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);
                assert!(g.max_abs_diff(w) / scale < 2e-5, "{f}: max diff {} (scale {scale})", g.max_abs_diff(w));
            }
            ran += 1;
        }
        eprintln!("gpu_plan_matches_cpu: {ran} models");
    }
}
