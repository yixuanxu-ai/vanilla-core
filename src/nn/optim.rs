//! Optimisers with PyTorch-identical update rules (so training curves can be compared 1:1).

use crate::autograd::Var;
use crate::runtime::parallel::{parallel_chunks, SyncConstPtr, SyncPtr};
use crate::tensor::Tensor;

pub trait Optimizer {
    /// Apply one update using the current gradients.
    fn step(&mut self);
    /// Clear all gradients.
    fn zero_grad(&self);
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);
    /// Start an update made one parameter at a time ([`backward_and_step`]): advances step counters.
    fn begin_step(&mut self);
    /// Update parameter `p` with gradient `g` (after [`Optimizer::begin_step`]); false if `p` is not one of this
    /// optimizer's parameters.
    fn update_one(&mut self, p: &Var, g: &Tensor) -> bool;
}

/// `loss.backward()` and `opt.step()` in one pass: each parameter is updated the moment its gradient is complete,
/// and the gradient is dropped then, so the gradients of all parameters never exist together (peak memory falls by
/// up to one gradient per parameter). Gives the same parameters as `zero_grad`, `backward`, `step`: every update
/// rule here uses only its own parameter's gradient. Not for rules that need all gradients first (global gradient-norm
/// clipping). Gradients of variables the optimizer does not own are stored as `backward` stores them.
pub fn backward_and_step(loss: &Var, opt: &mut dyn Optimizer) {
    opt.begin_step();
    loss.backward_hooked(&mut |v, g| {
        if !opt.update_one(v, &g) {
            v.set_grad(g);
        }
    });
}

/// Position of each parameter by [`Var::id`].
fn index(params: &[Var]) -> std::collections::HashMap<usize, usize> {
    params.iter().enumerate().map(|(i, p)| (p.id(), i)).collect()
}

const GRAIN: usize = 1 << 14;

crate::multiversion! {
    #[allow(clippy::too_many_arguments)]
    fn sgd_kernel(p: &mut [f32], g: &[f32], buf: Option<&mut [f32]>, lr: f32, momentum: f32, wd: f32, nesterov: bool, first: bool) {
        match buf {
            None => {
                for i in 0..p.len() {
                    let d = g[i] + wd * p[i];
                    p[i] -= lr * d;
                }
            }
            Some(b) => {
                for i in 0..p.len() {
                    let d = g[i] + wd * p[i];
                    let bv = if first { d } else { momentum * b[i] + d };
                    b[i] = bv;
                    let step = if nesterov { d + momentum * bv } else { bv };
                    p[i] -= lr * step;
                }
            }
        }
    }
}

/// SGD with momentum / Nesterov / weight decay (PyTorch semantics, dampening = 0).
pub struct Sgd {
    params: Vec<Var>,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub nesterov: bool,
    bufs: Vec<Option<Tensor>>,
    idx: std::collections::HashMap<usize, usize>,
}

impl Sgd {
    pub fn new(params: Vec<Var>, lr: f32, momentum: f32, weight_decay: f32, nesterov: bool) -> Sgd {
        let n = params.len();
        let idx = index(&params);
        Sgd { params, lr, momentum, weight_decay, nesterov, bufs: vec![None; n], idx }
    }

    fn update(&mut self, i: usize, g: &Tensor) {
        let (p, buf) = (&self.params[i], &mut self.bufs[i]);
        {
            {
            let first = buf.is_none() && self.momentum != 0.0;
            let on_gpu = p.value().is_cuda();
            if self.momentum != 0.0 && buf.is_none() {
                *buf = Some(if on_gpu { Tensor::empty_cuda(g.shape()) } else { Tensor::empty(g.shape()) });
            }
            let (lr, m, wd, nest) = (self.lr, self.momentum, self.weight_decay, self.nesterov);
            if on_gpu {
                p.update_value(|t| crate::kernels::cuda_train::sgd(t, g, buf.as_mut(), lr, m, wd, nest, first));
                return;
            }
            p.update_value(|t| {
                let n = t.numel();
                let pp = SyncPtr(t.data_mut().as_mut_ptr());
                let gp = SyncConstPtr(g.as_ptr());
                let bp = buf.as_mut().map(|b| SyncPtr(b.data_mut().as_mut_ptr()));
                parallel_chunks(n, GRAIN, |r| unsafe {
                    let len = r.len();
                    sgd_kernel(
                        std::slice::from_raw_parts_mut(pp.get().add(r.start), len),
                        std::slice::from_raw_parts(gp.get().add(r.start), len),
                        bp.map(|b| std::slice::from_raw_parts_mut(b.get().add(r.start), len)),
                        lr,
                        m,
                        wd,
                        nest,
                        first,
                    );
                });
            });
            }
        }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        for i in 0..self.params.len() {
            if let Some(g) = self.params[i].grad() {
                self.update(i, &g);
            }
        }
    }
    fn begin_step(&mut self) {}
    fn update_one(&mut self, p: &Var, g: &Tensor) -> bool {
        match self.idx.get(&p.id()) {
            Some(&i) => {
                self.update(i, g);
                true
            }
            None => false,
        }
    }
    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

crate::multiversion! {
    #[allow(clippy::too_many_arguments)]
    fn adam_kernel(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], b1: f32, b2: f32, step_size: f32, bc2_sqrt: f32, eps: f32, wd: f32, decoupled: f32) {
        for i in 0..p.len() {
            p[i] *= decoupled;
            let gi = g[i] + wd * p[i];
            m[i] = b1 * m[i] + (1.0 - b1) * gi;
            v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
            let denom = v[i].sqrt() / bc2_sqrt + eps;
            p[i] -= step_size * m[i] / denom;
        }
    }
}

/// Adam / AdamW (PyTorch semantics; `decoupled = true` gives AdamW).
pub struct Adam {
    params: Vec<Var>,
    pub lr: f32,
    pub betas: (f32, f32),
    pub eps: f32,
    pub weight_decay: f32,
    pub decoupled: bool,
    t: u64,
    state: Vec<Option<(Tensor, Tensor)>>,
    idx: std::collections::HashMap<usize, usize>,
}

impl Adam {
    pub fn new(params: Vec<Var>, lr: f32) -> Adam {
        let n = params.len();
        let idx = index(&params);
        Adam { params, lr, betas: (0.9, 0.999), eps: 1e-8, weight_decay: 0.0, decoupled: false, t: 0, state: vec![None; n], idx }
    }
    pub fn adamw(params: Vec<Var>, lr: f32, weight_decay: f32) -> Adam {
        let mut a = Adam::new(params, lr);
        a.weight_decay = weight_decay;
        a.decoupled = true;
        a
    }
}

impl Adam {
    fn update(&mut self, i: usize, g: &Tensor) {
        let (b1, b2) = self.betas;
        let bc1 = 1.0 - (b1 as f64).powi(self.t as i32);
        let bc2 = 1.0 - (b2 as f64).powi(self.t as i32);
        let step_size = (self.lr as f64 / bc1) as f32;
        let bc2_sqrt = bc2.sqrt() as f32;
        let (wd_coupled, decay) = if self.decoupled { (0.0, 1.0 - self.lr * self.weight_decay) } else { (self.weight_decay, 1.0) };
        let eps = self.eps;
        let (p, st) = (&self.params[i], &mut self.state[i]);
        {
            let on_gpu = p.value().is_cuda();
            let (m, v) = st.get_or_insert_with(|| if on_gpu { (Tensor::zeros_cuda(g.shape()), Tensor::zeros_cuda(g.shape())) } else { (Tensor::zeros(g.shape()), Tensor::zeros(g.shape())) });
            if on_gpu {
                p.update_value(|t| crate::kernels::cuda_train::adam(t, g, m, v, b1, b2, step_size, bc2_sqrt, eps, wd_coupled, decay));
                return;
            }
            let mp = SyncPtr(m.data_mut().as_mut_ptr());
            let vp = SyncPtr(v.data_mut().as_mut_ptr());
            p.update_value(|t| {
                let n = t.numel();
                let pp = SyncPtr(t.data_mut().as_mut_ptr());
                let gp = SyncConstPtr(g.as_ptr());
                parallel_chunks(n, GRAIN, |r| unsafe {
                    let len = r.len();
                    adam_kernel(
                        std::slice::from_raw_parts_mut(pp.get().add(r.start), len),
                        std::slice::from_raw_parts(gp.get().add(r.start), len),
                        std::slice::from_raw_parts_mut(mp.get().add(r.start), len),
                        std::slice::from_raw_parts_mut(vp.get().add(r.start), len),
                        b1,
                        b2,
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_coupled,
                        decay,
                    );
                });
            });
        }
    }
}

impl Optimizer for Adam {
    fn step(&mut self) {
        self.t += 1;
        for i in 0..self.params.len() {
            if let Some(g) = self.params[i].grad() {
                self.update(i, &g);
            }
        }
    }
    fn begin_step(&mut self) {
        self.t += 1;
    }
    fn update_one(&mut self, p: &Var, g: &Tensor) -> bool {
        match self.idx.get(&p.id()) {
            Some(&i) => {
                self.update(i, g);
                true
            }
            None => false,
        }
    }
    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Adafactor (Shazeer & Stern 2018) with PyTorch's `torch.optim.Adafactor` rule (no first moment; relative step
/// `min(lr, 1/sqrt(t))` scaled by the parameter's RMS; update RMS clipped to `d`). For a tensor of two or more
/// dimensions the second moment is factored into row and column means, so its state is `rows + cols` floats per
/// matrix instead of Adam's two floats per parameter.
///
/// [`Adafactor::new`] factors over the last two dimensions as PyTorch does (a `[o, i, 3, 3]` conv weight keeps
/// `o * i * 6` floats); [`Adafactor::flat`] factors every tensor as `[dim 0, the rest]` (`o + i * 9`), the memory-light
/// choice for convolutions. Norms are summed in float64.
pub struct Adafactor {
    params: Vec<Var>,
    pub lr: f32,
    pub beta2_decay: f32,
    /// eps1 (None: float32 epsilon), eps2
    pub eps: (Option<f32>, f32),
    pub d: f32,
    pub weight_decay: f32,
    flat: bool,
    t: u64,
    /// per parameter: (row means, column means) for factored tensors, or the full variance
    state: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    idx: std::collections::HashMap<usize, usize>,
}

impl Adafactor {
    /// PyTorch's defaults: lr 1e-2, beta2_decay -0.8, eps (None, 1e-3), d 1, no weight decay.
    pub fn new(params: Vec<Var>, lr: f32) -> Adafactor {
        let n = params.len();
        let idx = index(&params);
        Adafactor { params, lr, beta2_decay: -0.8, eps: (None, 1e-3), d: 1.0, weight_decay: 0.0, flat: false, t: 0, state: vec![None; n], idx }
    }
    /// Factor every tensor of two or more dimensions as `[dim 0, the rest]`.
    pub fn flat(params: Vec<Var>, lr: f32) -> Adafactor {
        Adafactor { flat: true, ..Adafactor::new(params, lr) }
    }
    /// Floats of optimizer state held now.
    pub fn state_floats(&self) -> usize {
        self.state.iter().flatten().map(|(a, b)| a.len() + b.len()).sum()
    }

    /// (batches, rows, cols) of the factoring, or None for a vector
    fn layout(&self, dims: &[usize]) -> Option<(usize, usize, usize)> {
        if dims.len() < 2 {
            return None;
        }
        if self.flat {
            Some((1, dims[0], dims[1..].iter().product()))
        } else {
            let k = dims.len();
            Some((dims[..k - 2].iter().product(), dims[k - 2], dims[k - 1]))
        }
    }

    fn update(&mut self, i: usize, g: &Tensor) {
        let p = &self.params[i];
        assert!(!p.value().is_cuda(), "Adafactor runs on CPU tensors");
        let t = self.t as f64;
        let beta = t.powf(self.beta2_decay as f64);
        let rho = (self.lr as f64).min(1.0 / t.sqrt());
        let eps1 = self.eps.0.unwrap_or(f32::EPSILON) as f64;
        let (eps2, d, lr, wd) = (self.eps.1 as f64, self.d as f64, self.lr, self.weight_decay);
        let lay = self.layout(g.dims());
        let n = g.numel();
        let st = self.state[i].get_or_insert_with(|| match lay {
            Some((b, r, c)) => (vec![0.0; b * r], vec![0.0; b * c]),
            None => (vec![0.0; n], Vec::new()),
        });
        let gd = g.data();
        let (b, r, c) = lay.unwrap_or((1, 1, n));
        let lerp = |old: f32, new: f64| (old as f64 + beta * (new - old as f64)) as f32;
        // second-moment state, then a per-row factor `rf` and per-column factor `cf` with var = rf[row] * cf[col]
        // (unfactored: each element its own row of one column)
        let (rf, cf): (Vec<f64>, Vec<f64>) = if lay.is_some() {
            let (rv, cv) = (&mut st.0, &mut st.1);
            let rows: Vec<f64> = crate::runtime::parallel::parallel_map(b * r, |i| gd[i * c..(i + 1) * c].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>());
            // column sums by blocks of 256 columns (each task walks every row of its block: contiguous reads)
            const CB: usize = 256;
            let nb = c.div_ceil(CB);
            let blocks: Vec<Vec<f64>> = crate::runtime::parallel::parallel_map(b * nb, |t| {
                let (bi, j0) = (t / nb, (t % nb) * CB);
                let j1 = (j0 + CB).min(c);
                let mut acc = vec![0f64; j1 - j0];
                for ri in 0..r {
                    let row = &gd[(bi * r + ri) * c + j0..(bi * r + ri) * c + j1];
                    for (a, &v) in acc.iter_mut().zip(row) {
                        *a += (v as f64) * (v as f64);
                    }
                }
                acc
            });
            let mut cols = vec![0f64; b * c];
            for (t, blk) in blocks.iter().enumerate() {
                let (bi, j0) = (t / nb, (t % nb) * CB);
                cols[bi * c + j0..bi * c + j0 + blk.len()].copy_from_slice(blk);
            }
            for (v, s) in rv.iter_mut().zip(&rows) {
                *v = lerp(*v, s / c as f64);
            }
            for (v, s) in cv.iter_mut().zip(&cols) {
                *v = lerp(*v, s / r as f64);
            }
            let mut rf = vec![0f64; b * r];
            for bi in 0..b {
                let mean = (rv[bi * r..(bi + 1) * r].iter().map(|&v| v as f64).sum::<f64>() / r as f64).max(eps1);
                for ri in 0..r {
                    rf[bi * r + ri] = rv[bi * r + ri] as f64 / mean;
                }
            }
            (rf, cv.iter().map(|&v| v as f64).collect())
        } else {
            for (v, &x) in st.0.iter_mut().zip(gd) {
                *v = lerp(*v, (x as f64) * (x as f64));
            }
            (st.0.iter().map(|&v| v as f64).collect(), vec![1.0])
        };
        // element e of row i (of length c): g / sqrt(max(rf[i] * cf[col], eps1^2))
        let rows = b * r;
        let cfs = if lay.is_some() { c } else { 1 };
        // 1 / sqrt(rf * cf) = (1 / sqrt(rf)) (1 / sqrt(cf)) where the product is above the clamp eps1^2
        let (irf, icf): (Vec<f64>, Vec<f64>) = (rf.iter().map(|v| 1.0 / v.sqrt()).collect(), cf.iter().map(|v| 1.0 / v.sqrt()).collect());
        let e2 = eps1 * eps1;
        let at = |i: usize, j: usize| -> f64 {
            let col = if lay.is_some() { (i / r) * c + j } else { 0 };
            let e = i * cfs + j;
            let v = rf[i] * cf[col];
            gd[e] as f64 * if v > e2 { irf[i] * icf[col] } else { 1.0 / e2.sqrt() }
        };
        let (lr_rows, lr_cols) = if lay.is_some() { (rows, c) } else { (n, 1) };
        p.update_value(|pt| {
            let pd = pt.data_mut();
            let nch = n.div_ceil(GRAIN);
            let ssp: f64 = crate::runtime::parallel::parallel_map(nch, |k| pd[k * GRAIN..((k + 1) * GRAIN).min(n)].iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()).iter().sum();
            let rms_p = (ssp / n as f64).sqrt();
            let alpha = eps2.max(rms_p) * rho;
            if wd != 0.0 {
                let f = 1.0 - lr * wd;
                let pp = SyncPtr(pd.as_mut_ptr());
                parallel_chunks(n, GRAIN, |rg| unsafe {
                    // SAFETY: disjoint chunks.
                    for e in rg {
                        *pp.get().add(e) *= f;
                    }
                });
            }
            // two passes: the update's RMS first, then the step (no buffer of the update)
            let ss: f64 = crate::runtime::parallel::parallel_map(lr_rows, |i| (0..lr_cols).map(|j| at(i, j).powi(2)).sum::<f64>()).iter().sum();
            let scale = alpha / ((ss / n as f64).sqrt() / d).max(1.0);
            let pp = SyncPtr(pd.as_mut_ptr());
            crate::runtime::parallel::parallel_for(lr_rows, |i| {
                for j in 0..lr_cols {
                    // SAFETY: each row task writes its own elements.
                    unsafe {
                        let q = pp.get().add(i * lr_cols + j);
                        *q = (*q as f64 - scale * at(i, j)) as f32;
                    }
                }
            });
        });
    }
}

impl Optimizer for Adafactor {
    fn step(&mut self) {
        self.t += 1;
        for i in 0..self.params.len() {
            if let Some(g) = self.params[i].grad() {
                self.update(i, &g);
            }
        }
    }
    fn begin_step(&mut self) {
        self.t += 1;
    }
    fn update_one(&mut self, p: &Var, g: &Tensor) -> bool {
        match self.idx.get(&p.id()) {
            Some(&i) => {
                self.update(i, g);
                true
            }
            None => false,
        }
    }
    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Lion (Chen et al. 2023, "Symbolic Discovery of Optimization Algorithms"): the sign of an interpolation of the
/// momentum and the gradient, one state per parameter (Adam keeps two). Decoupled weight decay. The paper's advice:
/// a learning rate 3-10x smaller than AdamW's, weight decay 3-10x larger.
pub struct Lion {
    params: Vec<Var>,
    pub lr: f32,
    pub betas: (f32, f32),
    pub weight_decay: f32,
    state: Vec<Option<Tensor>>,
    idx: std::collections::HashMap<usize, usize>,
}

impl Lion {
    /// betas (0.9, 0.99), no weight decay (the paper's defaults).
    pub fn new(params: Vec<Var>, lr: f32, weight_decay: f32) -> Lion {
        let n = params.len();
        let idx = index(&params);
        Lion { params, lr, betas: (0.9, 0.99), weight_decay, state: vec![None; n], idx }
    }

    fn update(&mut self, i: usize, g: &Tensor) {
        let p = &self.params[i];
        assert!(!p.value().is_cuda(), "Lion runs on CPU tensors");
        let (b1, b2, lr) = (self.betas.0, self.betas.1, self.lr);
        let decay = 1.0 - lr * self.weight_decay;
        let m = self.state[i].get_or_insert_with(|| Tensor::zeros(g.shape()));
        let mp = SyncPtr(m.data_mut().as_mut_ptr());
        let gp = SyncConstPtr(g.as_ptr());
        p.update_value(|t| {
            let pp = SyncPtr(t.data_mut().as_mut_ptr());
            parallel_chunks(t.numel(), GRAIN, |r| unsafe {
                for e in r {
                    let (pv, gv, mv) = (pp.get().add(e), *gp.get().add(e), mp.get().add(e));
                    let c = b1 * *mv + (1.0 - b1) * gv;
                    let s = if c > 0.0 { 1.0 } else if c < 0.0 { -1.0 } else { 0.0 };
                    *pv = *pv * decay - lr * s;
                    *mv = b2 * *mv + (1.0 - b2) * gv;
                }
            });
        });
    }
}

impl Optimizer for Lion {
    fn step(&mut self) {
        for i in 0..self.params.len() {
            if let Some(g) = self.params[i].grad() {
                self.update(i, &g);
            }
        }
    }
    fn begin_step(&mut self) {}
    fn update_one(&mut self, p: &Var, g: &Tensor) -> bool {
        match self.idx.get(&p.id()) {
            Some(&i) => {
                self.update(i, g);
                true
            }
            None => false,
        }
    }
    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::functions as F;

    #[test]
    fn sgd_and_adam_minimise_quadratic() {
        for which in 0..3 {
            let w = Var::param(Tensor::from_vec(vec![3.0, -2.0, 0.5], [3]));
            let target = Var::constant(Tensor::from_vec(vec![1.0, 1.0, 1.0], [3]));
            let mut opt: Box<dyn Optimizer> = match which {
                0 => Box::new(Sgd::new(vec![w.clone()], 0.1, 0.9, 0.0, true)),
                1 => Box::new(Adam::new(vec![w.clone()], 0.1)),
                _ => Box::new(Adam::adamw(vec![w.clone()], 0.1, 1e-4)),
            };
            for _ in 0..300 {
                let d = F::sub(&w, &target);
                let loss = F::mul(&d, &d).sum();
                opt.zero_grad();
                loss.backward();
                opt.step();
            }
            for v in w.value().data() {
                assert!((v - 1.0).abs() < 1e-2, "opt {which}: {v}");
            }
        }
    }

    #[test]
    fn sgd_first_step_matches_pytorch() {
        // torch: p=1, g=0.5, lr=0.1, momentum=0.9, wd=0.01 -> buf = g + wd*p = 0.51; p = 1 - 0.051
        let w = Var::param(Tensor::from_vec(vec![1.0], [1]));
        let loss = F::scale(&w, 0.5).sum();
        loss.backward();
        let mut o = Sgd::new(vec![w.clone()], 0.1, 0.9, 0.01, false);
        o.step();
        assert!((w.value().data()[0] - 0.949).abs() < 1e-7);
    }

    /// Adafactor against torch.optim.Adafactor (lr 0.05, weight decay 0.01, its defaults otherwise): 5 steps on a
    /// matrix, a vector and a 4-d tensor (factored over its last two dims) with formula gradients; values printed by
    /// PyTorch 2.15.
    #[test]
    fn adafactor_matches_pytorch() {
        let want: [&[f32]; 3] = [
            &[3.732388616e-01, 4.640862644e-01, 4.657182992e-01, 3.544645309e-01, 7.056320459e-02, -2.220785767e-01, -5.532374978e-01, -8.659338355e-01, -1.123645663e+00, -1.211183310e+00, -1.117697120e+00, -8.294978738e-01],
            &[2.675065100e-01, 1.355736107e-01, -8.328433335e-02, -3.578624725e-01, -6.463485360e-01],
            &[-3.670994565e-02, -1.714879125e-01, -3.657877743e-01, -5.353722572e-01, -6.708584428e-01, -6.269249916e-01, -4.547946453e-01, -1.574996263e-01, 2.470259964e-01, 6.851283312e-01, 1.076448321e+00, 1.311399221e+00, 1.415701628e+00, 1.253575921e+00, 9.578770995e-01, 4.492175281e-01, -2.208743393e-01, -9.562026858e-01, -1.622056007e+00, -2.102143764e+00, -2.338155031e+00, -2.233381987e+00, -1.805944681e+00, -9.643375278e-01],
        ];
        let shapes: [&[usize]; 3] = [&[3, 4], &[5], &[2, 3, 2, 2]];
        let n = |s: &[usize]| s.iter().product::<usize>();
        let ps: Vec<Var> = shapes.iter().enumerate().map(|(k, s)| Var::param(Tensor::from_vec((0..n(s)).map(|e| ((0.37 * e as f64 + k as f64).cos() * (0.5 + 0.1 * e as f64)) as f32).collect(), s.to_vec()))).collect();
        let mut o = Adafactor::new(ps.clone(), 0.05);
        o.weight_decay = 0.01;
        for t in 1..=5 {
            for (k, (p, s)) in ps.iter().zip(&shapes).enumerate() {
                p.set_grad(Tensor::from_vec((0..n(s)).map(|e| ((0.3 * e as f64 + 0.7 * t as f64 + k as f64).sin() * (1.0 + 0.1 * e as f64)) as f32).collect(), s.to_vec()));
            }
            o.step();
        }
        for (k, (p, w)) in ps.iter().zip(want).enumerate() {
            for (e, (&a, &b)) in p.value().data().iter().zip(w).enumerate() {
                assert!((a - b).abs() <= 2e-6 * b.abs().max(1.0), "tensor {k}[{e}]: {a} vs torch {b}");
            }
        }
        // the memory-light factoring keeps rows + cols per tensor: [2, 3, 2, 2] as 2 x 12
        let q = Var::param(Tensor::zeros([2, 3, 2, 2]));
        let mut f = Adafactor::flat(vec![q.clone()], 0.05);
        q.set_grad(Tensor::ones([2, 3, 2, 2]));
        f.step();
        assert_eq!(f.state_floats(), 2 + 12);
    }

    /// Lion against its definition (float64), several steps with weight decay.
    #[test]
    fn lion_matches_definition() {
        let n = 40;
        let p = Var::param(Tensor::from_vec((0..n).map(|e| (e as f32 * 0.3).sin()).collect(), [n]));
        let mut o = Lion::new(vec![p.clone()], 0.01, 0.1);
        let (mut pw, mut mw) = (p.value().data().iter().map(|&v| v as f64).collect::<Vec<_>>(), vec![0f64; n]);
        for t in 0..6 {
            let g: Vec<f32> = (0..n).map(|e| ((e * 7 + t * 3) as f32 * 0.21).cos() - 0.2).collect();
            p.set_grad(Tensor::from_vec(g.clone(), [n]));
            o.step();
            for e in 0..n {
                let c = 0.9 * mw[e] + 0.1 * g[e] as f64;
                pw[e] = pw[e] * (1.0 - 0.01 * 0.1) - 0.01 * c.signum() * (c != 0.0) as i32 as f64;
                mw[e] = 0.99 * mw[e] + 0.01 * g[e] as f64;
            }
        }
        for (e, (&a, &b)) in p.value().data().iter().zip(&pw).enumerate() {
            assert!((a as f64 - b).abs() < 1e-6, "[{e}] {a} vs {b}");
        }
    }

    /// Updating inside backward gives the parameters of zero_grad + backward + step, for every optimizer, over
    /// several steps of a small conv net (a parameter used twice, one not used at all).
    #[test]
    fn backward_and_step_matches_step() {
        use crate::kernels::conv::ConvParams;
        let mut rng = crate::tensor::rng::Rng::new(5);
        let x = Var::constant(Tensor::randn([2, 3, 6, 6], &mut rng));
        let small = |t: Tensor| Tensor::from_vec(t.data().iter().map(|v| v * 0.2).collect(), t.dims().to_vec());
        let init: Vec<Tensor> = vec![small(Tensor::randn([4, 3, 3, 3], &mut rng)), Tensor::randn([4], &mut rng), small(Tensor::randn([4, 4, 3, 3], &mut rng)), Tensor::randn([7], &mut rng)];
        let loss = |ps: &[Var]| {
            let cp = ConvParams::uniform(2, 1, 1, 1, 1);
            let h = F::relu(&F::conv(&x, &ps[0], Some(&ps[1]), cp));
            let h = F::conv(&h, &ps[2], None, cp);
            let h = F::conv(&F::relu(&h), &ps[2], None, cp); // ps[2] used twice; ps[3] unused
            F::scale(&F::mul(&h, &h).sum(), 1e-2)
        };
        for which in 0..5 {
            let make = |ps: &[Var]| -> Box<dyn Optimizer> {
                match which {
                    0 => Box::new(Sgd::new(ps.to_vec(), 0.01, 0.9, 1e-3, true)),
                    1 => Box::new(Adam::adamw(ps.to_vec(), 0.01, 1e-2)),
                    2 => Box::new(Adafactor::new(ps.to_vec(), 0.01)),
                    3 => Box::new(Adafactor::flat(ps.to_vec(), 0.01)),
                    _ => Box::new(Lion::new(ps.to_vec(), 0.001, 0.1)),
                }
            };
            let a: Vec<Var> = init.iter().map(|t| Var::param(t.clone())).collect();
            let b: Vec<Var> = init.iter().map(|t| Var::param(t.clone())).collect();
            let (mut oa, mut ob) = (make(&a), make(&b));
            for _ in 0..4 {
                oa.zero_grad();
                loss(&a).backward();
                oa.step();
                backward_and_step(&loss(&b), ob.as_mut());
                assert!(b.iter().all(|p| p.grad().is_none()), "opt {which}: gradients kept");
            }
            for (k, (pa, pb)) in a.iter().zip(&b).enumerate() {
                assert!(pa.value().data().iter().all(|v| v.is_finite()), "opt {which} param {k}: not finite");
                assert_eq!(pa.value().data(), pb.value().data(), "opt {which} param {k}");
            }
            assert_ne!(a[0].value().data(), init[0].data(), "opt {which}: no update");
            assert_eq!(b[3].value().data(), init[3].data(), "opt {which}: the unused parameter moved");
        }
    }
}
