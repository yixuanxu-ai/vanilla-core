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
}

impl Sgd {
    pub fn new(params: Vec<Var>, lr: f32, momentum: f32, weight_decay: f32, nesterov: bool) -> Sgd {
        let n = params.len();
        Sgd { params, lr, momentum, weight_decay, nesterov, bufs: vec![None; n] }
    }
}

impl Optimizer for Sgd {
    fn step(&mut self) {
        for (p, buf) in self.params.iter().zip(self.bufs.iter_mut()) {
            let Some(g) = p.grad() else { continue };
            let first = buf.is_none() && self.momentum != 0.0;
            let on_gpu = p.value().is_cuda();
            if self.momentum != 0.0 && buf.is_none() {
                *buf = Some(if on_gpu { Tensor::empty_cuda(g.shape()) } else { Tensor::empty(g.shape()) });
            }
            let (lr, m, wd, nest) = (self.lr, self.momentum, self.weight_decay, self.nesterov);
            if on_gpu {
                p.update_value(|t| crate::kernels::cuda_train::sgd(t, &g, buf.as_mut(), lr, m, wd, nest, first));
                continue;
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
}

impl Adam {
    pub fn new(params: Vec<Var>, lr: f32) -> Adam {
        let n = params.len();
        Adam { params, lr, betas: (0.9, 0.999), eps: 1e-8, weight_decay: 0.0, decoupled: false, t: 0, state: vec![None; n] }
    }
    pub fn adamw(params: Vec<Var>, lr: f32, weight_decay: f32) -> Adam {
        let mut a = Adam::new(params, lr);
        a.weight_decay = weight_decay;
        a.decoupled = true;
        a
    }
}

impl Optimizer for Adam {
    fn step(&mut self) {
        self.t += 1;
        let (b1, b2) = self.betas;
        let bc1 = 1.0 - (b1 as f64).powi(self.t as i32);
        let bc2 = 1.0 - (b2 as f64).powi(self.t as i32);
        let step_size = (self.lr as f64 / bc1) as f32;
        let bc2_sqrt = bc2.sqrt() as f32;
        let (wd_coupled, decay) = if self.decoupled { (0.0, 1.0 - self.lr * self.weight_decay) } else { (self.weight_decay, 1.0) };
        let eps = self.eps;
        for (p, st) in self.params.iter().zip(self.state.iter_mut()) {
            let Some(g) = p.grad() else { continue };
            let on_gpu = p.value().is_cuda();
            let (m, v) = st.get_or_insert_with(|| if on_gpu { (Tensor::zeros_cuda(g.shape()), Tensor::zeros_cuda(g.shape())) } else { (Tensor::zeros(g.shape()), Tensor::zeros(g.shape())) });
            if on_gpu {
                p.update_value(|t| crate::kernels::cuda_train::adam(t, &g, m, v, b1, b2, step_size, bc2_sqrt, eps, wd_coupled, decay));
                continue;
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
}
