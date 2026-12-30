//! Differentiable operations on [`Var`]s.

use super::{FnBackward, Var};
use crate::kernels::gemm::Act;
use crate::kernels::{self, activation::Activation, conv::ConvParams, pool::PoolParams};
use crate::tensor::shape::Shape;
use crate::tensor::Tensor;

fn reduce_to(g: &Tensor, s: &Shape) -> Tensor {
    if g.dims() == s.dims() {
        g.clone()
    } else {
        kernels::reduce::sum_to_shape(g, s)
    }
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

pub fn add(a: &Var, b: &Var) -> Var {
    let (av, bv) = (a.value(), b.value());
    let (sa, sb) = (av.shape(), bv.shape());
    let out = kernels::add(&av, &bv);
    Var::from_op(out, vec![a.clone(), b.clone()], FnBackward("add", move |g: &Tensor, n: &[bool]| vec![n[0].then(|| reduce_to(g, &sa)), n[1].then(|| reduce_to(g, &sb))]))
}

pub fn sub(a: &Var, b: &Var) -> Var {
    let (av, bv) = (a.value(), b.value());
    let (sa, sb) = (av.shape(), bv.shape());
    let out = kernels::sub(&av, &bv);
    Var::from_op(out, vec![a.clone(), b.clone()], FnBackward("sub", move |g: &Tensor, n: &[bool]| {
        vec![n[0].then(|| reduce_to(g, &sa)), n[1].then(|| kernels::elementwise::scale(&reduce_to(g, &sb), -1.0))]
    }))
}

pub fn mul(a: &Var, b: &Var) -> Var {
    let (av, bv) = (a.value(), b.value());
    let out = kernels::mul(&av, &bv);
    let rg = Var::any_requires_grad(&[a, b]);
    let saved = rg.then_some((av, bv));
    Var::from_op(out, vec![a.clone(), b.clone()], FnBackward("mul", move |g: &Tensor, n: &[bool]| {
        let (av, bv) = saved.as_ref().unwrap();
        vec![n[0].then(|| reduce_to(&kernels::mul(g, bv), &av.shape())), n[1].then(|| reduce_to(&kernels::mul(g, av), &bv.shape()))]
    }))
}

pub fn scale(a: &Var, s: f32) -> Var {
    let out = kernels::elementwise::scale(&a.value(), s);
    Var::from_op(out, vec![a.clone()], FnBackward("scale", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::elementwise::scale(g, s))]))
}

// ---------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------

/// `a @ b` (2-d, or batched `a` with shared 2-d `b`).
pub fn matmul(a: &Var, b: &Var) -> Var {
    let (av, bv) = (a.value(), b.value());
    let out = kernels::linalg::matmul(&av, &bv);
    Var::from_op(out, vec![a.clone(), b.clone()], FnBackward("matmul", move |g: &Tensor, n: &[bool]| {
        let da = n[0].then(|| kernels::linalg::matmul_t(g, &bv, false, true));
        let db = n[1].then(|| {
            if bv.ndim() > 2 {
                return kernels::linalg::matmul_t(&av, g, true, false);
            }
            // shared 2-d b: flatten the batch of a into rows
            let k = av.dim(-1);
            let m = av.numel() / k;
            let a2 = av.reshape(&[m, k]);
            let g2 = g.reshape(&[m, g.dim(-1)]);
            kernels::linalg::matmul_t(&a2, &g2, true, false)
        });
        vec![da, db]
    }))
}

/// `x @ w^T + b` (PyTorch `Linear`).
pub fn linear(x: &Var, w: &Var, b: Option<&Var>) -> Var {
    let (xv, wv) = (x.value(), w.value());
    let bv = b.map(|b| b.value());
    let out = kernels::linalg::linear(&xv, &wv, bv.as_ref(), Act::None);
    let mut inputs = vec![x.clone(), w.clone()];
    if let Some(b) = b {
        inputs.push(b.clone());
    }
    Var::from_op(out, inputs, FnBackward("linear", move |g: &Tensor, n: &[bool]| {
        let nb = n.get(2).copied().unwrap_or(false);
        let (dx, dw, db) = kernels::linalg::linear_backward(&xv, &wv, g, n[0], n[1], nb);
        let mut v = vec![dx, dw];
        if n.len() > 2 {
            v.push(db);
        }
        v
    }))
}

// ---------------------------------------------------------------------------
// Convolution
// ---------------------------------------------------------------------------

/// N-d convolution (rank of `x` decides 1-d/2-d/3-d).
pub fn conv(x: &Var, w: &Var, b: Option<&Var>, p: ConvParams) -> Var {
    let (xv, wv) = (x.value(), w.value());
    let bv = b.map(|b| b.value());
    let out = kernels::conv::conv_forward(&xv, &wv, bv.as_ref(), &p);
    let mut inputs = vec![x.clone(), w.clone()];
    if let Some(b) = b {
        inputs.push(b.clone());
    }
    Var::from_op(out, inputs, FnBackward("conv", move |g: &Tensor, n: &[bool]| {
        let nb = n.get(2).copied().unwrap_or(false);
        let gr = kernels::conv::conv_backward(&xv, &wv, g, &p, n[0], n[1], nb);
        let mut v = vec![gr.dx, gr.dw];
        if n.len() > 2 {
            v.push(gr.db);
        }
        v
    }))
}

/// Deformable conv (v1 without `mask`, v2 with), see [`kernels::deform`]: `x`, `offset`, `mask` and the weights all
/// take gradients. Backward recomputes the sampled columns chunk by chunk instead of keeping them from forward.
pub fn deform_conv2d(x: &Var, offset: &Var, mask: Option<&Var>, w: &Var, b: Option<&Var>, p: kernels::deform::DeformParams) -> Var {
    let (xv, ov, wv) = (x.value(), offset.value(), w.value());
    let mv = mask.map(|m| m.value());
    let bv = b.map(|b| b.value());
    let out = kernels::deform::deform_conv_forward(&xv, &wv, &ov, mv.as_ref(), bv.as_ref(), &p).unwrap_or_else(|e| panic!("{e}"));
    let mut inputs = vec![x.clone(), offset.clone(), w.clone()];
    inputs.extend(mask.cloned());
    inputs.extend(b.cloned());
    let (has_m, has_b) = (mask.is_some(), b.is_some());
    Var::from_op(out, inputs, FnBackward("deform_conv2d", move |g: &Tensor, n: &[bool]| {
        let need_m = has_m && n[3];
        let need_b = has_b && n[3 + has_m as usize];
        let gr = kernels::deform::deform_conv_backward(&xv, &wv, &ov, mv.as_ref(), g, &p, [n[0], n[2], n[1], need_m, need_b]).unwrap_or_else(|e| panic!("{e}"));
        let mut v = vec![gr.dx, gr.doffset, gr.dw];
        if has_m {
            v.push(gr.dmask);
        }
        if has_b {
            v.push(gr.db);
        }
        v
    }))
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

pub fn activation(x: &Var, a: Activation) -> Var {
    let xv = x.value();
    let y = kernels::activation::activation(&xv, a);
    let saved = if a.backward_uses_output() { y.clone() } else { xv };
    Var::from_op(y, vec![x.clone()], FnBackward("activation", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::activation::activation_backward(a, &saved, g))]))
}

pub fn relu(x: &Var) -> Var {
    activation(x, Activation::Relu)
}

pub fn softmax(x: &Var) -> Var {
    let y = kernels::softmax(&x.value());
    let ys = y.clone();
    Var::from_op(y, vec![x.clone()], FnBackward("softmax", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::activation::softmax_backward(&ys, g))]))
}

pub fn log_softmax(x: &Var) -> Var {
    let y = kernels::log_softmax(&x.value());
    let ys = y.clone();
    Var::from_op(y, vec![x.clone()], FnBackward("log_softmax", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::activation::log_softmax_backward(&ys, g))]))
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------

/// Batch norm. In training mode uses batch statistics and updates the running
/// buffers; in eval mode uses the running buffers. `relu` fuses a ReLU.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm(x: &Var, gamma: Option<&Var>, beta: Option<&Var>, running_mean: &mut Tensor, running_var: &mut Tensor, training: bool, momentum: f32, eps: f32, relu: bool) -> Var {
    let xv = x.value();
    let gv = gamma.map(|g| g.value());
    let bv = beta.map(|b| b.value());
    let mut inputs = vec![x.clone()];
    let has_affine = gamma.is_some() && beta.is_some();
    if has_affine {
        inputs.push(gamma.unwrap().clone());
        inputs.push(beta.unwrap().clone());
    }
    if !training {
        let y = kernels::norm::batch_norm_eval(&xv, gv.as_ref(), bv.as_ref(), running_mean, running_var, eps, relu);
        let (scale, _) = kernels::norm::bn_fold(gv.as_ref(), bv.as_ref(), running_mean, running_var, eps, xv.dim(1));
        let yr = relu.then(|| y.clone());
        // statistics as used now (the running ones may change before backward)
        let (rm, rv) = (running_mean.clone(), running_var.clone());
        return Var::from_op(y, inputs, FnBackward("batch_norm_eval", move |g: &Tensor, n: &[bool]| {
            // eval-mode BN is an affine map: dx = g * scale (masked by relu); with xhat = (x - mean) / sqrt(var + eps),
            // y = gamma * xhat + beta: dgamma = sum g * xhat, dbeta = sum g, per channel (frozen-statistics fine-tuning)
            let gm = match &yr {
                Some(y) => kernels::activation::activation_backward(Activation::Relu, y, g),
                None => g.clone(),
            };
            let zero = vec![0.0; scale.len()];
            let dx = n[0].then(|| kernels::norm::channel_affine(&gm, &scale, &zero, false));
            let mut v = vec![dx];
            if n.len() > 1 {
                let c = xv.dim(1);
                let inner = xv.numel() / (xv.dim(0) * c);
                let (xd, gd) = (xv.data(), gm.data());
                let sums: Vec<(f64, f64)> = crate::runtime::parallel::parallel_map(c, |ch| {
                    let inv = 1.0 / (rv.data()[ch] as f64 + eps as f64).sqrt();
                    let mean = rm.data()[ch] as f64;
                    let (mut dg, mut db) = (0f64, 0f64);
                    for b in 0..xv.dim(0) {
                        let o = (b * c + ch) * inner;
                        for (xi, gi) in xd[o..o + inner].iter().zip(&gd[o..o + inner]) {
                            dg += *gi as f64 * (*xi as f64 - mean) * inv;
                            db += *gi as f64;
                        }
                    }
                    (dg, db)
                });
                v.push(n[1].then(|| Tensor::from_vec(sums.iter().map(|s| s.0 as f32).collect(), [c])));
                v.push(n[2].then(|| Tensor::from_vec(sums.iter().map(|s| s.1 as f32).collect(), [c])));
            }
            v
        }));
    }
    let (y, stats) = kernels::norm::batch_norm_train(&xv, gv.as_ref(), bv.as_ref(), eps, momentum, Some((running_mean, running_var)), relu);
    let yr = relu.then(|| y.clone());
    Var::from_op(y, inputs, FnBackward("batch_norm", move |g: &Tensor, n: &[bool]| {
        let (dx, dg, db) = kernels::norm::batch_norm_backward(&xv, g, gv.as_ref(), &stats, yr.as_ref(), n[0]);
        let mut v = vec![dx];
        if n.len() > 1 {
            v.push(n[1].then_some(dg));
            v.push(n[2].then_some(db));
        }
        v
    }))
}

pub fn layer_norm(x: &Var, normalized: usize, gamma: Option<&Var>, beta: Option<&Var>, eps: f32) -> Var {
    let xv = x.value();
    let gv = gamma.map(|g| g.value());
    let bv = beta.map(|b| b.value());
    let (y, st) = kernels::norm::layer_norm(&xv, normalized, gv.as_ref(), bv.as_ref(), eps);
    let mut inputs = vec![x.clone()];
    let affine = gamma.is_some() && beta.is_some();
    if affine {
        inputs.push(gamma.unwrap().clone());
        inputs.push(beta.unwrap().clone());
    }
    Var::from_op(y, inputs, FnBackward("layer_norm", move |g: &Tensor, n: &[bool]| {
        let (dx, dg, db) = kernels::norm::layer_norm_backward(&xv, g, normalized, gv.as_ref(), &st);
        let mut v = vec![n[0].then_some(dx)];
        if n.len() > 1 {
            v.push(n[1].then_some(dg));
            v.push(n[2].then_some(db));
        }
        v
    }))
}

pub fn group_norm(x: &Var, groups: usize, gamma: Option<&Var>, beta: Option<&Var>, eps: f32) -> Var {
    let xv = x.value();
    let gv = gamma.map(|g| g.value());
    let bv = beta.map(|b| b.value());
    let (y, st) = kernels::norm::group_norm(&xv, groups, gv.as_ref(), bv.as_ref(), eps);
    let mut inputs = vec![x.clone()];
    let affine = gamma.is_some() && beta.is_some();
    if affine {
        inputs.push(gamma.unwrap().clone());
        inputs.push(beta.unwrap().clone());
    }
    Var::from_op(y, inputs, FnBackward("group_norm", move |g: &Tensor, n: &[bool]| {
        let (dx, dg, db) = kernels::norm::group_norm_backward(&xv, g, groups, gv.as_ref(), &st);
        let mut v = vec![n[0].then_some(dx)];
        if n.len() > 1 {
            v.push(n[1].then_some(dg));
            v.push(n[2].then_some(db));
        }
        v
    }))
}

// ---------------------------------------------------------------------------
// Pooling & shape ops
// ---------------------------------------------------------------------------

pub fn max_pool(x: &Var, p: PoolParams) -> Var {
    let xv = x.value();
    let rg = Var::any_requires_grad(&[x]);
    if rg {
        if let Some((y, idx)) = kernels::cuda_train::max_pool(&xv, &p) {
            let xd = xv.dims().to_vec();
            return Var::from_op(y, vec![x.clone()], FnBackward("max_pool", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::cuda_train::max_pool_backward(&xd, &idx, g, &p))]));
        }
    }
    let (y, idx) = kernels::pool::max_pool_forward(&xv, &p, rg);
    let xd = xv.dims().to_vec();
    Var::from_op(y, vec![x.clone()], FnBackward("max_pool", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::pool::max_pool_backward(&xd, idx.as_ref().unwrap(), g))]))
}

pub fn avg_pool(x: &Var, p: PoolParams) -> Var {
    let xv = x.value();
    let y = kernels::pool::avg_pool_forward(&xv, &p);
    let xd = xv.dims().to_vec();
    Var::from_op(y, vec![x.clone()], FnBackward("avg_pool", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::pool::avg_pool_backward(&xd, &p, g))]))
}

pub fn global_avg_pool(x: &Var) -> Var {
    let xv = x.value();
    let y = kernels::pool::global_avg_pool(&xv);
    let xd = xv.dims().to_vec();
    Var::from_op(y, vec![x.clone()], FnBackward("global_avg_pool", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::pool::global_avg_pool_backward(&xd, g))]))
}

pub fn reshape(x: &Var, dims: &[usize]) -> Var {
    let xv = x.value();
    let old = xv.dims().to_vec();
    let y = xv.reshape(dims);
    Var::from_op(y, vec![x.clone()], FnBackward("reshape", move |g: &Tensor, _n: &[bool]| vec![Some(g.reshape(&old))]))
}

/// Flatten everything after the batch dim.
pub fn flatten(x: &Var) -> Var {
    let d = x.dims();
    reshape(x, &[d[0], d[1..].iter().product()])
}

/// Inverted dropout (identity when not training or p == 0).
pub fn dropout(x: &Var, p: f32, training: bool) -> Var {
    if !training || p <= 0.0 {
        return x.clone();
    }
    let xv = x.value();
    let keep = 1.0 - p;
    let mut mask = Tensor::empty(xv.shape());
    crate::tensor::rng::with_rng(|r| {
        for m in mask.data_mut() {
            *m = if r.uniform() < keep { 1.0 / keep } else { 0.0 };
        }
    });
    let y = kernels::mul(&xv, &mask);
    Var::from_op(y, vec![x.clone()], FnBackward("dropout", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::mul(g, &mask))]))
}

// ---------------------------------------------------------------------------
// Reductions & losses
// ---------------------------------------------------------------------------

pub fn sum(x: &Var) -> Var {
    let xv = x.value();
    let s = kernels::reduce::sum_all(&xv);
    let shape = xv.shape();
    Var::from_op(Tensor::scalar(s), vec![x.clone()], FnBackward("sum", move |g: &Tensor, _n: &[bool]| vec![Some(Tensor::full(shape, g.item()))]))
}

pub fn mean(x: &Var) -> Var {
    let xv = x.value();
    let n = xv.numel() as f32;
    let s = kernels::reduce::mean_all(&xv);
    let shape = xv.shape();
    Var::from_op(Tensor::scalar(s), vec![x.clone()], FnBackward("mean", move |g: &Tensor, _n: &[bool]| vec![Some(Tensor::full(shape, g.item() / n))]))
}

/// Mean cross-entropy of logits `[N, C]` against class indices.
pub fn cross_entropy(logits: &Var, targets: &[usize], label_smoothing: f32) -> Var {
    let (l, probs) = kernels::loss::cross_entropy(&logits.value(), targets, label_smoothing);
    let t = targets.to_vec();
    Var::from_op(Tensor::scalar(l), vec![logits.clone()], FnBackward("cross_entropy", move |g: &Tensor, _n: &[bool]| {
        vec![Some(kernels::loss::cross_entropy_backward(&probs, &t, label_smoothing, g.item()))]
    }))
}

pub fn mse(pred: &Var, target: &Tensor) -> Var {
    let pv = pred.value();
    let l = kernels::loss::mse(&pv, target);
    let t = target.clone();
    Var::from_op(Tensor::scalar(l), vec![pred.clone()], FnBackward("mse", move |g: &Tensor, _n: &[bool]| vec![Some(kernels::loss::mse_backward(&pv, &t, g.item()))]))
}

// ---------------------------------------------------------------------------
// Operator sugar
// ---------------------------------------------------------------------------

impl std::ops::Add for &Var {
    type Output = Var;
    fn add(self, o: &Var) -> Var {
        add(self, o)
    }
}
impl std::ops::Sub for &Var {
    type Output = Var;
    fn sub(self, o: &Var) -> Var {
        sub(self, o)
    }
}
impl std::ops::Mul for &Var {
    type Output = Var;
    fn mul(self, o: &Var) -> Var {
        mul(self, o)
    }
}

impl Var {
    pub fn relu(&self) -> Var {
        relu(self)
    }
    pub fn matmul(&self, o: &Var) -> Var {
        matmul(self, o)
    }
    pub fn sum(&self) -> Var {
        sum(self)
    }
    pub fn mean(&self) -> Var {
        mean(self)
    }
    pub fn reshape(&self, d: &[usize]) -> Var {
        reshape(self, d)
    }
    pub fn flatten(&self) -> Var {
        flatten(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    /// Central-difference gradient check of a scalar function of one input.
    fn gradcheck(f: &dyn Fn(&Var) -> Var, x: &Tensor, tol: f64) {
        let xv = Var::param(x.clone());
        let y = f(&xv);
        y.backward();
        let g = xv.grad().expect("no grad");
        let h = 1e-2f32;
        for i in 0..x.numel() {
            let mut a = x.clone();
            a.data_mut()[i] += h;
            let mut b = x.clone();
            b.data_mut()[i] -= h;
            let fa = crate::autograd::no_grad(|| f(&Var::constant(a)).item()) as f64;
            let fb = crate::autograd::no_grad(|| f(&Var::constant(b)).item()) as f64;
            let num = (fa - fb) / (2.0 * h as f64);
            let ana = g.data()[i] as f64;
            assert!((num - ana).abs() <= tol * (1.0 + num.abs()), "elem {i}: numeric {num} vs analytic {ana}");
        }
    }

    #[test]
    fn grads_of_basic_ops() {
        let mut rng = Rng::new(11);
        let x = Tensor::randn([3, 4], &mut rng);
        let w = Var::constant(Tensor::randn([4, 5], &mut rng));
        let b = Var::constant(Tensor::randn([5], &mut rng));
        gradcheck(&|v| (&matmul(v, &w) + &b).relu().sum(), &x, 2e-2);
        gradcheck(&|v| mul(v, v).mean(), &x, 1e-2);
        gradcheck(&|v| cross_entropy(v, &[0, 3, 1], 0.1), &x, 1e-2);
        gradcheck(&|v| log_softmax(v).sum(), &x, 1e-2);
        gradcheck(&|v| mul(&softmax(v), &Var::constant(Tensor::arange([3, 4]))).sum(), &x, 1e-2);
        gradcheck(&|v| activation(v, Activation::Gelu).sum(), &x, 1e-2);
        gradcheck(&|v| activation(v, Activation::Silu).sum(), &x, 1e-2);
        gradcheck(&|v| activation(v, Activation::Tanh).sum(), &x, 1e-2);
        gradcheck(&|v| sub(v, &Var::constant(Tensor::ones([4]))).sum(), &x, 1e-2);
    }

    #[test]
    fn grads_through_a_small_cnn() {
        let mut rng = Rng::new(12);
        let x = Tensor::randn([2, 3, 6, 6], &mut rng);
        let w1 = Var::constant(Tensor::randn([4, 3, 3, 3], &mut rng));
        let w2 = Var::constant(Tensor::randn([5, 4 * 3 * 3], &mut rng));
        let f = |v: &Var| {
            let mut rm = Tensor::zeros([4]);
            let mut rv = Tensor::ones([4]);
            let h = conv(v, &w1, None, ConvParams::conv2d(1, 1));
            let h = batch_norm(&h, None, None, &mut rm, &mut rv, true, 0.1, 1e-5, true);
            let h = max_pool(&h, PoolParams::uniform(2, 2, 2, 0));
            let h = flatten(&h);
            let o = linear(&h, &w2, None);
            cross_entropy(&o, &[1, 4], 0.0)
        };
        gradcheck(&f, &x, 5e-2);
    }

    #[test]
    fn param_grads_and_accumulation() {
        let mut rng = Rng::new(13);
        let w = Var::param(Tensor::randn([4, 3, 3, 3], &mut rng));
        let b = Var::param(Tensor::randn([4], &mut rng));
        let x = Var::constant(Tensor::randn([2, 3, 5, 5], &mut rng));
        let loss = conv(&x, &w, Some(&b), ConvParams::conv2d(1, 1)).sum();
        loss.backward();
        let g1 = w.grad().unwrap();
        let gb = b.grad().unwrap();
        assert!(gb.data().iter().all(|v| (v - 50.0).abs() < 1e-3)); // 2 * 5 * 5
        let loss2 = conv(&x, &w, Some(&b), ConvParams::conv2d(1, 1)).sum();
        loss2.backward();
        let g2 = w.grad().unwrap();
        for (a, c) in g1.data().iter().zip(g2.data()) {
            assert!((2.0 * a - c).abs() < 1e-3);
        }
    }

    #[test]
    fn no_grad_records_nothing() {
        let w = Var::param(Tensor::ones([2, 2]));
        let y = crate::autograd::no_grad(|| matmul(&w, &w));
        assert!(!y.requires_grad());
    }

    /// deform_conv2d through autograd gives the kernel's gradients for every input (with and without mask and bias),
    /// and composes with the convs that predict offsets and mask (DCNv2 block).
    #[test]
    fn deform_conv2d_gradients() {
        use crate::kernels::deform::{deform_conv_backward, DeformParams};
        let mut rng = Rng::new(41);
        let p = DeformParams { pad: [1, 1], offset_groups: 2, ..Default::default() };
        for (with_m, with_b) in [(true, true), (false, true), (true, false), (false, false)] {
            let x = Var::param(Tensor::randn([2, 4, 6, 7], &mut rng));
            let off = Var::param(Tensor::randn([2, 36, 6, 7], &mut rng));
            let m = Var::param(Tensor::rand_uniform([2, 18, 6, 7], 0.0, 1.0, &mut rng));
            let w = Var::param(Tensor::randn([5, 4, 3, 3], &mut rng));
            let b = Var::param(Tensor::randn([5], &mut rng));
            let dy = Tensor::randn([2, 5, 6, 7], &mut rng);
            let y = deform_conv2d(&x, &off, with_m.then_some(&m), &w, with_b.then_some(&b), p);
            y.backward_with(dy.clone());
            let mv = m.value();
            let k = deform_conv_backward(&x.value(), &w.value(), &off.value(), with_m.then_some(&mv), &dy, &p, [true; 5]).unwrap();
            assert_eq!(x.grad().unwrap().data(), k.dx.unwrap().data());
            assert_eq!(off.grad().unwrap().data(), k.doffset.unwrap().data());
            assert_eq!(w.grad().unwrap().data(), k.dw.unwrap().data());
            assert_eq!(m.grad().is_some(), with_m);
            if with_m {
                assert_eq!(m.grad().unwrap().data(), k.dmask.unwrap().data());
            }
            assert_eq!(b.grad().is_some(), with_b);
            if with_b {
                assert_eq!(b.grad().unwrap().data(), k.db.unwrap().data());
            }
        }
        // DCNv2 block: offsets and mask predicted from x by convs; the offset conv's weight gets a gradient
        let x = Var::param(Tensor::randn([1, 4, 6, 6], &mut rng));
        let wo = Var::param(Tensor::from_vec(Tensor::randn([36 * 4 * 9], &mut rng).data().iter().map(|v| v * 0.1).collect(), [36, 4, 3, 3]));
        let wm = Var::param(Tensor::randn([18, 4, 3, 3], &mut rng));
        let w = Var::param(Tensor::randn([5, 4, 3, 3], &mut rng));
        let cp = ConvParams::uniform(2, 1, 1, 1, 1);
        let off = conv(&x, &wo, None, cp);
        let m = activation(&conv(&x, &wm, None, cp), Activation::Sigmoid);
        let y = deform_conv2d(&x, &off, Some(&m), &w, None, p);
        y.sum().backward();
        for (name, v) in [("x", &x), ("offset conv", &wo), ("mask conv", &wm), ("weight", &w)] {
            let g = v.grad().unwrap_or_else(|| panic!("{name}: no gradient"));
            assert!(g.data().iter().all(|v| v.is_finite()) && g.data().iter().any(|&v| v != 0.0), "{name}: gradient {:?}", &g.data()[..4]);
        }
    }
}
