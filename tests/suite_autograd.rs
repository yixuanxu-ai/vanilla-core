//! Every differentiable function: backward's gradients against central differences of the forward, for every
//! input that takes a gradient, over shapes with odd sizes and size-1 dims. Also: gradients accumulate over two
//! backward passes, constants get none, no_grad records nothing, and the fused update and checkpointing give the
//! same gradients as plain backward.
mod common;
use common::*;
use vanilla_core::autograd::{functions as F, no_grad, Var};
use vanilla_core::kernels::activation::Activation;
use vanilla_core::kernels::conv::ConvParams;
use vanilla_core::kernels::pool::PoolParams;
use vanilla_core::tensor::{rng::Rng, Tensor};

/// loss = sum(f(inputs) * R), R a fixed random weighting, computed in float64 from the output values.
fn loss64(out: &Tensor, r: &Tensor) -> f64 {
    out.data().iter().zip(r.data()).map(|(&a, &b)| a as f64 * b as f64).sum()
}

/// Check backward's gradient of every input against central differences at up to `samples` coordinates each.
fn gradcheck(name: &str, inputs: Vec<Tensor>, f: impl Fn(&[Var]) -> Var) {
    let mut rng = Rng::new(name.len() as u64 * 7919 + 1);
    let vars: Vec<Var> = inputs.iter().map(|t| Var::param(t.clone())).collect();
    let out = f(&vars);
    let r = Tensor::randn(out.value().dims().to_vec(), &mut rng);
    let loss = F::sum(&F::mul(&out, &Var::constant(r.clone())));
    loss.backward();
    let eval = |xs: &[Tensor]| no_grad(|| loss64(&f(&xs.iter().map(|t| Var::constant(t.clone())).collect::<Vec<_>>()).value(), &r));
    for (k, x) in inputs.iter().enumerate() {
        let g = vars[k].grad().unwrap_or_else(|| panic!("{name}: input {k} got no gradient"));
        assert_eq!(g.dims(), x.dims(), "{name}: input {k} gradient shape");
        let gmax = g.data().iter().fold(0f64, |a, &v| a.max(v.abs() as f64)).max(1e-3);
        let n = x.numel();
        let picks: Vec<usize> = if n <= 40 { (0..n).collect() } else { (0..40).map(|_| (rng.uniform() * n as f32) as usize % n).collect() };
        let mut checked = 0;
        for &i in &picks {
            let h = 1e-3f32 * x.data()[i].abs().max(1.0);
            let mut xs = inputs.clone();
            let at = |xs: &mut Vec<Tensor>, v: f32| {
                xs[k].data_mut()[i] = v;
                eval(xs)
            };
            let x0 = x.data()[i];
            let (fp, fm, f0) = (at(&mut xs, x0 + h), at(&mut xs, x0 - h), at(&mut xs, x0));
            let (right, left) = ((fp - f0) / h as f64, (f0 - fm) / h as f64);
            // a kink (relu at 0, a max changing hands) between the two sides: no derivative to compare
            if (right - left).abs() > 0.05 * gmax {
                continue;
            }
            let num = (fp - fm) / (2.0 * h as f64);
            let e = (num - g.data()[i] as f64).abs() / gmax;
            assert!(e < 3e-3, "{name}: d/dinput{k}[{i}]: backward {} vs numeric {num} (rel {e:.1e})", g.data()[i]);
            checked += 1;
        }
        assert!(checked * 2 >= picks.len(), "{name}: input {k}: only {checked}/{} coordinates were smooth", picks.len());
    }
}

#[test]
fn every_function_has_correct_gradients() {
    let mut r = Rng::new(77);
    let t = |d: &[usize], r: &mut Rng| randn(d, r);
    gradcheck("add broadcast", vec![t(&[2, 3, 4], &mut r), t(&[3, 1], &mut r)], |v| F::add(&v[0], &v[1]));
    gradcheck("sub broadcast", vec![t(&[2, 3, 4], &mut r), t(&[4], &mut r)], |v| F::sub(&v[0], &v[1]));
    gradcheck("mul broadcast", vec![t(&[2, 3, 4], &mut r), t(&[2, 1, 4], &mut r)], |v| F::mul(&v[0], &v[1]));
    gradcheck("scale", vec![t(&[5, 3], &mut r)], |v| F::scale(&v[0], -1.75));
    gradcheck("matmul", vec![t(&[3, 7], &mut r), t(&[7, 5], &mut r)], |v| F::matmul(&v[0], &v[1]));
    gradcheck("matmul batched", vec![t(&[2, 3, 4], &mut r), t(&[4, 6], &mut r)], |v| F::matmul(&v[0], &v[1]));
    gradcheck("linear", vec![t(&[4, 9], &mut r), t(&[6, 9], &mut r), t(&[6], &mut r)], |v| F::linear(&v[0], &v[1], Some(&v[2])));
    gradcheck("linear no bias 3-d", vec![t(&[2, 3, 5], &mut r), t(&[4, 5], &mut r)], |v| F::linear(&v[0], &v[1], None));
    for (name, xd, wd, p) in [
        ("conv2d", vec![2, 3, 7, 6], vec![4, 3, 3, 3], ConvParams::uniform(2, 1, 1, 1, 1)),
        ("conv2d strided dilated", vec![1, 4, 9, 9], vec![6, 4, 3, 3], ConvParams::uniform(2, 2, 2, 2, 1)),
        ("conv2d grouped", vec![2, 6, 5, 5], vec![9, 2, 3, 3], ConvParams::uniform(2, 1, 1, 1, 3)),
        ("conv2d depthwise", vec![1, 5, 6, 6], vec![5, 1, 3, 3], ConvParams::uniform(2, 1, 1, 1, 5)),
        ("conv2d pointwise", vec![2, 8, 3, 4], vec![5, 8, 1, 1], ConvParams::uniform(2, 1, 0, 1, 1)),
        ("conv1d", vec![2, 3, 11], vec![4, 3, 5], ConvParams::uniform(1, 2, 2, 1, 1)),
        ("conv3d", vec![1, 2, 4, 5, 4], vec![3, 2, 3, 3, 3], ConvParams::uniform(3, 1, 1, 1, 1)),
    ] {
        let b = t(&[wd[0]], &mut r);
        gradcheck(name, vec![t(&xd, &mut r), t(&wd, &mut r), b], move |v| F::conv(&v[0], &v[1], Some(&v[2]), p));
    }
    {
        use vanilla_core::kernels::deform::DeformParams;
        let p = DeformParams { pad: [1, 1], offset_groups: 2, ..Default::default() };
        let (x, off, m, w, b) = (t(&[1, 4, 5, 5], &mut r), uniform(&[1, 36, 5, 5], -1.5, 1.5, &mut r), uniform(&[1, 18, 5, 5], 0.1, 0.9, &mut r), t(&[3, 4, 3, 3], &mut r), t(&[3], &mut r));
        gradcheck("deform conv v2", vec![x, off, m, w, b], move |v| F::deform_conv2d(&v[0], &v[1], Some(&v[2]), &v[3], Some(&v[4]), p));
    }
    for a in [Activation::Relu, Activation::Relu6, Activation::LeakyRelu(0.1), Activation::Sigmoid, Activation::Tanh, Activation::Gelu, Activation::Silu] {
        let x = uniform(&[3, 17], -7.0, 7.0, &mut r);
        gradcheck(&format!("{a:?}"), vec![x], move |v| F::activation(&v[0], a));
    }
    gradcheck("relu", vec![t(&[4, 5], &mut r)], |v| F::relu(&v[0]));
    gradcheck("softmax", vec![t(&[3, 7], &mut r)], |v| F::softmax(&v[0]));
    gradcheck("log_softmax", vec![t(&[4, 6], &mut r)], |v| F::log_softmax(&v[0]));
    for training in [true, false] {
        let (x, g, b) = (t(&[3, 4, 3, 2], &mut r), t(&[4], &mut r), t(&[4], &mut r));
        let (rm, rv) = (t(&[4], &mut r), uniform(&[4], 0.5, 2.0, &mut r));
        for relu in [false, true] {
            let (rm, rv) = (rm.clone(), rv.clone());
            gradcheck(&format!("batch_norm train {training} relu {relu}"), vec![x.clone(), g.clone(), b.clone()], move |v| {
                let (mut m, mut s) = (rm.clone(), rv.clone());
                F::batch_norm(&v[0], Some(&v[1]), Some(&v[2]), &mut m, &mut s, training, 0.1, 1e-5, relu)
            });
        }
    }
    gradcheck("layer_norm", vec![t(&[3, 2, 8], &mut r), t(&[8], &mut r), t(&[8], &mut r)], |v| F::layer_norm(&v[0], 8, Some(&v[1]), Some(&v[2]), 1e-5));
    gradcheck("group_norm", vec![t(&[2, 6, 3, 3], &mut r), t(&[6], &mut r), t(&[6], &mut r)], |v| F::group_norm(&v[0], 3, Some(&v[1]), Some(&v[2]), 1e-5));
    gradcheck("max_pool", vec![t(&[2, 3, 7, 7], &mut r)], |v| F::max_pool(&v[0], PoolParams::uniform(2, 3, 2, 1)));
    let mut ceil = PoolParams::uniform(2, 3, 2, 0);
    ceil.ceil_mode = true;
    gradcheck("max_pool ceil", vec![t(&[1, 2, 8, 8], &mut r)], move |v| F::max_pool(&v[0], ceil));
    gradcheck("avg_pool", vec![t(&[2, 3, 6, 6], &mut r)], |v| F::avg_pool(&v[0], PoolParams::uniform(2, 2, 2, 0)));
    let mut excl = PoolParams::uniform(2, 3, 1, 1);
    excl.count_include_pad = false;
    gradcheck("avg_pool exclude pad", vec![t(&[1, 2, 5, 5], &mut r)], move |v| F::avg_pool(&v[0], excl));
    gradcheck("global_avg_pool", vec![t(&[2, 3, 4, 5], &mut r)], |v| F::global_avg_pool(&v[0]));
    gradcheck("reshape", vec![t(&[2, 3, 4], &mut r)], |v| F::reshape(&v[0], &[4, 6]));
    gradcheck("flatten", vec![t(&[2, 3, 4], &mut r)], |v| F::flatten(&v[0]));
    gradcheck("dropout eval", vec![t(&[3, 4], &mut r)], |v| F::dropout(&v[0], 0.5, false));
    gradcheck("sum", vec![t(&[3, 4], &mut r)], |v| F::sum(&v[0]));
    gradcheck("mean", vec![t(&[3, 4], &mut r)], |v| F::mean(&v[0]));
    let target = t(&[4, 3], &mut r);
    gradcheck("mse", vec![t(&[4, 3], &mut r)], move |v| F::mse(&v[0], &target));
    for ls in [0.0, 0.1] {
        gradcheck(&format!("cross_entropy smoothing {ls}"), vec![t(&[5, 7], &mut r)], move |v| F::cross_entropy(&v[0], &[0, 6, 3, 3, 1], ls));
    }
}

/// Dropout in training: the gradient is the mask the forward drew (same positions zero, same scale).
#[test]
fn dropout_gradient_is_its_mask() {
    let x = Var::param(Tensor::ones([1000]));
    let y = F::dropout(&x, 0.3, true);
    F::sum(&y).backward();
    let (yv, g) = (y.value(), x.grad().unwrap());
    assert_eq!(yv.data(), g.data(), "gradient of sum(dropout(1)) equals the output");
    let kept = yv.data().iter().filter(|&&v| v != 0.0).count();
    assert!((600..800).contains(&kept), "kept {kept} of 1000 at p = 0.3");
    assert!(yv.data().iter().all(|&v| v == 0.0 || (v - 1.0 / 0.7).abs() < 1e-6));
}

#[test]
fn gradients_accumulate_and_constants_get_none() {
    let mut r = Rng::new(3);
    let (a, b) = (Var::param(randn(&[3, 4], &mut r)), Var::constant(randn(&[3, 4], &mut r)));
    let loss = || F::sum(&F::mul(&a, &b));
    loss().backward();
    let g1 = a.grad().unwrap();
    loss().backward();
    let g2 = a.grad().unwrap();
    for (x, y) in g1.data().iter().zip(g2.data()) {
        assert_eq!(*y, 2.0 * x, "second backward adds");
    }
    assert!(b.grad().is_none(), "a constant gets no gradient");
    // no_grad: nothing recorded, backward through it impossible
    let c = no_grad(|| F::mul(&a, &a));
    assert!(!c.requires_grad());
}

/// backward_and_step and checkpointing see the same gradients as a plain backward (through an SGD step with
/// lr 1: the weight change is the gradient).
#[test]
fn fused_step_and_checkpoint_see_the_same_gradients() {
    use vanilla_core::autograd::checkpoint;
    use vanilla_core::nn::optim::{backward_and_step, Optimizer, Sgd};
    let mut r = Rng::new(9);
    let x = randn(&[3, 5], &mut r);
    let (w1, w2) = (randn(&[6, 5], &mut r), randn(&[4, 6], &mut r));
    let run = |mode: u8| {
        let (a, b) = (Var::param(w1.clone()), Var::param(w2.clone()));
        let mut opt = Sgd::new(vec![a.clone(), b.clone()], 1.0, 0.0, 0.0, false);
        let xin = Var::constant(x.clone());
        let h = if mode == 2 {
            let a2 = a.clone();
            checkpoint(&xin, std::slice::from_ref(&a), std::sync::Arc::new(move |v: &Var| F::activation(&F::linear(v, &a2, None), Activation::Tanh)))
        } else {
            F::activation(&F::linear(&xin, &a, None), Activation::Tanh)
        };
        let loss = F::sum(&F::linear(&h, &b, None));
        if mode == 1 {
            backward_and_step(&loss, &mut opt);
        } else {
            loss.backward();
            opt.step();
        }
        (a.value().data().to_vec(), b.value().data().to_vec())
    };
    let plain = run(0);
    assert_eq!(run(1), plain, "fused step");
    assert_eq!(run(2), plain, "checkpointed");
}
