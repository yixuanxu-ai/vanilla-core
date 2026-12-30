//! Every layer and model: the training forward (in eval mode), plain inference and prepared inference (folded,
//! fused, packed) agree; exported graphs agree with the module; saved and loaded weights give identical outputs;
//! every quantization format stays within its bound; and misuse gives errors, never a crash.
mod common;
use common::*;
use vanilla_core::autograd::{no_grad, Var};
use vanilla_core::graph::exec::Model;
use vanilla_core::kernels::activation::Activation;
use vanilla_core::kernels::pool::PoolParams;
use vanilla_core::nn::layers::*;
use vanilla_core::nn::models::{simple_cnn, BasicBlock, ResNet};
use vanilla_core::nn::{load_state_dict, state_dict, Module};
use vanilla_core::tensor::{rng::Rng, Tensor};

/// BatchNorm statistics and affine parameters away from their defaults, so folding them is tested.
fn randomize(m: &dyn Module, seed: u64) {
    let mut r = Rng::new(seed);
    m.visit_buffers("", &mut |n, b| {
        let mut t = b.lock().unwrap();
        let c = t.numel();
        if n.ends_with("running_var") {
            *t = Tensor::rand_uniform([c], 0.5, 2.0, &mut r);
        } else if n.ends_with("running_mean") {
            *t = Tensor::randn([c], &mut r);
        }
    });
    m.visit_params("", &mut |n, p| {
        if n.contains("bn") || n.ends_with("bias") || p.value().ndim() == 1 {
            let d = p.value().dims().to_vec();
            p.update_value(|t| *t = Tensor::rand_uniform(d.clone(), 0.5, 1.5, &mut r));
        }
    });
}

fn modules() -> Vec<(&'static str, Box<dyn Module>, Vec<usize>)> {
    let pool = |k: usize, s: usize, p: usize| PoolParams::uniform(2, k, s, p);
    let mut excl = pool(3, 1, 1);
    excl.count_include_pad = false;
    let mut ceil = pool(3, 2, 0);
    ceil.ceil_mode = true;
    let mut v: Vec<(&'static str, Box<dyn Module>, Vec<usize>)> = vec![
        ("conv2d", Box::new(Conv2d(3, 8, 3, 1, 1)), vec![2, 3, 9, 7]),
        ("conv2d strided", Box::new(Conv2d(4, 6, 5, 2, 2)), vec![1, 4, 11, 11]),
        ("conv grouped dilated", Box::new(Conv::with(2, 6, 9, 3, 1, 2, 2, 3, true)), vec![2, 6, 10, 9]),
        ("conv depthwise", Box::new(Conv::with(2, 8, 8, 3, 1, 1, 1, 8, false)), vec![2, 8, 6, 6]),
        ("conv1d", Box::new(Conv1d(3, 5, 3, 1, 1)), vec![2, 3, 13]),
        ("conv3d", Box::new(Conv3d(2, 4, 3, 1, 1)), vec![1, 2, 5, 6, 4]),
        ("linear", Box::new(Linear::new(17, 9)), vec![5, 17]),
        ("batchnorm", Box::new(BatchNorm2d(5)), vec![3, 5, 4, 4]),
        ("layernorm", Box::new(LayerNorm::new(8)), vec![3, 4, 8]),
        ("groupnorm", Box::new(GroupNorm::new(2, 6)), vec![2, 6, 3, 3]),
        ("maxpool", Box::new(MaxPool2d(3, 2, 1)), vec![2, 3, 9, 9]),
        ("maxpool ceil", Box::new(MaxPool(ceil)), vec![1, 2, 8, 8]),
        ("avgpool", Box::new(AvgPool(pool(2, 2, 0))), vec![2, 3, 8, 6]),
        ("avgpool exclude pad", Box::new(AvgPool(excl)), vec![1, 2, 5, 5]),
        ("global avg pool", Box::new(GlobalAvgPool), vec![2, 3, 5, 4]),
        ("flatten", Box::new(Flatten), vec![2, 3, 4, 5]),
        ("dropout (eval)", Box::new(Dropout::new(0.5)), vec![3, 7]),
        ("identity", Box::new(Identity), vec![2, 3]),
        ("basic block", Box::new(BasicBlock::new(8, 8, 1)), vec![2, 8, 8, 8]),
        ("basic block downsample", Box::new(BasicBlock::new(4, 8, 2)), vec![2, 4, 9, 9]),
        ("resnet-8 cifar", Box::new(ResNet::cifar(1, 10)), vec![2, 3, 16, 16]),
        ("simple cnn", Box::new(simple_cnn(3, 10, 16)), vec![2, 3, 16, 16]),
        (
            "sequential conv-bn-relu-pool-linear",
            Box::new(Sequential::new(vec![Box::new(Conv2d(3, 6, 3, 1, 1)), Box::new(BatchNorm2d(6)), Box::new(ReLU()), Box::new(MaxPool2d(2, 2, 0)), Box::new(Flatten), Box::new(Linear::new(6 * 4 * 4, 5))])),
            vec![2, 3, 8, 8],
        ),
        ("checkpointed sequential", Box::new(Checkpoint::new(Sequential::new(vec![Box::new(Conv2d(3, 4, 3, 1, 1)), Box::new(BatchNorm2d(4)), Box::new(ReLU())]))), vec![2, 3, 6, 6]),
    ];
    for a in [Activation::Relu, Activation::Relu6, Activation::LeakyRelu(0.2), Activation::Sigmoid, Activation::Tanh, Activation::Gelu, Activation::Silu] {
        v.push((Box::leak(format!("act {a:?}").into_boxed_str()), Box::new(Act_(a)), vec![3, 11]));
    }
    v
}

#[test]
fn forward_infer_and_prepared_infer_agree() {
    let mut r = Rng::new(5);
    let n = modules().len();
    assert!(n >= 30, "{n} modules");
    for (name, m, dims) in modules() {
        randomize(m.as_ref(), 11);
        m.set_training(false);
        let x = randn(&dims, &mut r).data().iter().map(|v| v * 2.0).collect::<Vec<_>>();
        let x = Tensor::from_vec(x, dims.clone());
        let fwd = no_grad(|| m.forward(&Var::constant(x.clone())).value());
        let inf = m.infer(&x);
        m.prepare_inference();
        let prep = m.infer(&x);
        let want = A::of(&fwd);
        for (what, got) in [("infer", &inf), ("prepared infer", &prep)] {
            let e = rel_err(got, &want);
            assert!(e < 2e-5, "{name}: {what} differs from forward by {e:.2e}");
        }
        // prepared inference is repeatable, and training mode clears the caches (forward works again)
        assert_eq!(m.infer(&x).data(), prep.data(), "{name}: prepared infer repeatable");
        m.set_training(true);
        m.set_training(false);
        let e = rel_err(&m.infer(&x), &want);
        assert!(e < 2e-5, "{name}: after set_training round trip: {e:.2e}");
    }
}

#[test]
fn exported_graphs_match_their_modules() {
    use vanilla_core::graph::export::export;
    let mut r = Rng::new(6);
    let mut done = 0;
    for (name, m, dims) in modules() {
        randomize(m.as_ref(), 12);
        m.set_training(false);
        let g = match export(m.as_ref(), &dims.iter().map(|&d| d as i64).collect::<Vec<_>>()) {
            Ok(g) => g,
            Err(_) => continue, // not every module type has a graph form (norm layers other than BN, dropout, ...)
        };
        let x = randn(&dims, &mut r);
        let want = A::of(&m.infer(&x));
        let got = Model::new(&g).unwrap_or_else(|e| panic!("{name}: {e}")).run1(&x).unwrap();
        let e = rel_err(&got, &want);
        assert!(e < 2e-5, "{name}: exported graph differs by {e:.2e}");
        // and through the .vn file
        let gv = vanilla_core::graph::vn::from_bytes(&vanilla_core::graph::vn::to_bytes(&g).unwrap()).unwrap();
        assert_eq!(Model::new(&gv).unwrap().run1(&x).unwrap().data(), got.data(), "{name}: .vn");
        done += 1;
    }
    assert!(done >= 18, "only {done} modules exported");
}

#[test]
fn saved_weights_load_back_exactly() {
    let dir = std::env::temp_dir().join(format!("vanilla-suite-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut r = Rng::new(7);
    for (i, ((name, a, dims), (_, b, _))) in modules().into_iter().zip(modules()).enumerate() {
        randomize(a.as_ref(), 20 + i as u64);
        a.set_training(false);
        b.set_training(false);
        let sd = state_dict(a.as_ref());
        let path = dir.join(format!("{i}.bin"));
        vanilla_core::tensor::io::save(&path, &sd).unwrap();
        let back = vanilla_core::tensor::io::load(&path).unwrap();
        assert_eq!(back.len(), sd.len(), "{name}");
        for ((n1, t1), (n2, t2)) in sd.iter().zip(&back) {
            assert_eq!(n1, n2, "{name}");
            assert_eq!(t1.dims(), t2.dims(), "{name}: {n1}");
            assert_eq!(t1.data(), t2.data(), "{name}: {n1}");
        }
        let missing = load_state_dict(b.as_ref(), &back);
        assert!(missing.is_empty(), "{name}: not loaded: {missing:?}");
        let x = randn(&dims, &mut r);
        assert_eq!(a.infer(&x).data(), b.infer(&x).data(), "{name}: loaded model differs");
    }
    // a model of another shape: the mismatches are reported, not silently half-loaded
    let small = Linear::new(4, 3);
    let missing = load_state_dict(&small, &state_dict(&Linear::new(5, 3)));
    assert!(!missing.is_empty(), "shape mismatch not reported");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_quantization_format_within_its_bound() {
    use vanilla_core::kernels::quant::{QTensor, QType};
    let mut r = Rng::new(8);
    let mut t = randn(&[64, 96], &mut r);
    // outliers, exact zeros, a constant row, tiny values (rows of 96 = 3 blocks of 32, so rows hold whole blocks)
    t.data_mut()[5] = 40.0;
    t.data_mut()[700] = -25.0;
    t.data_mut()[960..1056].fill(0.0);
    t.data_mut()[1920..2016].fill(0.75);
    t.data_mut()[2976..3072].iter_mut().for_each(|v| *v *= 1e-6);
    let mut prev = 0.0;
    for qt in QType::ALL {
        let q = QTensor::quantize(&t, qt);
        let d = q.dequantize();
        assert_eq!(d.dims(), t.dims());
        let rms = (t.data().iter().zip(d.data()).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / t.numel() as f64).sqrt();
        // per row of 96 (several blocks): error bounded by the row's largest magnitude over the levels
        let levels = match qt {
            QType::F16 => 2048.0,
            QType::Q8 => 127.0,
            QType::Q4 => 7.0,
            QType::Q2 => 1.5,
            QType::Q1 => 1.0,
        };
        for row in 0..64 {
            let (a, b) = (&t.data()[row * 96..(row + 1) * 96], &d.data()[row * 96..(row + 1) * 96]);
            let amax = a.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            let e = a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs() as f64));
            // f16 (the values in F16, the scales elsewhere) has a fixed absolute step of 2^-24 below 6e-5
            let floor = 6e-8 * if qt == QType::F16 { 1.0 } else { levels };
            assert!(e <= amax / levels * 1.01 + floor, "{qt:?} row {row}: error {e:.3e} over bound {:.3e}", amax / levels);
        }
        // zeros stay zero in every format; a constant row is exact from Q8 up
        assert!(d.data()[960..1056].iter().all(|&v| v == 0.0), "{qt:?}: zeros");
        if matches!(qt, QType::F16 | QType::Q8) {
            assert!(d.data()[1920..2016].iter().all(|&v| (v - 0.75).abs() < 1e-3), "{qt:?}: constant row");
        }
        assert!(rms >= prev, "{qt:?}: fewer bits, smaller error? {rms} < {prev}");
        prev = rms;
    }
}

#[test]
fn quantized_models_stay_close_and_save_exactly() {
    use vanilla_core::graph::export::export;
    use vanilla_core::kernels::quant::QType;
    let m = simple_cnn(3, 10, 16);
    randomize(&m, 30);
    m.set_training(false);
    let g = export(&m, &[-1, 3, 16, 16]).unwrap();
    let x = randn(&[4, 3, 16, 16], &mut Rng::new(31));
    let want = A::of(&Model::new(&g).unwrap().run1(&x).unwrap());
    for (qt, tol) in [(QType::F16, 2e-3), (QType::Q8, 3e-2), (QType::Q4, 0.25)] {
        let gq = g.quantized(qt).unwrap();
        let got = Model::new(&gq).unwrap().run1(&x).unwrap();
        let e = rel_err(&got, &want);
        assert!(e < tol, "{qt:?}: quantized model differs by {e:.3e}");
        let gv = vanilla_core::graph::vn::from_bytes(&vanilla_core::graph::vn::to_bytes(&gq).unwrap()).unwrap();
        assert_eq!(Model::new(&gv).unwrap().run1(&x).unwrap().data(), got.data(), "{qt:?}: .vn round trip");
        assert!(!gv.quant.is_empty(), "{qt:?}: compact weights kept in the file");
    }
}

/// Wrong inputs, broken files and impossible graphs give errors. Each runs under catch_unwind: a panic fails the
/// test the same as a wrong result.
#[test]
fn misuse_gives_errors_not_crashes() {
    use vanilla_core::graph::{onnx, vn, Act, Graph, Node, Op};
    let no_panic = |what: &str, f: &dyn Fn() -> bool| {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        assert!(matches!(r, Ok(true)), "{what}: {}", if r.is_err() { "panicked" } else { "no error" });
    };
    let conv = |ins: &[&str]| Graph {
        inputs: vec![("x".into(), vec![-1, 3, 8, 8])],
        outputs: vec!["y".into()],
        nodes: vec![Node { name: "c".into(), op: Op::Conv { strides: vec![1, 1], pads: vec![1; 4], dilations: vec![1, 1], groups: 1, act: Act::None }, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec!["y".into()] }],
        weights: vec![("w".into(), Tensor::zeros([4, 3, 3, 3])), ("b".into(), Tensor::zeros([4])), ("bad".into(), Tensor::zeros([4, 5, 3, 3]))],
        meta: vec![],
        quant: vec![],
    };
    no_panic("missing weight", &|| Model::new(&conv(&["x", "nope"])).is_err());
    no_panic("weight of the wrong shape for the input", &|| Model::new(&conv(&["x", "bad"])).map(|m| m.run1(&Tensor::zeros([1, 3, 8, 8])).is_err()).unwrap_or(true));
    no_panic("residual without bias", &|| Model::new(&conv(&["x", "w", "", "x"])).is_err());
    let m = Model::new(&conv(&["x", "w", "b"])).unwrap();
    no_panic("input of the wrong channel count", &|| m.run1(&Tensor::zeros([1, 5, 8, 8])).is_err());
    no_panic("input of the wrong rank", &|| m.run1(&Tensor::zeros([3, 8, 8])).is_err());
    no_panic("too many inputs", &|| m.run(&[Tensor::zeros([1, 3, 8, 8]), Tensor::zeros([1])]).is_err());
    no_panic("no inputs", &|| m.run(&[]).is_err());
    let mut pads = conv(&["x", "w", "b"]);
    pads.nodes[0].op = Op::Conv { strides: vec![1, 1], pads: vec![1, 1, 1], dilations: vec![1, 1], groups: 1, act: Act::None };
    no_panic("pads of the wrong length", &|| Model::new(&pads).is_err());
    let mut groups = conv(&["x", "w", "b"]);
    groups.nodes[0].op = Op::Conv { strides: vec![1, 1], pads: vec![1; 4], dilations: vec![1, 1], groups: 2, act: Act::None };
    no_panic("groups not dividing the channels", &|| Model::new(&groups).map(|m| m.run1(&Tensor::zeros([1, 3, 8, 8])).is_err()).unwrap_or(true));
    let mut asym = conv(&["x"]);
    asym.nodes[0].op = Op::AvgPool { kernel: vec![2, 2], strides: vec![2, 2], pads: vec![0, 0, 1, 1], ceil: false, count_include_pad: false };
    no_panic("asymmetric average-pool pads (unsupported)", &|| Model::new(&asym).is_err());
    // files
    let good = vn::to_bytes(&conv(&["x", "w", "b"])).unwrap();
    no_panic("empty .vn", &|| vn::from_bytes(&[]).is_err());
    no_panic("truncated .vn", &|| (1..good.len()).step_by(good.len() / 23 + 1).all(|n| vn::from_bytes(&good[..n]).is_err()));
    let mut flipped = good.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0x40;
    no_panic("corrupted .vn (checksum)", &|| vn::from_bytes(&flipped).is_err());
    no_panic("garbage as ONNX", &|| onnx::import(b"definitely not a protobuf \xff\xff\xff\xff").is_err());
    no_panic("empty ONNX", &|| onnx::import(&[]).map(|g| g.nodes.is_empty()).unwrap_or(true));
    no_panic("garbage tensor file", &|| vanilla_core::tensor::io::parse(b"\x00\x01garbage").is_err());
    no_panic("missing file", &|| vn::load("/nonexistent/vanilla/model.vn").is_err() && vanilla_core::tensor::io::load("/nonexistent/x.bin").is_err());
}
