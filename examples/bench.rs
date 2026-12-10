//! vanilla-core benchmark runner. Prints one JSON object per workload.
//!
//! ```sh
//! cargo run --release --example bench -- --threads 6 [--workloads bench/workloads.txt] [--min-time 1.0] [--filter conv]
//! ```
//! Methodology (identical in bench/run_py.py): warm up for >= 0.25 s (at least 2 calls),
//! then time individual calls until >= `min-time` seconds and >= 5 calls (max 500);
//! report the median and the minimum.

use std::time::Instant;
use vanilla_core::autograd::functions as F;
use vanilla_core::nn::{self, Module};
use vanilla_core::kernels::{self, conv::ConvParams, conv::PackedConvWeights, pool::PoolParams};
use vanilla_core::nn::optim::{Optimizer, Sgd};
use vanilla_core::tensor::rng::Rng;
use vanilla_core::{runtime::parallel, Tensor, Var};

fn dims(s: &str) -> Vec<usize> {
    s.split(',').map(|x| x.parse().unwrap()).collect()
}

fn time(min_time: f64, mut f: impl FnMut()) -> (f64, f64, usize) {
    let t0 = Instant::now();
    let mut warm = 0;
    while warm < 2 || t0.elapsed().as_secs_f64() < 0.25 {
        f();
        warm += 1;
    }
    let mut v = Vec::new();
    let start = Instant::now();
    while (v.len() < 5 || start.elapsed().as_secs_f64() < min_time) && v.len() < 500 {
        let t = Instant::now();
        f();
        v.push(t.elapsed().as_secs_f64() * 1e3);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (v[v.len() / 2], v[0], v.len())
}

fn model(name: &str) -> (Box<dyn Module>, usize) {
    match name {
        "resnet18" => (Box::new(nn::models::ResNet::resnet18(1000)), 224),
        "resnet20" => (Box::new(nn::models::ResNet::cifar(3, 10)), 32),
        "simplecnn" => (Box::new(nn::models::simple_cnn(3, 10, 32)), 32),
        _ => panic!("unknown model {name}"),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let threads: usize = arg("--threads").map(|s| s.parse().unwrap()).unwrap_or_else(parallel::physical_cores);
    let path = arg("--workloads").unwrap_or_else(|| "bench/workloads.txt".into());
    let min_time: f64 = arg("--min-time").map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let filter = arg("--filter");
    parallel::set_num_threads(threads);
    let isa = format!("{:?}", vanilla_core::runtime::simd::isa());
    let mut rng = Rng::new(42);
    vanilla_core::tensor::rng::manual_seed(42);

    for line in std::fs::read_to_string(&path).expect("workloads file").lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let (kind, name) = (f[0], f[1]);
        let full = match kind {
            "infer" => format!("infer_{name}_b{}", f[2]),
            "train" => format!("train_{name}_b{}", f[2]),
            _ => name.to_string(),
        };
        if let Some(fl) = &filter {
            if !full.contains(fl.as_str()) {
                continue;
            }
        }
        let (med, min, n) = match kind {
            "gemm" => {
                let (m, nn_, k) = (f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap());
                let a = Tensor::randn([m, k], &mut rng);
                let b = Tensor::randn([k, nn_], &mut rng);
                let mut c = vec![0.0f32; m * nn_];
                time(min_time, || vanilla_core::kernels::gemm::sgemm(false, false, m, nn_, k, a.data(), b.data(), &mut c, false))
            }
            "conv" | "convtr" => {
                let (xd, wd) = (dims(f[2]), dims(f[3]));
                let (s, p, g) = (f[4].parse().unwrap(), f[5].parse().unwrap(), f[6].parse().unwrap());
                let prm = ConvParams::uniform(xd.len() - 2, s, p, 1, g);
                let x = Tensor::randn(xd.clone(), &mut rng);
                let w = Tensor::randn(wd.clone(), &mut rng);
                let b = Tensor::randn([wd[0]], &mut rng);
                if kind == "conv" {
                    // inference: weights are constants, so pack them once (as ORT/TF graphs do)
                    let pw = PackedConvWeights::new(&w, g);
                    time(min_time, || {
                        std::hint::black_box(kernels::conv::conv_forward_fused(&x, &w, Some(&b), None, &prm, vanilla_core::kernels::gemm::Act::None, Some(&pw)));
                    })
                } else {
                    let xv = Var::param(x.clone());
                    let wv = Var::param(w.clone());
                    let bv = Var::param(b.clone());
                    let y0 = kernels::conv::conv_forward(&x, &w, Some(&b), &prm);
                    let dy = Tensor::randn(y0.dims().to_vec(), &mut rng);
                    time(min_time, || {
                        let y = F::conv(&xv, &wv, Some(&bv), prm);
                        y.backward_with(dy.clone());
                        xv.zero_grad();
                        wv.zero_grad();
                        bv.zero_grad();
                    })
                }
            }
            "pool" => {
                let xd = dims(f[2]);
                let p = PoolParams::uniform(xd.len() - 2, f[3].parse().unwrap(), f[4].parse().unwrap(), f[5].parse().unwrap());
                let x = Tensor::randn(xd, &mut rng);
                time(min_time, || {
                    std::hint::black_box(kernels::pool::max_pool_forward(&x, &p, false));
                })
            }
            "infer" => {
                let batch: usize = f[2].parse().unwrap();
                let (m, hw) = model(name);
                m.prepare_inference();
                let x = Tensor::randn([batch, 3, hw, hw], &mut rng);
                time(min_time, || {
                    std::hint::black_box(m.infer(&x));
                })
            }
            "train" => {
                let batch: usize = f[2].parse().unwrap();
                let (m, hw) = model(name);
                m.set_training(true);
                let x = Var::constant(Tensor::randn([batch, 3, hw, hw], &mut rng));
                let classes = if name == "resnet18" { 1000 } else { 10 };
                let t: Vec<usize> = (0..batch).map(|_| rng.below(classes)).collect();
                let mut opt = Sgd::new(nn::parameters(m.as_ref()), 0.01, 0.9, 5e-4, false);
                time(min_time, || {
                    let loss = F::cross_entropy(&m.forward(&x), &t, 0.0);
                    opt.zero_grad();
                    loss.backward();
                    opt.step();
                })
            }
            _ => panic!("unknown kind {kind}"),
        };
        println!(r#"{{"framework": "vanilla-core", "workload": "{full}", "threads": {threads}, "median_ms": {med:.4}, "min_ms": {min:.4}, "iters": {n}, "isa": "{isa}", "version": "{}"}}"#, env!("CARGO_PKG_VERSION"));
    }
}
