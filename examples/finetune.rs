//! Fine-tuning benchmark, vanilla side: pretrained ResNet-18 -> 10 Imagenette classes.
//! Data and initial weights come from `python bench/finetune.py prep`; training mirrors
//! `bench/finetune.py run` exactly (data order, init, SGD momentum 0.9, lr 0.01, wd 1e-4).
//!
//!     cargo run --release --example finetune -- OUT_DIR [threads] [batch] [epochs] [cpu|cuda]
use std::time::Instant;
use vanilla_core::autograd::{functions as F, no_grad};
use vanilla_core::nn::models::ResNet;
use vanilla_core::nn::optim::{Optimizer, Sgd};
use vanilla_core::nn::{self, Module};
use vanilla_core::tensor::io;
use vanilla_core::{runtime::parallel, Tensor, Var};

fn slice(x: &Tensor, a: usize, b: usize) -> Tensor {
    let per = x.numel() / x.dim(0);
    let mut d = x.dims().to_vec();
    d[0] = b - a;
    Tensor::from_vec(x.data()[a * per..b * per].to_vec(), d)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = &a[0];
    let threads: usize = a.get(1).map_or(1, |s| s.parse().unwrap());
    let batch: usize = a.get(2).map_or(16, |s| s.parse().unwrap());
    let epochs: usize = a.get(3).map_or(1, |s| s.parse().unwrap());
    let cuda = a.get(4).is_some_and(|d| d == "cuda");
    parallel::set_num_threads(threads);
    let get = |f: &str| io::load(format!("{dir}/{f}")).unwrap();
    let (tr, va, init) = (get("train.vt"), get("val.vt"), get("init.vt"));
    let find = |v: &[(String, Tensor)], n: &str| v.iter().find(|(k, _)| k == n).unwrap_or_else(|| panic!("missing {n}")).1.clone();

    let m = ResNet::resnet18(10);
    let mut loaded = 0;
    m.visit_params("", &mut |n, p| {
        let t = find(&init, n);
        assert_eq!(t.dims(), p.value().dims(), "{n}");
        p.set_value(t);
        loaded += 1;
    });
    m.visit_buffers("", &mut |n, b| {
        *b.lock().unwrap() = find(&init, n);
        loaded += 1;
    });
    assert_eq!(loaded, init.len(), "every pretrained tensor must be used");

    if cuda {
        nn::to_device(&m, vanilla_core::tensor::device::Device::Cuda);
    }
    let (x, y) = (find(&tr, "input"), find(&tr, "label"));
    let labels: Vec<usize> = y.data().iter().map(|&v| v as usize).collect();
    let mut opt = Sgd::new(nn::parameters(&m), 0.01, 0.9, 1e-4, false);
    m.set_training(true);
    let mut steps = Vec::new();
    let mut last = 0.0;
    let mut losses = Vec::new();
    for _ in 0..epochs {
        let mut i = 0;
        while i + batch <= x.dim(0) {
            let t = Instant::now();
            let xb = Var::constant(slice(&x, i, i + batch));
            let loss = F::cross_entropy(&m.forward(&xb), &labels[i..i + batch], 0.0);
            opt.zero_grad();
            loss.backward();
            opt.step();
            let queued = t.elapsed().as_secs_f64();
            last = loss.item();
            if std::env::var_os("VANILLA_STEP_SPLIT").is_some() {
                eprintln!("step: queued {:.1} ms, done {:.1} ms", queued * 1e3, t.elapsed().as_secs_f64() * 1e3);
            }
            losses.push(format!("{last:.4}"));
            steps.push(t.elapsed().as_secs_f64());
            i += batch;
        }
    }
    m.set_training(false);
    let (vx, vy) = (find(&va, "input"), find(&va, "label"));
    let mut correct = 0;
    no_grad(|| {
        for b0 in (0..vx.dim(0)).step_by(50) {
            let b1 = (b0 + 50).min(vx.dim(0));
            let out = m.forward(&Var::constant(slice(&vx, b0, b1))).value();
            for r in 0..b1 - b0 {
                let row = &out.data()[r * 10..(r + 1) * 10];
                let p = row.iter().enumerate().fold(0, |b, (j, &v)| if v > row[b] { j } else { b });
                correct += (p == vy.data()[b0 + r] as usize) as usize;
            }
        }
    });
    let mut s = steps[1..].to_vec();
    s.sort_by(f64::total_cmp);
    println!(
        r#"{{"framework": "vanilla-core", "device": "{}", "threads": {threads}, "batch": {batch}, "steps": {}, "median_step_ms": {:.2}, "final_loss": {last:.4}, "val_top1": {:.2}, "losses": [{}]}}"#,
        if cuda { "cuda" } else { "cpu" },
        steps.len(),
        s[s.len() / 2] * 1e3,
        100.0 * correct as f64 / vx.dim(0) as f64,
        losses.join(", ")
    );
}
