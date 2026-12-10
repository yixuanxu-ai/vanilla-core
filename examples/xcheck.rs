//! Cross-check vanilla-core against PyTorch reference results produced by `bench/xcheck.py`.
//!
//! ```sh
//! python bench/xcheck.py bench/out/xcheck
//! cargo run --release --example xcheck -- bench/out/xcheck
//! ```
//! Metric: `max|ours - torch| / max|torch|` (normalised max error) per tensor; tensors whose
//! reference is identically ~0 are checked with an absolute bound instead.

use std::collections::HashMap;
use vanilla_core::autograd::functions as F;
use vanilla_core::nn::{self, Module};
use vanilla_core::kernels::{self, conv::ConvParams, pool::PoolParams};
use vanilla_core::nn::optim::{Optimizer, Sgd};
use vanilla_core::{tensor::io, Tensor, Var};

struct Report {
    worst: f64,
    fails: usize,
    /// (ours vs f64, torch vs f64) per gradient tensor with an f64 reference.
    acc: Vec<(String, f64, f64)>,
}

fn rel(a: &Tensor, b: &Tensor) -> f64 {
    let s = b.data().iter().fold(0.0f64, |m, v| m.max(v.abs() as f64)).max(1e-30);
    a.data().iter().zip(b.data()).fold(0.0f64, |m, (x, y)| m.max((x - y).abs() as f64)) / s
}

impl Report {
    fn cmp(&mut self, case: &str, what: &str, ours: &Tensor, theirs: &Tensor, tol: f64) {
        assert_eq!(ours.dims(), theirs.dims(), "{case}/{what}: shape mismatch");
        let tmax = theirs.data().iter().fold(0.0f64, |m, v| m.max(v.abs() as f64));
        let abs = ours.data().iter().zip(theirs.data()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs() as f64));
        if tmax < 1e-6 {
            // The true value is exactly zero (e.g. a conv bias feeding train-mode BN): both
            // frameworks only produce rounding noise, so check the absolute size of the noise.
            let ok = abs < 1e-6;
            if !ok {
                self.fails += 1;
            }
            println!("{:<4} {case:<18} {what:<32} true value 0, abs.max.err = {abs:.2e}", if ok { "ok" } else { "FAIL" });
            return;
        }
        let err = abs / tmax;
        let ok = err <= tol;
        if !ok {
            self.fails += 1;
        }
        self.worst = self.worst.max(err);
        println!("{:<4} {case:<18} {what:<32} rel.max.err = {err:.2e}", if ok { "ok" } else { "FAIL" });
    }
}

fn load(dir: &str, name: &str) -> HashMap<String, Tensor> {
    io::load(format!("{dir}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}")).into_iter().collect()
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| "bench/out/xcheck".into());
    let mut files: Vec<String> = std::fs::read_dir(&dir).expect("run bench/xcheck.py first").filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n.ends_with(".vt")).collect();
    files.sort();
    let mut r = Report { worst: 0.0, fails: 0, acc: Vec::new() };
    for f in &files {
        let t = load(&dir, f);
        let case = f.trim_end_matches(".vt");
        if f.starts_with("conv_") {
            let c = t["cfg"].data().to_vec();
            let nd = c[0] as usize;
            let p = ConvParams::uniform(nd, c[1] as usize, c[2] as usize, c[3] as usize, c[4] as usize);
            let y = kernels::conv::conv_forward(&t["x"], &t["w"], Some(&t["b"]), &p);
            r.cmp(case, "forward", &y, &t["y"], 2e-6);
            let g = kernels::conv::conv_backward(&t["x"], &t["w"], &t["dy"], &p, true, true, true);
            r.cmp(case, "grad input", g.dx.as_ref().unwrap(), &t["dx"], 2e-6);
            r.cmp(case, "grad weight", g.dw.as_ref().unwrap(), &t["dw"], 2e-6);
            r.cmp(case, "grad bias", g.db.as_ref().unwrap(), &t["db"], 2e-6);
        } else if f.starts_with("pool_") {
            let c = t["cfg"].data().to_vec();
            let mut p = PoolParams::uniform(c[1] as usize, c[2] as usize, c[3] as usize, c[4] as usize);
            p.ceil_mode = c[5] != 0.0;
            let x = &t["x"];
            let (y, dx) = if c[0] == 0.0 {
                let (y, idx) = kernels::pool::max_pool_forward(x, &p, true);
                let dx = kernels::pool::max_pool_backward(x.dims(), idx.as_ref().unwrap(), &t["dy"]);
                (y, dx)
            } else {
                (kernels::pool::avg_pool_forward(x, &p), kernels::pool::avg_pool_backward(x.dims(), &p, &t["dy"]))
            };
            r.cmp(case, "forward", &y, &t["y"], 1e-6);
            r.cmp(case, "grad input", &dx, &t["dx"], 1e-6);
        } else if f.starts_with("train_") {
            let model: Box<dyn Module> = if case.contains("resnet20") { Box::new(nn::models::ResNet::cifar(3, 10)) } else { Box::new(nn::models::simple_cnn(3, 10, 8)) };
            let sd: Vec<(String, Tensor)> = t.iter().filter(|(k, _)| !k.contains('.') || (!k.starts_with("grad.") && !k.starts_with("after."))).map(|(k, v)| (k.clone(), v.clone())).collect();
            let missing = nn::load_state_dict(model.as_ref(), &sd);
            assert!(missing.is_empty(), "missing weights: {missing:?}");
            model.set_training(true);
            let targets: Vec<usize> = t["targets"].data().iter().map(|v| *v as usize).collect();
            let logits = model.forward(&Var::constant(t["x"].clone()));
            r.cmp(case, "logits", &logits.value(), &t["logits"], 1e-5);
            let loss = F::cross_entropy(&logits, &targets, 0.0);
            r.cmp(case, "loss", &loss.value().reshape(&[1]), &t["loss"], 1e-6);
            let mut opt = Sgd::new(nn::parameters(model.as_ref()), 0.1, 0.9, 5e-4, false);
            opt.zero_grad();
            loss.backward();
            let mut grads = Vec::new();
            model.visit_params("", &mut |n, p| grads.push((n.to_string(), p.grad().expect("missing grad"))));
            for (n, g) in &grads {
                let theirs = &t[&format!("grad.{n}")];
                match t.get(&format!("ref64.grad.{n}")) {
                    // With an exact reference, the requirement is: at least as accurate as PyTorch
                    // (within 2x), or agreeing with PyTorch to 1e-4.
                    Some(r64) if r64.data().iter().any(|v| v.abs() > 1e-6) => {
                        let (eo, et) = (rel(g, r64), rel(theirs, r64));
                        r.acc.push((format!("{case}/{n}"), eo, et));
                        let tol = (2.0 * et).max(1e-4);
                        r.cmp(case, &format!("grad {n} (vs f64)"), g, r64, tol);
                    }
                    _ => r.cmp(case, &format!("grad {n}"), g, theirs, 1e-4),
                }
            }
            opt.step();
            // Post-step parameters inherit any gradient differences, so they are only checked
            // when the gradients themselves agree with PyTorch.
            let grads_agree = grads.iter().all(|(n, g)| rel(g, &t[&format!("grad.{n}")]) < 1e-4);
            for (n, v) in nn::state_dict(model.as_ref()) {
                if grads_agree || n.contains("running_") {
                    r.cmp(case, &format!("after {n}"), &v, &t[&format!("after.{n}")], 2e-5);
                }
            }
        } else if f.starts_with("infer_") {
            let model: Box<dyn Module> = if case.contains("resnet18") { Box::new(nn::models::ResNet::resnet18(1000)) } else { Box::new(nn::models::ResNet::cifar(3, 10)) };
            let sd: Vec<(String, Tensor)> = t.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            assert!(nn::load_state_dict(model.as_ref(), &sd).is_empty());
            model.set_training(false);
            let plain = vanilla_core::no_grad(|| model.forward(&Var::constant(t["x"].clone())).value());
            r.cmp(case, "logits (eval graph)", &plain, &t["logits"], 1e-5);
            model.prepare_inference();
            let fused = model.infer(&t["x"]);
            r.cmp(case, "logits (fused BN/act)", &fused, &t["logits"], 1e-5);
        }
    }
    if !r.acc.is_empty() {
        let n = r.acc.len();
        let better = r.acc.iter().filter(|(_, o, t)| o <= t).count();
        let geo = |i: usize| (r.acc.iter().map(|a| if i == 0 { a.1 } else { a.2 }.max(1e-12).ln()).sum::<f64>() / n as f64).exp();
        let worst = |i: usize| r.acc.iter().map(|a| if i == 0 { a.1 } else { a.2 }).fold(0.0, f64::max);
        println!("\naccuracy vs float64 ground truth over {n} gradient tensors:");
        println!("  vanilla-core: geo-mean err {:.2e}, worst {:.2e}", geo(0), worst(0));
        println!("  pytorch     : geo-mean err {:.2e}, worst {:.2e}", geo(1), worst(1));
        println!("  vanilla-core at least as accurate on {better}/{n} tensors");
    }
    println!("\n{} checks failed, worst normalised error {:.2e}", r.fails, r.worst);
    if r.fails > 0 {
        std::process::exit(1);
    }
}
