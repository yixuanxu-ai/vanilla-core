//! `.vn` model tool (internal: conversion, quality checks and benchmarks).
//!
//! ```text
//! vn convert MODEL.onnx OUT.vn
//! vn to-onnx MODEL.vn OUT.onnx
//! vn quantize MODEL.vn OUT.vn f16|q8|q4|q2|q1 [--calib IMAGES.vt]
//! vn plan    MODEL.(vn|onnx)                      # the fused execution plan
//! vn check   MODEL.(vn|onnx) REF.vt               # accuracy vs float64 PyTorch (bench/zoo.py)
//! vn profile MODEL.(vn|onnx) N,C,H,W [TOP] [--all] [--reps R]  # time per step (VANILLA_NUM_THREADS)
//! vn bench   MODEL.(vn|onnx) N,C,H,W [--threads T] [--min-time S]
//! ```

use std::time::Instant;
use vanilla_core::graph::{exec::Model, onnx, vn, Graph};
use vanilla_core::runtime::parallel;
use vanilla_core::tensor::{io, rng::Rng};
use vanilla_core::Tensor;

fn graph(path: &str) -> Graph {
    let g = if path.ends_with(".onnx") { onnx::load(path) } else { vn::load(path).map_err(|e| e.to_string()) };
    g.unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    })
}

fn model(path: &str) -> Model {
    Model::new(&graph(path)).unwrap_or_else(|e| {
        eprintln!("{path}: {e}");
        std::process::exit(1)
    })
}

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).map(|i| args[i + 1].clone())
}

/// max |a-b| / max |b|, and argmax agreement over rows
fn compare(a: &Tensor, b: &Tensor) -> (f64, f64, usize, usize) {
    let max_abs = a.data().iter().zip(b.data()).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0.0, f64::max);
    let scale = b.data().iter().map(|y| (*y as f64).abs()).fold(0.0, f64::max).max(1e-30);
    let c = *b.dims().last().unwrap();
    let rows = b.numel() / c;
    let am = |t: &Tensor, r: usize| (0..c).max_by(|&i, &j| t.data()[r * c + i].partial_cmp(&t.data()[r * c + j]).unwrap()).unwrap();
    let agree = (0..rows).filter(|&r| am(a, r) == am(b, r)).count();
    (max_abs, max_abs / scale, agree, rows)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(t) = arg(&args, "--threads") {
        parallel::set_num_threads(t.parse().unwrap());
    }
    match args.first().map(String::as_str) {
        Some("convert") => {
            let t0 = Instant::now();
            let g = graph(&args[1]);
            Model::new(&g).unwrap_or_else(|e| {
                eprintln!("{}: imported, but cannot run: {e}", args[1]);
                std::process::exit(1)
            });
            vn::save(&args[2], &g).unwrap();
            let params: usize = g.weights.iter().map(|(_, t)| t.numel()).sum();
            println!("{} -> {}: {} nodes, {} weights ({params} values), {:.1} ms", args[1], args[2], g.nodes.len(), g.weights.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        Some("quantize") => {
            let g = graph(&args[1]);
            let qt = vanilla_core::kernels::quant::QType::parse(&args[3]).unwrap_or_else(|| {
                eprintln!("format must be one of f16 q8 q4 q2 q1");
                std::process::exit(2)
            });
            let t = std::time::Instant::now();
            let q = match args.iter().position(|a| a == "--calib") {
                Some(i) => {
                    let c = io::load(&args[i + 1]).unwrap();
                    let x = c.iter().find(|(k, _)| k == "input").expect("calibration file needs \"input\"").1.clone();
                    vanilla_core::graph::calib::quantize_calibrated(&g, qt, &x, |m| eprintln!("  {m}"))
                }
                None => g.quantized(qt),
            };
            let q = q.unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1)
            });
            vn::save(&args[2], &q).unwrap();
            let (a, b) = (std::fs::metadata(&args[1]).unwrap().len(), std::fs::metadata(&args[2]).unwrap().len());
            println!("{} -> {} ({}): {} weights quantized, {:.1} MB -> {:.1} MB, {:.1} ms", args[1], args[2], qt.name(), q.quant.len(), a as f64 / 1e6, b as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3);
        }
        Some("to-onnx") => {
            let g = graph(&args[1]);
            let b = onnx::export(&g).unwrap_or_else(|e| {
                eprintln!("{}: {e}", args[1]);
                std::process::exit(1)
            });
            std::fs::write(&args[2], &b).unwrap();
            println!("{} -> {}: {} bytes", args[1], args[2], b.len());
        }
        Some("plan") => print!("{}", model(&args[1]).summary()),
        Some("eval") => {
            // accuracy on labelled images, and agreement with PyTorch's logits for them
            let m = model(&args[1]);
            let data = io::load(&args[2]).unwrap();
            let refr = io::load(&args[3]).unwrap();
            let get = |r: &[(String, Tensor)], n: &str| r.iter().find(|(k, _)| k == n).unwrap().1.clone();
            let (x, labels, tl) = (get(&data, "input"), get(&data, "label"), get(&refr, "logits"));
            let (n, per) = (x.dim(0), x.numel() / x.dim(0));
            let classes = tl.dim(1);
            let argmax = |r: &[f32]| r.iter().enumerate().fold(0, |b, (i, &v)| if v > r[b] { i } else { b });
            let (mut correct, mut agree, mut top5, mut worst) = (0, 0, 0, 0.0f64);
            let bs = 50;
            for b0 in (0..n).step_by(bs) {
                let b1 = (b0 + bs).min(n);
                let mut d = x.dims().to_vec();
                d[0] = b1 - b0;
                let xb = Tensor::from_vec(x.data()[b0 * per..b1 * per].to_vec(), d);
                let y = m.run1(&xb).unwrap();
                for i in 0..b1 - b0 {
                    let (v, t) = (&y.data()[i * classes..(i + 1) * classes], &tl.data()[(b0 + i) * classes..(b0 + i + 1) * classes]);
                    let (pv, pt) = (argmax(v), argmax(t));
                    correct += (pv == labels.data()[b0 + i] as usize) as usize;
                    agree += (pv == pt) as usize;
                    let mut idx: Vec<usize> = (0..classes).collect();
                    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
                    top5 += idx[..5].contains(&pt) as usize;
                    let scale = t.iter().fold(0.0f64, |a, &q| a.max(q.abs() as f64));
                    worst = worst.max(v.iter().zip(t).fold(0.0f64, |a, (&p, &q)| a.max((p - q).abs() as f64)) / scale);
                }
            }
            println!(r#"{{"model": {:?}, "images": {n}, "top1": {:.2}, "top1_agree_torch": {:.2}, "torch_top1_in_top5": {:.2}, "max_rel_logit_err": {worst:.3e}}}"#, args[1], 100.0 * correct as f64 / n as f64, 100.0 * agree as f64 / n as f64, 100.0 * top5 as f64 / n as f64);
        }
        Some("check") => {
            let m = model(&args[1]);
            let r = io::load(&args[2]).unwrap();
            let get = |n: &str| r.iter().find(|(k, _)| k == n).unwrap().1.clone();
            let (x, t32, t64) = (get("input"), get("torch32"), get("torch64"));
            let y = m.run1(&x).unwrap();
            let (va, vr, vag, rows) = compare(&y, &t64);
            let (ta, tr, tag, _) = compare(&t32, &t64);
            let (xa, _, xag, _) = compare(&y, &t32);
            println!(
                r#"{{"model": {:?}, "vanilla_max_abs_err": {va:.3e}, "vanilla_rel_err": {vr:.3e}, "torch32_max_abs_err": {ta:.3e}, "torch32_rel_err": {tr:.3e}, "vanilla_vs_torch32": {xa:.3e}, "top1_agree_vanilla": "{vag}/{rows}", "top1_agree_torch32": "{tag}/{rows}", "top1_vanilla_vs_torch32": "{xag}/{rows}"}}"#,
                args[1]
            );
        }
        Some("profile") => {
            // per-op-kind totals over several runs
            let m = model(&args[1]);
            let dims: Vec<usize> = args[2].split(',').map(|d| d.parse().unwrap()).collect();
            let x = Tensor::randn(dims, &mut Rng::new(0));
            for _ in 0..2 {
                m.run1(&x).unwrap();
            }
            let reps = args.iter().position(|a| a == "--reps").map(|i| args[i + 1].parse().unwrap()).unwrap_or(5);
            let mut per_step: Vec<(String, String, f64)> = Vec::new();
            for r in 0..reps {
                let (_, p) = m.run_profiled(std::slice::from_ref(&x)).unwrap();
                if r == 0 {
                    per_step = p;
                } else {
                    for (a, b) in per_step.iter_mut().zip(p) {
                        a.2 += b.2;
                    }
                }
            }
            let total: f64 = per_step.iter().map(|s| s.2).sum::<f64>() / reps as f64;
            let mut kinds: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
            for (_, d, t) in &per_step {
                let k = d.split(['[', ' ']).next().unwrap().to_string();
                let e = kinds.entry(k).or_default();
                e.0 += t / reps as f64;
                e.1 += 1;
            }
            let mut kv: Vec<_> = kinds.into_iter().collect();
            kv.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            println!("total {total:.2} ms per run");
            for (k, (t, n)) in kv {
                println!("  {k:<16} {t:8.2} ms  {:5.1}%  ({n} steps)", 100.0 * t / total);
            }
            if args.iter().any(|a| a == "--all") {
                // every step in order, tab-separated, for bench/profile_vs_ort.py
                for (n, d, t) in &per_step {
                    println!("STEP\t{n}\t{:.4}\t{d}", t / reps as f64);
                }
                return;
            }
            let mut steps: Vec<_> = per_step.iter().map(|(n, d, t)| (n, d, t / reps as f64)).collect();
            steps.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
            println!("slowest steps:");
            for (n, d, t) in steps.iter().take(args.get(3).and_then(|s| s.parse().ok()).unwrap_or(12)) {
                println!("  {t:8.3} ms  {n:<40} {d}");
            }
        }
        Some("bench") => {
            let m = model(&args[1]);
            let dims: Vec<usize> = args[2].split(',').map(|d| d.parse().unwrap()).collect();
            let min_time: f64 = arg(&args, "--min-time").map(|s| s.parse().unwrap()).unwrap_or(1.0);
            let x = Tensor::randn(dims.clone(), &mut Rng::new(0));
            for _ in 0..3 {
                m.run1(&x).unwrap();
            }
            let mut ts = Vec::new();
            let t0 = Instant::now();
            while ts.len() < 5 || t0.elapsed().as_secs_f64() < min_time {
                let t = Instant::now();
                m.run1(&x).unwrap();
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(r#"{{"framework": "vanilla-core", "model": {:?}, "shape": {:?}, "threads": {}, "median_ms": {:.4}, "min_ms": {:.4}, "iters": {}}}"#, args[1], args[2], parallel::num_threads(), ts[ts.len() / 2], ts[0], ts.len());
        }
        _ => {
            eprintln!("usage: vn convert|plan|check|bench ... (see examples/vn.rs)");
            std::process::exit(2);
        }
    }
}
