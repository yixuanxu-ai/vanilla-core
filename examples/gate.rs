//! The bit-identity gate: a speed change must not change a single output bit.
//!
//! ```text
//! cargo run --release --example gate -- check     # compare with bench/gate/golden.txt (exit 1 on any difference)
//! cargo run --release --example gate -- record    # write the hashes of this code (only for a new model or code path)
//! ```
//!
//! For every model in `bench/gate/models.txt` (fixed `.vn` files, checked by their own hash) and every training case, the
//! outputs are hashed for batch 1 and 4, on 1, 2 and 4 threads, for every instruction set this CPU can run (`VANILLA_ISA`):
//! the best one, `avx`, `scalar`. Each instruction set and thread count has its own golden hashes (FMA rounds differently by
//! design, and today some kernels split work by thread count). A machine with an instruction set not recorded yet (a Mac's
//! `neon`, a newer PC's `avx2fma`) reports "no golden hash": record there, on the unchanged code, before changing anything.
//! A model file listed in `models.txt` but missing, or not the recorded file, fails the gate rather than being skipped.
//!
//! `record` also keeps the outputs (in `bench/out/gate/ref/`, not in git), so `check` can say how far a difference goes:
//! values changed, the largest difference and the largest number of ulps.

use std::collections::BTreeMap;
use std::process::Command;
use vanilla_core::autograd::functions as F;
use vanilla_core::graph::{exec::Model, vn};
use vanilla_core::nn::optim::{Adam, Optimizer, Sgd};
use vanilla_core::nn::{self, models, Module};
use vanilla_core::Var;
use vanilla_core::runtime::{parallel, simd};
use vanilla_core::tensor::{io, rng::Rng};
use vanilla_core::Tensor;

const GOLDEN: &str = "bench/gate/golden.txt";
const MODELS: &str = "bench/gate/models.txt";
const REFS: &str = "bench/out/gate/ref";
const THREADS: [usize; 3] = [1, 2, 4];
const BATCHES: [usize; 2] = [1, 4];

/// 128-bit FNV-1a over the exact bytes (two different offset bases; no dependency needed).
fn hash(bytes: &[u8]) -> String {
    let (mut a, mut b) = (0xcbf29ce484222325u64, 0x84222325cbf29ce4u64);
    for &x in bytes {
        a = (a ^ x as u64).wrapping_mul(0x100000001b3);
        b = (b ^ x as u64).wrapping_mul(0x100000001b3).rotate_left(7);
    }
    format!("{a:016x}{b:016x}")
}

fn tensors_hash(ts: &[(String, Tensor)]) -> String {
    let mut bytes = Vec::new();
    for (name, t) in ts {
        bytes.extend(name.as_bytes());
        for d in t.dims() {
            bytes.extend((*d as u64).to_le_bytes());
        }
        for v in t.data() {
            bytes.extend(v.to_bits().to_le_bytes());
        }
    }
    hash(&bytes)
}

fn models() -> Vec<(String, String, String)> {
    let text = std::fs::read_to_string(MODELS).unwrap_or_else(|e| panic!("{MODELS}: {e}"));
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (f[0].to_string(), f[1].to_string(), f.get(2).unwrap_or(&"").to_string())
        })
        .collect()
}

/// One run: this process's instruction set and thread count. Prints `case hash` lines.
fn run_cases(record: bool) {
    let isa = format!("{:?}", simd::isa()).to_lowercase();
    let threads = parallel::num_threads();
    println!("ISA {isa}");
    let dir = format!("{REFS}/{isa}-t{threads}");
    std::fs::create_dir_all(&dir).unwrap();
    // `record` keeps the outputs as the reference; `check` keeps this code's next to them, to explain a difference
    let ext = if record { "vt" } else { "vt.now" };
    let emit = |case: &str, outs: Vec<(String, Tensor)>| {
        io::save(format!("{dir}/{}.{ext}", case.replace('/', "_")), &outs).unwrap();
        println!("{case} {}", tensors_hash(&outs));
    };

    for (name, path, file_hash) in models() {
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => {
                println!("{name} MISSING {path}: {e}");
                continue;
            }
        };
        if !file_hash.is_empty() && hash(&bytes) != file_hash {
            println!("{name} CHANGED {path} is not the file the gate was recorded with");
            continue;
        }
        let g = vn::load(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let model = Model::new(&g).unwrap_or_else(|e| panic!("{path}: {e}"));
        for b in BATCHES {
            let mut rng = Rng::new(0x5eed ^ (b as u64) ^ (name.len() as u64) << 8);
            let xs: Vec<Tensor> = g
                .inputs
                .iter()
                .map(|(_, d)| {
                    let dims: Vec<usize> = d.iter().map(|&v| if v < 0 { b } else { v as usize }).collect();
                    let n: usize = dims.iter().product();
                    Tensor::from_vec((0..n).map(|_| rng.uniform()).collect(), &dims)
                })
                .collect();
            let out = model.run(&xs).unwrap_or_else(|e| panic!("{name}: {e}"));
            let again = model.run(&xs).unwrap();
            let named = |o: Vec<Tensor>| o.into_iter().enumerate().map(|(i, t)| (format!("out{i}"), t)).collect::<Vec<_>>();
            let (a, b2) = (named(out), named(again));
            if tensors_hash(&a) != tensors_hash(&b2) {
                println!("{name}/b{b} NONDETERMINISTIC two runs in one process differ");
            }
            emit(&format!("{name}/b{b}"), a);
        }
    }

    // training: vanilla-core's own layers, autograd and optimizers, a few steps on fixed data
    for (case, steps) in [("train/simple_cnn_sgd", 3), ("train/resnet20_sgd", 2), ("train/simple_cnn_adam", 3)] {
        vanilla_core::tensor::rng::manual_seed(7);
        let model: Box<dyn Module> = if case.contains("resnet20") { Box::new(models::ResNet::cifar(3, 10)) } else { Box::new(models::simple_cnn(3, 10, 8)) };
        model.set_training(true);
        let mut rng = Rng::new(11);
        let x = Tensor::from_vec((0..4 * 3 * 32 * 32).map(|_| rng.normal()).collect(), vec![4usize, 3, 32, 32]);
        let x = if case.contains("simple_cnn") { Tensor::from_vec(x.data()[..4 * 3 * 8 * 8].to_vec(), vec![4usize, 3, 8, 8]) } else { x };
        let targets: Vec<usize> = (0..4).map(|_| rng.below(10)).collect();
        let mut losses = Vec::new();
        let params = nn::parameters(model.as_ref());
        let mut sgd = Sgd::new(params.clone(), 0.05, 0.9, 5e-4, false);
        let mut adam = Adam::new(params, 1e-3);
        for _ in 0..steps {
            let loss = F::cross_entropy(&model.forward(&Var::constant(x.clone())), &targets, 0.0);
            if case.contains("adam") {
                adam.zero_grad();
            } else {
                sgd.zero_grad();
            }
            loss.backward();
            if case.contains("adam") {
                adam.step();
            } else {
                sgd.step();
            }
            losses.push(loss.value());
        }
        let mut outs: Vec<(String, Tensor)> = nn::state_dict(model.as_ref());
        for (i, l) in losses.into_iter().enumerate() {
            outs.push((format!("loss{i}"), l.reshape(&[1])));
        }
        emit(case, outs);
    }
}

/// Where two recorded outputs differ: values changed, the largest |difference|, the largest ulp distance.
fn explain(dir: &str, case: &str) -> String {
    let (Ok(a), Ok(b)) = (io::load(format!("{REFS}/{dir}/{}.vt", case.replace('/', "_"))), io::load(format!("{REFS}/{dir}/{}.vt.now", case.replace('/', "_")))) else {
        return "(no saved outputs to compare: run `record` on the old code first)".into();
    };
    let (mut n, mut total, mut max_abs, mut max_ulp) = (0usize, 0usize, 0f64, 0u32);
    for ((_, x), (_, y)) in a.iter().zip(&b) {
        for (p, q) in x.data().iter().zip(y.data()) {
            total += 1;
            if p.to_bits() != q.to_bits() {
                n += 1;
                max_abs = max_abs.max((*p as f64 - *q as f64).abs());
                let (i, j) = (p.to_bits() as i32, q.to_bits() as i32);
                max_ulp = max_ulp.max((i.wrapping_sub(j)).unsigned_abs());
            }
        }
    }
    format!("{n} of {total} values differ, by up to {max_abs:.3e} ({max_ulp} ulp)")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("check");
    if mode == "hash" {
        for f in &args[2..] {
            println!("{} {f}", hash(&std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"))));
        }
        return;
    }
    if mode == "run" {
        return run_cases(args.iter().any(|a| a == "--record"));
    }
    let record = mode == "record";
    let me = std::env::current_exe().unwrap();
    let mut isas = vec![None, Some("avx"), Some("scalar")];
    if cfg!(target_arch = "aarch64") {
        isas = vec![None, Some("neon"), Some("scalar")];
    }

    let golden_text = std::fs::read_to_string(GOLDEN).unwrap_or_default();
    let mut golden: BTreeMap<String, String> = golden_text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| l.rsplit_once(' ').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let (mut checked, mut new, mut bad, mut seen_isa) = (0, 0, Vec::new(), Vec::new());
    for isa in isas {
        for t in THREADS {
            let mut cmd = Command::new(&me);
            cmd.arg("run").env("VANILLA_NUM_THREADS", t.to_string());
            if record {
                cmd.arg("--record");
            }
            match isa {
                Some(i) => cmd.env("VANILLA_ISA", i),
                None => cmd.env_remove("VANILLA_ISA"),
            };
            let out = cmd.output().expect("run gate");
            if !out.status.success() {
                eprintln!("{}", String::from_utf8_lossy(&out.stderr));
                std::process::exit(2);
            }
            // the child says which instruction set it really used (a forced one may not exist here)
            let stdout = String::from_utf8_lossy(&out.stdout).to_string();
            let isa_name = stdout.lines().next().and_then(|l| l.strip_prefix("ISA ")).unwrap_or("?").to_string();
            let tag = format!("{isa_name}-t{t}");
            if seen_isa.contains(&tag) {
                continue;
            }
            seen_isa.push(tag.clone());
            for line in stdout.lines().skip(1) {
                let (case, h) = line.split_once(' ').unwrap();
                if h.starts_with("MISSING") || h.starts_with("CHANGED") || h.starts_with("NONDETERMINISTIC") {
                    bad.push(format!("{tag} {case}: {h}"));
                    continue;
                }
                let key = format!("{tag} {case}");
                match golden.get(&key) {
                    Some(g) if g == h => checked += 1,
                    Some(_) if record => {
                        golden.insert(key, h.to_string());
                        new += 1;
                    }
                    Some(_) => bad.push(format!("{key}: differs: {}", explain(&tag, case))),
                    None => {
                        if record {
                            golden.insert(key, h.to_string());
                            new += 1;
                        } else {
                            bad.push(format!("{key}: no golden hash (record it on the unchanged code)"));
                        }
                    }
                }
            }
        }
    }
    if record {
        let mut text = String::from("# bit-identity gate: <isa>-t<threads> <case> <hash of every output bit>. Written by `gate record`.\n");
        for (k, v) in &golden {
            text.push_str(&format!("{k} {v}\n"));
        }
        std::fs::write(GOLDEN, text).unwrap();
        println!("recorded {new} new hashes ({checked} unchanged) in {GOLDEN}");
    } else {
        println!("gate: {checked} cases identical, {} not", bad.len());
    }
    for b in &bad {
        println!("  DIFF {b}");
    }
    if !bad.is_empty() && !record {
        std::process::exit(1);
    }
}
