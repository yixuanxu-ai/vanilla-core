//! Peak memory of training: a few steps of a model of a given size on random data, the process's peak resident
//! memory after them. For finding the largest model a memory budget trains, against other engines measured the same
//! way (bench/train_mem.py).
//!
//! `cargo run --release --example train_mem -- MODEL SIZE BATCH OPT [--fused] [--ckpt] [--steps N] [--threads T]`
//! - MODEL `mlp`: 784 -> SIZE -> SIZE -> SIZE -> 10, ReLU; `wrn`: the CIFAR ResNet-20 with widths times SIZE, 32x32
//! - OPT `sgd` (momentum 0.9), `adam`, `adamw` (weight decay 0.01), `adafactor` (factored as [dim 0, rest]), `lion`
//! - `--fused`: each parameter updated inside backward (gradients freed at once); `--ckpt`: residual blocks
//!   recomputed in backward (wrn); `--phases`: memory kept by forward and peak of backward; `--no-cache`: freed tensor buffers go back to the system at once
//!
//! Prints one JSON line: params, peak RSS in MB, median ms per step, final loss.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use vanilla_core::autograd::{functions as F, Var};
use vanilla_core::nn::layers::{Linear, ReLU, Sequential};
use vanilla_core::nn::models::ResNet;
use vanilla_core::nn::optim::{backward_and_step, Adafactor, Adam, Lion, Optimizer, Sgd};
use vanilla_core::nn::Module;
use vanilla_core::tensor::{rng::Rng, Tensor};

/// Live heap bytes and their peak (the allocator's own overhead and freed-but-kept pages are in RSS, not here).
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Relaxed) + l.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Relaxed) + l.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        LIVE.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p, l, n);
        if !q.is_null() {
            if n >= l.size() {
                let now = LIVE.fetch_add(n - l.size(), Relaxed) + n - l.size();
                PEAK.fetch_max(now, Relaxed);
            } else {
                LIVE.fetch_sub(l.size() - n, Relaxed);
            }
        }
        q
    }
}
#[global_allocator]
static A: Counting = Counting;

fn peak_rss_mb() -> f64 {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let kb: f64 = s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse().ok()).unwrap_or(0.0);
        kb / 1024.0
    }
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
        }
        let mut u = [0i64; 18];
        unsafe { getrusage(0, &mut u) };
        u[4] as f64 / (1024.0 * 1024.0)
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        #[derive(Default)]
        struct Pmc {
            cb: u32,
            page_faults: u32,
            peak_ws: usize,
            ws: usize,
            a: usize,
            b: usize,
            c: usize,
            d: usize,
            pagefile: usize,
            peak_pagefile: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(p: isize, c: *mut Pmc, cb: u32) -> i32;
        }
        let mut c = Pmc { cb: std::mem::size_of::<Pmc>() as u32, ..Default::default() };
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        c.peak_ws as f64 / (1024.0 * 1024.0)
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (model, size, batch, opt) = (a[0].as_str(), a[1].parse::<usize>().unwrap(), a[2].parse::<usize>().unwrap(), a[3].as_str());
    let flag = |f: &str| a.iter().any(|v| v == f);
    let val = |f: &str, d: usize| a.iter().position(|v| v == f).map_or(d, |i| a[i + 1].parse().unwrap());
    let steps = val("--steps", 3);
    if let Some(i) = a.iter().position(|v| v == "--threads") {
        vanilla_core::runtime::parallel::set_num_threads(a[i + 1].parse().unwrap());
    }
    let (fused, ckpt) = (flag("--fused"), flag("--ckpt"));
    if flag("--no-cache") {
        vanilla_core::tensor::memory::set_cache_limit(0);
    }
    let m: Box<dyn Module> = match model {
        "mlp" => Box::new(Sequential::new(vec![Box::new(Linear::new(784, size)), Box::new(ReLU()), Box::new(Linear::new(size, size)), Box::new(ReLU()), Box::new(Linear::new(size, size)), Box::new(ReLU()), Box::new(Linear::new(size, 10))])),
        "wrn" => {
            let r = ResNet::cifar_wide(3, size, 10);
            r.set_checkpoint(ckpt);
            Box::new(r)
        }
        _ => panic!("model: mlp or wrn"),
    };
    let mut ps = Vec::new();
    m.visit_params("", &mut |_, p| ps.push(p.clone()));
    let nparams: usize = ps.iter().map(|p| p.value().numel()).sum();
    let mut o: Box<dyn Optimizer> = match opt {
        "sgd" => Box::new(Sgd::new(ps.clone(), 0.01, 0.9, 0.0, false)),
        "adam" => Box::new(Adam::new(ps.clone(), 1e-3)),
        "adamw" => Box::new(Adam::adamw(ps.clone(), 1e-3, 1e-2)),
        "adafactor" => Box::new(Adafactor::flat(ps.clone(), 1e-2)),
        "lion" => Box::new(Lion::new(ps.clone(), 1e-4, 0.0)),
        _ => panic!("opt: sgd, adam, adamw, adafactor, lion"),
    };
    let mut r = Rng::new(1);
    let x = match model {
        "mlp" => Tensor::randn([batch, 784], &mut r),
        _ => Tensor::randn([batch, 3, 32, 32], &mut r),
    };
    let labels: Vec<usize> = (0..batch).map(|i| (i * 7 + 3) % 10).collect();
    let mut times = Vec::new();
    let mut last = 0.0;
    let at_start = LIVE.load(Relaxed);
    let mut step_peaks = Vec::new();
    for _ in 0..steps {
        PEAK.store(LIVE.load(Relaxed), Relaxed);
        let t = Instant::now();
        let before_fwd = LIVE.load(Relaxed);
        let loss = F::cross_entropy(&m.forward(&Var::constant(x.clone())), &labels, 0.0);
        last = loss.item();
        let saved = LIVE.load(Relaxed) - before_fwd;
        let fwd_peak = PEAK.load(Relaxed) - before_fwd;
        PEAK.store(LIVE.load(Relaxed), Relaxed);
        if flag("--phases") {
            eprintln!("phases: forward keeps {:.1} MiB for backward (forward peak +{:.1} MiB)", saved as f64 / 1048576.0, fwd_peak as f64 / 1048576.0);
        }
        if fused {
            backward_and_step(&loss, o.as_mut());
        } else {
            o.zero_grad();
            loss.backward();
            o.step();
        }
        times.push(t.elapsed().as_secs_f64() * 1e3);
        if flag("--phases") {
            eprintln!("phases: backward + step peak {:.1} MiB above the start of the step", (PEAK.load(Relaxed) - before_fwd) as f64 / 1048576.0);
        }
        step_peaks.push(PEAK.load(Relaxed));
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{{\"framework\": \"vanilla-core\", \"model\": \"{model}\", \"size\": {size}, \"batch\": {batch}, \"opt\": \"{opt}\", \"fused\": {fused}, \"ckpt\": {ckpt}, \"params\": {nparams}, \"peak_mb\": {:.1}, \"heap_peak_mb\": {:.1}, \"model_mb\": {:.1}, \"step_ms\": {:.1}, \"loss\": {last:.4}}}",
        peak_rss_mb(),
        *step_peaks.iter().max().unwrap() as f64 / 1048576.0,
        at_start as f64 / 1048576.0,
        times[times.len() / 2]
    );
}
