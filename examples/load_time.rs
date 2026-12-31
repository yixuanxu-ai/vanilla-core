//! Where the time goes from a `.vn` file to a result: read the file, parse and check it, prepare the model for
//! this machine (weight packing, layout choice), the first run, a warm run. Prints one JSON line per model.
//!
//! `cargo run --release --example load_time -- MODEL.vn... [--batch N] [--threads T]`
use std::time::Instant;
use vanilla_core::graph::{exec::Model, vn};
use vanilla_core::tensor::{rng::Rng, Tensor};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let val = |f: &str, d: usize| a.iter().position(|v| v == f).map_or(d, |i| a[i + 1].parse().unwrap());
    let batch = val("--batch", 1);
    if let Some(i) = a.iter().position(|v| v == "--threads") {
        vanilla_core::runtime::parallel::set_num_threads(a[i + 1].parse().unwrap());
    }
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    for path in a.iter().filter(|p| p.ends_with(".vn")) {
        let mb = std::fs::metadata(path).unwrap().len() as f64 / 1e6;
        // vn::load reads the weights from the file straight into their tensors: reading is part of parsing
        let t_read = 0.0;
        let t = Instant::now();
        let g = vn::load(path).unwrap();
        let t_parse = ms(t);
        let t = Instant::now();
        let go = vanilla_core::graph::opt::optimize(&g).unwrap();
        let t_opt = ms(t);
        drop(go);
        let t = Instant::now();
        let m = Model::new(&g).unwrap();
        let t_prep = ms(t);
        let dims: Vec<usize> = g.inputs[0].1.iter().enumerate().map(|(i, &d)| if d < 0 { if i == 0 { batch } else { 1 } } else { d as usize }).collect();
        let x = Tensor::randn(dims, &mut Rng::new(1));
        let t = Instant::now();
        m.run1(&x).unwrap();
        let t_first = ms(t);
        let mut warm = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            m.run1(&x).unwrap();
            warm.push(ms(t));
        }
        warm.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy();
        // peak resident memory so far (Linux; 0 elsewhere): run one model per process to read it per model
        let peak_mb = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok())).unwrap_or(0.0) / 1024.0;
        println!(
            "{{\"model\": \"{name}\", \"mb\": {:.1}, \"read_ms\": {t_read:.1}, \"parse_ms\": {t_parse:.1}, \"optimize_ms\": {t_opt:.1}, \"prepare_ms\": {t_prep:.1}, \"first_run_ms\": {t_first:.1}, \"warm_ms\": {:.1}, \"peak_mb\": {peak_mb:.0}}}",
            mb * 1e6 / 1048576.0,
            warm[2]
        );
    }
}
