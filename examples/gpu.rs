//! GPU microbenchmarks (internal tooling): JSON lines on stdout, GPU time via CUDA events.

use vanilla_core::kernels::cuda::{sgemm, GpuEpilogue};
use vanilla_core::runtime::cuda::Gpu;

fn main() {
    let gpu = match Gpu::get() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("no GPU: {e}");
            std::process::exit(1);
        }
    };
    eprintln!("device: {} (sm_{}{}, {} SMs)", gpu.name, gpu.compute_capability.0, gpu.compute_capability.1, gpu.sm_count);
    for &(m, n, k) in &[(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096), (64, 3136, 576), (256, 196, 2304), (512, 49, 4608)] {
        let a = gpu.alloc_zeroed(m * k).unwrap();
        let b = gpu.alloc_zeroed(k * n).unwrap();
        let c = gpu.alloc(m * n).unwrap();
        let run = || sgemm(m, n, k, a.ptr, k, b.ptr, n, 0, c.ptr, n, 0, 1, GpuEpilogue::default());
        for _ in 0..3 {
            run().unwrap();
        }
        gpu.synchronize().unwrap();
        let reps = (2e10 / (2.0 * (m * n * k) as f64)).clamp(5.0, 200.0) as usize;
        let mut ts = Vec::new();
        for _ in 0..5 {
            let ms = gpu.time_ms(|| (0..reps).try_for_each(|_| run())).unwrap() as f64 / reps as f64;
            ts.push(ms);
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let ms = ts[2];
        println!("{{\"framework\": \"vanilla-core\", \"workload\": \"sgemm_{m}x{n}x{k}\", \"ms\": {ms:.4}, \"tflops\": {:.3}}}", 2.0 * (m * n * k) as f64 / ms / 1e9);
    }
}
