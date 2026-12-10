//! GPU microbenchmarks (internal tooling): JSON lines on stdout, GPU time via CUDA events.

use vanilla_core::kernels::cuda::{sgemm, GpuEpilogue};
use vanilla_core::nn::{models, Module};
use vanilla_core::runtime::cuda::Gpu;
use vanilla_core::{tensor::rng::Rng, Tensor};

/// Median wall time of `f` in ms (each call ends with the result on the host).
fn wall_ms(mut f: impl FnMut()) -> f64 {
    for _ in 0..5 {
        f();
    }
    let t0 = std::time::Instant::now();
    f();
    let one = t0.elapsed().as_secs_f64();
    let reps = ((0.5 / one.max(1e-6)) as usize).clamp(5, 300);
    let mut ts: Vec<f64> = (0..reps)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[reps / 2]
}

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
    // Whole-model inference, host tensor in -> host logits out (upload + compute + download).
    let mut rng = Rng::new(0);
    for (name, batch, spatial) in [("resnet18", 1, 224), ("resnet18", 8, 224), ("resnet20", 1, 32), ("resnet20", 64, 32), ("simplecnn", 64, 32)] {
        let x = Tensor::randn([batch, 3, spatial, spatial], &mut rng);
        let ms = match name {
            "simplecnn" => {
                let m = models::simple_cnn(3, 10, 32);
                m.set_training(false);
                m.prepare_inference();
                let (c, g) = (m.infer(&x), m.infer_cuda(&x).unwrap());
                eprintln!("{name} b{batch}: max |gpu - cpu| = {:.2e}", g.max_abs_diff(&c));
                wall_ms(|| {
                    m.infer_cuda(&x).unwrap();
                })
            }
            _ => {
                let m = if name == "resnet18" { models::ResNet::resnet18(1000) } else { models::ResNet::cifar(3, 10) };
                m.set_training(false);
                m.prepare_inference();
                let (c, g) = (m.infer(&x), m.infer_cuda(&x).unwrap());
                eprintln!("{name} b{batch}: max |gpu - cpu| = {:.2e}", g.max_abs_diff(&c));
                wall_ms(|| {
                    m.infer_cuda(&x).unwrap();
                })
            }
        };
        println!("{{\"framework\": \"vanilla-core\", \"workload\": \"infer_{name}_b{batch}\", \"ms\": {ms:.4}}}");
    }
}
