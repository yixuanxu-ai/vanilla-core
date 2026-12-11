//! Batch-1 linear layer speed for every weight format (memory-bound GEMV).
//!
//!     cargo run --release --example qbench [threads]
use vanilla_core::kernels::gemm::Act;
use vanilla_core::kernels::linalg::linear;
use vanilla_core::kernels::quant::{linear_q, QTensor, QType};
use vanilla_core::runtime::parallel;
use vanilla_core::{tensor::rng::Rng, Tensor};

fn best(f: &dyn Fn()) -> f64 {
    f();
    let mut b = f64::MAX;
    for _ in 0..15 {
        let t = std::time::Instant::now();
        f();
        b = b.min(t.elapsed().as_secs_f64());
    }
    b
}

fn main() {
    let threads: usize = std::env::args().nth(1).map_or(1, |s| s.parse().unwrap());
    parallel::set_num_threads(threads);
    let mut r = Rng::new(0);
    println!("threads={threads}");
    for (k, n) in [(4096, 4096), (9216, 4096), (25088, 4096), (4096, 11008)] {
        let w = Tensor::randn([n, k], &mut r);
        let x = Tensor::randn([1, k], &mut r);
        let t32 = best(&|| {
            linear(&x, &w, None, Act::None);
        });
        print!("[{n} x {k}] f32 {:6.2} ms {:5.1} GB/s", t32 * 1e3, (n * k * 4) as f64 / t32 / 1e9);
        for qt in QType::ALL {
            let q = QTensor::quantize(&w, qt);
            let t = best(&|| {
                linear_q(&x, &q, None, Act::None);
            });
            print!(" | {} {:5.2} ms ({:.2}x)", qt.name(), t * 1e3, t32 / t);
        }
        println!();
    }
}
