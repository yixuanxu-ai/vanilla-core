use vanilla_core::gemm::sgemm;
use std::time::Instant;
fn main() {
    for &n in &[256usize, 512, 1024] {
        let a = vec![1.0f32; n * n]; let b = vec![0.5f32; n * n]; let mut c = vec![0.0f32; n * n];
        sgemm(false, false, n, n, n, &a, &b, &mut c, false);
        let iters = (2_000_000_000 / (2 * n * n * n)).max(3);
        let t = Instant::now();
        for _ in 0..iters { sgemm(false, false, n, n, n, &a, &b, &mut c, false); }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        println!("n={n}: {:.2} ms  {:.1} GFLOP/s  threads={}", dt * 1e3, 2.0 * (n * n * n) as f64 / dt / 1e9, vanilla_core::parallel::num_threads());
    }
}
