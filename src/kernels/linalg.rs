//! Matrix products: `matmul` (2-d and batched) and fused `linear`.

use crate::kernels::gemm::{gemm, Act, ASrc, BSrc, Epilogue, Mat};
use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::tensor::Tensor;

/// `a[.., m, k] @ b[.., k, n]` (batched over leading dims of `a`; `b` may be 2-d and shared).
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    matmul_t(a, b, false, false)
}

/// Matmul with optional transposition of the last two axes of either operand.
pub fn matmul_t(a: &Tensor, b: &Tensor, ta: bool, tb: bool) -> Tensor {
    assert!(a.ndim() >= 2 && b.ndim() >= 2, "matmul needs >= 2-d operands");
    let (ar, ac) = (a.dim(-2), a.dim(-1));
    let (br, bc) = (b.dim(-2), b.dim(-1));
    let (m, k) = if ta { (ac, ar) } else { (ar, ac) };
    let (k2, n) = if tb { (bc, br) } else { (br, bc) };
    assert_eq!(k, k2, "matmul inner dims differ: {:?} x {:?}", a.dims(), b.dims());
    let batch_a: usize = a.dims()[..a.ndim() - 2].iter().product();
    let batch_b: usize = b.dims()[..b.ndim() - 2].iter().product();
    assert!(batch_b == 1 || batch_b == batch_a, "unsupported batch broadcast");
    let mut od = a.dims()[..a.ndim() - 2].to_vec();
    od.push(m);
    od.push(n);
    let mut out = Tensor::empty(od);
    let op = out.data_mut().as_mut_ptr();
    for bi in 0..batch_a {
        let ap = unsafe { a.as_ptr().add(bi * ar * ac) };
        let bp = unsafe { b.as_ptr().add(if batch_b == 1 { 0 } else { bi * br * bc }) };
        let am = if ta { Mat::new(ap, 1, ac) } else { Mat::rowmajor(ap, ac) };
        let bm = if tb { Mat::new(bp, 1, bc) } else { Mat::rowmajor(bp, bc) };
        gemm(m, n, k, ASrc::Mat(am), BSrc::Mat(bm), Mat::rowmajor(unsafe { op.add(bi * m * n) }, n), false, Epilogue::none());
    }
    out
}

/// Rows up to which [`linear`] runs as matrix-vector products instead of a packed GEMM.
pub const GEMV_MAX_ROWS: usize = 4;

crate::multiversion! {
    /// `dot(a, b)` with 32 independent partial sums (vectorises to 4 accumulators of 8 lanes,
    /// enough to hide add latency without FMA), summed pairwise.
    fn dot32(a: &[f32], b: &[f32]) -> f32 {
        let k = a.len().min(b.len());
        let mut acc = [0.0f32; 32];
        let (ac, bc) = (a[..k].chunks_exact(32), b[..k].chunks_exact(32));
        let (ar, br) = (ac.remainder(), bc.remainder());
        for (x, y) in ac.zip(bc) {
            for i in 0..32 {
                acc[i] += x[i] * y[i];
            }
        }
        for (i, (x, y)) in ar.iter().zip(br).enumerate() {
            acc[i] += x * y;
        }
        let mut w = 16;
        while w > 0 {
            for i in 0..w {
                acc[i] += acc[i + w];
            }
            w /= 2;
        }
        acc[0]
    }
}

/// `y[r][o] = act(dot(x[r], w[o]) + b[o])` for a few rows: weight-bandwidth bound, so each
/// weight row is read once (and reused from cache for every input row).
fn gemv_rows(x: &[f32], rows: usize, k: usize, w: &[f32], b: Option<&[f32]>, act: Act, y: &mut [f32], n: usize) {
    let yp = SyncPtr(y.as_mut_ptr());
    // ~64 KiB of weights per task
    let per = (16384 / k.max(1)).clamp(1, 256);
    parallel_for(n.div_ceil(per), |t| {
        let (o0, o1) = (t * per, ((t + 1) * per).min(n));
        for o in o0..o1 {
            let wr = &w[o * k..(o + 1) * k];
            let bias = b.map_or(0.0, |b| b[o]);
            for r in 0..rows {
                let v = act.apply(dot32(&x[r * k..(r + 1) * k], wr) + bias);
                // SAFETY: each task writes its own columns o0..o1.
                unsafe { *yp.get().add(r * n + o) = v };
            }
        }
    });
}

/// `y = act(x @ w^T + b)` with `x: [N, in]`, `w: [out, in]` (PyTorch layout).
pub fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>, act: Act) -> Tensor {
    if act == Act::None {
        if let Some(y) = crate::kernels::cuda_train::linear(x, w, b) {
            return y;
        }
    }
    let inf = w.dim(1);
    let outf = w.dim(0);
    assert_eq!(x.dim(-1), inf, "linear: input features {} != weight {}", x.dim(-1), inf);
    let n = x.numel() / inf;
    let mut od = x.dims().to_vec();
    *od.last_mut().unwrap() = outf;
    let mut y = Tensor::empty(od);
    if n <= GEMV_MAX_ROWS {
        gemv_rows(x.data(), n, inf, w.data(), b.map(|b| b.data()), act, y.data_mut(), outf);
        return y;
    }
    let epi = Epilogue { bias: b.map(|b| b.data()), bias_per_row: false, residual: None, act };
    gemm(n, outf, inf, ASrc::Mat(Mat::rowmajor(x.as_ptr(), inf)), BSrc::Mat(Mat::new(w.as_ptr(), 1, inf)), Mat::rowmajor(y.data_mut().as_mut_ptr(), outf), false, epi);
    y
}

/// Gradients of `linear` (without activation): returns (dx, dw, db) as requested.
pub fn linear_backward(x: &Tensor, w: &Tensor, dy: &Tensor, need_dx: bool, need_dw: bool, need_db: bool) -> (Option<Tensor>, Option<Tensor>, Option<Tensor>) {
    if let Some(g) = crate::kernels::cuda_train::linear_backward(x, w, dy, need_dx, need_dw, need_db) {
        return g;
    }
    let (outf, inf) = (w.dim(0), w.dim(1));
    let n = x.numel() / inf;
    let dx = need_dx.then(|| {
        // dx[N, in] = dy[N, out] @ w[out, in]
        let mut dx = Tensor::empty(x.shape());
        gemm(n, inf, outf, ASrc::Mat(Mat::rowmajor(dy.as_ptr(), outf)), BSrc::Mat(Mat::rowmajor(w.as_ptr(), inf)), Mat::rowmajor(dx.data_mut().as_mut_ptr(), inf), false, Epilogue::none());
        dx
    });
    let dw = need_dw.then(|| {
        // dw[out, in] = dy^T[out, N] @ x[N, in]
        let mut dw = Tensor::empty(w.shape());
        gemm(outf, inf, n, ASrc::Mat(Mat::new(dy.as_ptr(), 1, outf)), BSrc::Mat(Mat::rowmajor(x.as_ptr(), inf)), Mat::rowmajor(dw.data_mut().as_mut_ptr(), inf), false, Epilogue::none());
        dw
    });
    let db = need_db.then(|| crate::kernels::reduce::sum_to_shape(&dy.reshape(&[n, outf]), &crate::Shape::new(&[outf])));
    (dx, dw, db)
}

#[cfg(test)]
mod tests {
    #[test]
    fn gemv_rows_match_gemm() {
        use crate::tensor::{rng::Rng, Tensor};
        let mut r = Rng::new(4);
        for (rows, inf, outf) in [(1, 9216, 37), (3, 31, 70), (4, 1, 5), (2, 100, 1)] {
            let x = Tensor::randn([rows, inf], &mut r);
            let w = Tensor::randn([outf, inf], &mut r);
            let b = Tensor::randn([outf], &mut r);
            let got = super::linear(&x, &w, Some(&b), super::Act::Relu);
            // reference in f64
            for i in 0..rows {
                for o in 0..outf {
                    let s: f64 = (0..inf).map(|k| x.data()[i * inf + k] as f64 * w.data()[o * inf + k] as f64).sum::<f64>() + b.data()[o] as f64;
                    let g = got.data()[i * outf + o] as f64;
                    assert!((g - s.max(0.0)).abs() <= 1e-4 * (1.0 + s.abs()), "{rows}x{inf}x{outf}: {g} vs {s}");
                }
            }
        }
    }
    use super::*;
    use crate::tensor::rng::Rng;
    #[test]
    fn linear_and_matmul() {
        let mut rng = Rng::new(4);
        let x = Tensor::randn([5, 7], &mut rng);
        let w = Tensor::randn([3, 7], &mut rng);
        let b = Tensor::randn([3], &mut rng);
        let y = linear(&x, &w, Some(&b), Act::None);
        let y2 = crate::kernels::elementwise::add(&matmul(&x, &w.t()), &b);
        assert!(y.allclose(&y2, 1e-5, 1e-5));
        let dy = Tensor::randn([5, 3], &mut rng);
        let (dx, dw, db) = linear_backward(&x, &w, &dy, true, true, true);
        assert!(dx.unwrap().allclose(&matmul(&dy, &w), 1e-5, 1e-5));
        assert!(dw.unwrap().allclose(&matmul_t(&dy, &x, true, false), 1e-5, 1e-5));
        let db = db.unwrap();
        for j in 0..3 {
            let s: f32 = (0..5).map(|i| dy.data()[i * 3 + j]).sum();
            assert!((db.data()[j] - s).abs() < 1e-5);
        }
        // batched
        let a = Tensor::randn([4, 2, 3], &mut rng);
        let bb = Tensor::randn([4, 3, 5], &mut rng);
        let c = matmul(&a, &bb);
        assert_eq!(c.dims(), &[4, 2, 5]);
    }
}
