//! Calibrated quantization (GPTQ, Frantar et al. 2022, arXiv 2210.17323).
//!
//! Plain rounding minimises the error of each weight on its own. GPTQ minimises the error of
//! the layer's *output* on real inputs, `||W X - Q X||²`, given `H = X Xᵀ` from calibration
//! data: weights are quantized one input column at a time and the rounding error of each
//! column is pushed onto the columns not yet quantized, weighted by the inverse Hessian. The
//! block layout and file format are unchanged; only which levels get picked differs.

use super::quant::{block_header, encode_with, nearest, QTensor, QType, BLOCK};
use crate::runtime::parallel::{parallel_for, SyncPtr};

#[cfg(test)] // f64 reference for the blocked f32 path
/// `sum a[i] * b[i]` with 8 independent partial sums (vectorises without FMA).
#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc = [0.0f64; 8];
    let (ac, bc) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let (ar, br) = (ac.remainder(), bc.remainder());
    for (x, y) in ac.zip(bc) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + (acc[2] + acc[6]) + (acc[3] + acc[7]);
    for (x, y) in ar.iter().zip(br) {
        s += x * y;
    }
    s
}

#[cfg(test)] // f64 reference for the blocked f32 path
/// In-place lower Cholesky factor of the `n x n` row-major `a` (upper part left as is).
/// `false` if `a` is not positive definite. Column by column; the rows below the diagonal
/// of a column are independent and run in parallel.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    let ap = SyncPtr(a.as_mut_ptr());
    for j in 0..n {
        // SAFETY: row j (cols < j) is final; only this thread touches a[j][j] now.
        let djj = unsafe {
            let rj = std::slice::from_raw_parts(ap.get().add(j * n), j);
            *ap.get().add(j * n + j) - dot(rj, rj)
        };
        if djj <= 0.0 || !djj.is_finite() {
            return false;
        }
        let d = djj.sqrt();
        // SAFETY: as above.
        unsafe { *ap.get().add(j * n + j) = d };
        let rest = n - j - 1;
        if rest == 0 {
            break;
        }
        let per = (32768 / (j + 1)).clamp(1, rest);
        parallel_for(rest.div_ceil(per), |t| {
            let (r0, r1) = (j + 1 + t * per, (j + 1 + (t + 1) * per).min(n));
            // SAFETY: row j's first j+1 entries are final and read-only here; each task
            // writes entry (i, j) of its own rows i.
            unsafe {
                let rj = std::slice::from_raw_parts(ap.get().add(j * n), j);
                for i in r0..r1 {
                    let ri = std::slice::from_raw_parts(ap.get().add(i * n), j);
                    let v = (*ap.get().add(i * n + j) - dot(ri, rj)) / d;
                    *ap.get().add(i * n + j) = v;
                }
            }
        });
    }
    true
}

#[cfg(test)] // f64 reference for the blocked f32 path
/// `U` (upper, row-major) with `Uᵀ U = H⁻¹`, from the lower Cholesky factor `L` of `H`.
fn inverse_hessian_factor(l: &[f64], n: usize) -> Vec<f64> {
    // Linv: inverse of L (lower), stored transposed so its columns are contiguous rows
    let mut lit = vec![0.0f64; n * n]; // lit[c * n + r] = Linv[r][c]
    let lp = SyncPtr(lit.as_mut_ptr());
    parallel_for(n, |c| {
        // SAFETY: each task writes its own row of `lit`.
        let col = unsafe { std::slice::from_raw_parts_mut(lp.get().add(c * n), n) };
        col[c] = 1.0 / l[c * n + c];
        for r in c + 1..n {
            let s = -dot(&l[r * n + c..r * n + r], &col[c..r]);
            col[r] = s / l[r * n + r];
        }
    });
    // H⁻¹ = Linvᵀ Linv: (a, b) = sum over r >= max(a, b) of Linv[r][a] Linv[r][b]
    let mut hinv = vec![0.0f64; n * n];
    let hp = SyncPtr(hinv.as_mut_ptr());
    parallel_for(n, |a| {
        for b in 0..=a {
            let s = dot(&lit[a * n + a..(a + 1) * n], &lit[b * n + a..(b + 1) * n]);
            // SAFETY: entries (a, b) and (b, a) with b <= a belong to task a only.
            unsafe {
                *hp.get().add(a * n + b) = s;
                *hp.get().add(b * n + a) = s;
            }
        }
    });
    let ok = cholesky(&mut hinv, n);
    debug_assert!(ok);
    // U = L2ᵀ
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            u[j * n + i] = hinv[i * n + j];
        }
    }
    u
}

const NB: usize = 64;

/// Blocked (left-looking) lower Cholesky of the `n x n` row-major f32 `a`, in place: the
/// bulk of the work is matrix products. `false` if `a` is not positive definite.
fn cholesky_blocked(a: &mut [f32], n: usize) -> bool {
    for j0 in (0..n).step_by(NB) {
        let j1 = (j0 + NB).min(n);
        let nb = j1 - j0;
        if j0 > 0 {
            // A[j0.., j0..j1] -= L[j0.., ..j0] · L[j0..j1, ..j0]ᵀ
            let m = n - j0;
            let mut p = vec![0.0f32; m * j0];
            for (r, row) in p.chunks_exact_mut(j0).enumerate() {
                row.copy_from_slice(&a[(j0 + r) * n..(j0 + r) * n + j0]);
            }
            let mut c = vec![0.0f32; m * nb];
            crate::kernels::gemm::sgemm(false, true, m, nb, j0, &p, &p[..nb * j0], &mut c, false);
            for r in 0..m {
                for (x, d) in a[(j0 + r) * n + j0..(j0 + r) * n + j1].iter_mut().zip(&c[r * nb..(r + 1) * nb]) {
                    *x -= d;
                }
            }
        }
        // factor the diagonal block, then solve the panel below it (rows are independent)
        for c in j0..j1 {
            let mut d = a[c * n + c] as f64;
            for t in j0..c {
                d -= (a[c * n + t] as f64).powi(2);
            }
            if d <= 0.0 || !d.is_finite() {
                return false;
            }
            a[c * n + c] = d.sqrt() as f32;
            for i in c + 1..j1 {
                let mut v = a[i * n + c] as f64;
                for t in j0..c {
                    v -= a[i * n + t] as f64 * a[c * n + t] as f64;
                }
                a[i * n + c] = (v / a[c * n + c] as f64) as f32;
            }
        }
        let ap = SyncPtr(a.as_mut_ptr());
        let rest = n - j1;
        parallel_for(rest.div_ceil(64), |t| {
            for i in j1 + t * 64..(j1 + (t + 1) * 64).min(n) {
                for c in j0..j1 {
                    // SAFETY: row i belongs to this task; rows j0..j1 are final.
                    unsafe {
                        let mut v = *ap.get().add(i * n + c) as f64;
                        for t2 in j0..c {
                            v -= *ap.get().add(i * n + t2) as f64 * *ap.get().add(c * n + t2) as f64;
                        }
                        *ap.get().add(i * n + c) = (v / *ap.get().add(c * n + c) as f64) as f32;
                    }
                }
            }
        });
    }
    true
}

/// Inverse of the upper-triangular `n x n` row-major `r`, by blocked back substitution.
fn upper_inverse(r: &[f32], n: usize) -> Vec<f32> {
    let mut x = vec![0.0f32; n * n];
    let blocks: Vec<usize> = (0..n).step_by(NB).collect();
    for &i0 in blocks.iter().rev() {
        let i1 = (i0 + NB).min(n);
        let nb = i1 - i0;
        let w = n - i0; // columns i0.. of this block row can be nonzero
        // rhs = I[i0..i1, i0..] - R[i0..i1, i1..] · X[i1.., i0..]
        let mut rhs = vec![0.0f32; nb * w];
        for k in 0..nb {
            rhs[k * w + k] = 1.0;
        }
        let rest = n - i1;
        if rest > 0 {
            let mut ra = vec![0.0f32; nb * rest];
            for k in 0..nb {
                ra[k * rest..(k + 1) * rest].copy_from_slice(&r[(i0 + k) * n + i1..(i0 + k + 1) * n]);
            }
            let mut xb = vec![0.0f32; rest * w];
            for k in 0..rest {
                xb[k * w..(k + 1) * w].copy_from_slice(&x[(i1 + k) * n + i0..(i1 + k + 1) * n]);
            }
            let mut t = vec![0.0f32; nb * w];
            crate::kernels::gemm::sgemm(false, false, nb, w, rest, &ra, &xb, &mut t, false);
            for (a, b) in rhs.iter_mut().zip(&t) {
                *a -= b;
            }
        }
        // R[i0..i1, i0..i1] · X[i0..i1, i0..] = rhs, bottom row first
        for k in (0..nb).rev() {
            let row = i0 + k;
            for c in 0..w {
                let mut v = rhs[k * w + c] as f64;
                for k2 in k + 1..nb {
                    v -= r[row * n + i0 + k2] as f64 * x[(i0 + k2) * n + i0 + c] as f64;
                }
                x[row * n + i0 + c] = (v / r[row * n + row] as f64) as f32;
            }
        }
    }
    x
}

/// `U` (upper, row-major) with `Uᵀ U = H⁻¹` from a positive definite `H`, or `None`.
/// With `J` the order reversal, `J H J = L Lᵀ` gives `H = R Rᵀ` for the upper `R = J L J`,
/// so `H⁻¹ = R⁻ᵀ R⁻¹` and `U = R⁻¹`: one factorization and one triangular inverse.
fn inverse_hessian_factor_f32(h: &[f64], n: usize, damp: f64) -> Option<Vec<f32>> {
    let mut hj = vec![0.0f32; n * n];
    for a in 0..n {
        for b in 0..n {
            hj[a * n + b] = (h[(n - 1 - a) * n + (n - 1 - b)] + if a == b { damp } else { 0.0 }) as f32;
        }
    }
    if !cholesky_blocked(&mut hj, n) {
        return None;
    }
    let mut r = vec![0.0f32; n * n];
    for a in 0..n {
        for b in a..n {
            r[a * n + b] = hj[(n - 1 - a) * n + (n - 1 - b)];
        }
    }
    let u = upper_inverse(&r, n);
    u.iter().all(|v| v.is_finite()).then_some(u)
}

/// Quantize the `rows x k` row-major `w` to `qt` minimising the output error on inputs with
/// second moment `h` (`k x k`, row-major; consumed). Returns rows in the [`QTensor`] layout.
pub fn gptq_rows(w: &[f32], rows: usize, k: usize, h: &mut [f64], qt: QType) -> Vec<u8> {
    assert_eq!(w.len(), rows * k);
    assert_eq!(h.len(), k * k);
    let mut w: Vec<f32> = w.to_vec();
    // inputs that never fire carry no information: their weights cannot matter
    for i in 0..k {
        if h[i * k + i] == 0.0 {
            h[i * k + i] = 1.0;
            for r in 0..rows {
                w[r * k + i] = 0.0;
            }
        }
    }
    let mean_diag = (0..k).map(|i| h[i * k + i]).sum::<f64>() / k as f64;
    let mut damp = 0.01 * mean_diag;
    let uf = loop {
        if let Some(u) = inverse_hessian_factor_f32(h, k, damp) {
            break u;
        }
        damp *= 10.0;
    };
    let rb = QTensor::row_bytes(qt, k);
    let mut out = vec![0u8; rows * rb];
    let nblk = k.div_ceil(BLOCK);
    // Lazy batches (GPTQ's "block" trick): inside a 32-column block, columns are quantized
    // one by one with the error fed only to the block's own columns; the accumulated error
    // then updates every later column at once with one matrix product.
    let mut w: Vec<f32> = w;
    let mut err = vec![0.0f32; rows * BLOCK];
    for b in 0..nblk {
        let (i0, i1) = (b * BLOCK, ((b + 1) * BLOCK).min(k));
        let width = i1 - i0;
        let (wp, op, ep) = (SyncPtr(w.as_mut_ptr()), SyncPtr(out.as_mut_ptr()), SyncPtr(err.as_mut_ptr()));
        let uf = &uf;
        parallel_for(rows.div_ceil(16), |t| {
            for r in t * 16..((t + 1) * 16).min(rows) {
                // SAFETY: each task owns rows r of `w`, `out` and `err`.
                let (wr, orow, er) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(wp.get().add(r * k + i0), width),
                        std::slice::from_raw_parts_mut(op.get().add(r * rb + b * qt.block_bytes()), qt.block_bytes()),
                        std::slice::from_raw_parts_mut(ep.get().add(r * BLOCK), BLOCK),
                    )
                };
                let hdr = block_header(qt, wr);
                let mut vals = [0.0f32; BLOCK];
                er.fill(0.0);
                for c in 0..width {
                    let i = i0 + c;
                    let q = nearest(qt, &hdr, wr[c]);
                    vals[c] = q;
                    let e = (wr[c] - q) / uf[i * k + i];
                    er[c] = e;
                    for c2 in c + 1..width {
                        wr[c2] -= e * uf[i * k + i0 + c2];
                    }
                }
                encode_with(qt, &hdr, &vals, orow);
            }
        });
        let rest = k - i1;
        if rest > 0 {
            // W[:, i1..] -= Err[:, ..width] · U[i0..i1, i1..]
            let mut ublk = vec![0.0f32; width * rest];
            for c in 0..width {
                ublk[c * rest..(c + 1) * rest].copy_from_slice(&uf[(i0 + c) * k + i1..(i0 + c + 1) * k]);
            }
            let mut e2 = vec![0.0f32; rows * width];
            for r in 0..rows {
                e2[r * width..(r + 1) * width].copy_from_slice(&err[r * BLOCK..r * BLOCK + width]);
            }
            let mut upd = vec![0.0f32; rows * rest];
            crate::kernels::gemm::sgemm(false, false, rows, rest, width, &e2, &ublk, &mut upd, false);
            for r in 0..rows {
                for (a, d) in w[r * k + i1..(r + 1) * k].iter_mut().zip(&upd[r * rest..(r + 1) * rest]) {
                    *a -= d;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;
    use crate::Tensor;

    /// On correlated inputs, GPTQ's output error is well below plain rounding's (and the
    /// result decodes through the ordinary format).
    #[test]
    fn beats_rounding_on_output_error() {
        let mut rng = Rng::new(11);
        let (rows, k, n) = (24, 96, 400);
        // correlated inputs: x = A z
        let a = Tensor::randn([k, 16], &mut rng);
        let z = Tensor::randn([n, 16], &mut rng);
        let mut x = vec![0.0f32; n * k];
        for p in 0..n {
            for i in 0..k {
                x[p * k + i] = (0..16).map(|j| a.data()[i * 16 + j] * z.data()[p * 16 + j]).sum::<f32>() + 0.05 * (i as f32 * 0.37 + p as f32).sin();
            }
        }
        let w = Tensor::randn([rows, k], &mut rng);
        let mut h = vec![0.0f64; k * k];
        for p in 0..n {
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += x[p * k + i] as f64 * x[p * k + j] as f64;
                }
            }
        }
        let out_err = |q: &Tensor| -> f64 {
            let mut e = 0.0;
            for p in 0..n {
                for r in 0..rows {
                    let d: f64 = (0..k).map(|i| (w.data()[r * k + i] - q.data()[r * k + i]) as f64 * x[p * k + i] as f64).sum();
                    e += d * d;
                }
            }
            e
        };
        for qt in [QType::Q8, QType::Q4, QType::Q2, QType::Q1] {
            let plain = QTensor::quantize(&w, qt).dequantize();
            let bytes = gptq_rows(w.data(), rows, k, &mut h.clone(), qt);
            let g = QTensor::from_bytes(qt, vec![rows, k], bytes).unwrap().dequantize();
            let (ep, eg) = (out_err(&plain), out_err(&g));
            assert!(eg < 0.7 * ep, "{qt:?}: gptq {eg:.3e} vs rounding {ep:.3e}");
        }
    }

    #[test]
    fn blocked_factor_matches() {
        for n in [5, 64, 150] {
            let mut rng = Rng::new(n as u64);
            let m = Tensor::randn([n, n], &mut rng);
            let mut h = vec![0.0f64; n * n];
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] = (0..n).map(|k| m.data()[i * n + k] as f64 * m.data()[j * n + k] as f64).sum::<f64>() / n as f64 + if i == j { 0.5 } else { 0.0 };
                }
            }
            let u = inverse_hessian_factor_f32(&h, n, 0.0).unwrap();
            for a in 0..n {
                for b in 0..a {
                    assert_eq!(u[a * n + b], 0.0, "upper triangular");
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let v: f64 = (0..n).map(|c| (0..n).map(|k| u[k * n + i] as f64 * u[k * n + c] as f64).sum::<f64>() * h[c * n + j]).sum();
                    assert!((v - (i == j) as u8 as f64).abs() < 2e-3, "n={n} {i},{j}: {v}");
                }
            }
        }
    }

    #[test]
    fn cholesky_inverse_factor() {
        let n = 7;
        let mut rng = Rng::new(2);
        let m = Tensor::randn([n, n], &mut rng);
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = (0..n).map(|k| m.data()[i * n + k] as f64 * m.data()[j * n + k] as f64).sum::<f64>() + if i == j { 0.5 } else { 0.0 };
            }
        }
        let mut l = h.clone();
        assert!(cholesky(&mut l, n));
        let u = inverse_hessian_factor(&l, n);
        // (Uᵀ U) H = I
        for i in 0..n {
            for j in 0..n {
                let v: f64 = (0..n).map(|c| (0..n).map(|k| u[k * n + i] * u[k * n + c]).sum::<f64>() * h[c * n + j]).sum();
                assert!((v - (i == j) as u8 as f64).abs() < 1e-8, "{i},{j}: {v}");
            }
        }
    }
}
