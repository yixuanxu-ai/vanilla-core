//! Normalisation: BatchNorm (any rank, channel axis 1), LayerNorm (trailing dims),
//! GroupNorm. Statistics use shifted moments accumulated in f64, which avoids the
//! catastrophic cancellation of the textbook `E[x²] - E[x]²` while staying single-pass.

use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::tensor::Tensor;

/// Saved state from a training-mode normalisation, needed by backward.
#[derive(Clone)]
pub struct NormStats {
    pub mean: Tensor,
    pub invstd: Tensor,
}

/// Biased mean / variance over a set of planes `(n, c)` for each channel.
fn channel_stats(x: &[f32], n: usize, c: usize, plane: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mean = vec![0.0f64; c];
    let mut var = vec![0.0f64; c];
    let mp = SyncPtr(mean.as_mut_ptr());
    let vp = SyncPtr(var.as_mut_ptr());
    parallel_for(c, |ch| {
        let k = x[ch * plane]; // shift: any sample of the channel
        let (mut s, mut q) = (0.0f64, 0.0f64);
        for b in 0..n {
            let (a, d) = crate::kernels::reduce::shifted_moments(&x[(b * c + ch) * plane..][..plane], k);
            s += a;
            q += d;
        }
        let m = (n * plane) as f64;
        let mu_s = s / m;
        unsafe {
            *mp.get().add(ch) = k as f64 + mu_s;
            *vp.get().add(ch) = (q / m - mu_s * mu_s).max(0.0);
        }
    });
    (mean, var)
}

crate::multiversion! {
    fn affine_plane(x: &[f32], y: &mut [f32], scale: f32, shift: f32, relu: bool) {
        if relu {
            for (o, v) in y.iter_mut().zip(x) {
                *o = (*v * scale + shift).max(0.0);
            }
        } else {
            for (o, v) in y.iter_mut().zip(x) {
                *o = *v * scale + shift;
            }
        }
    }
}

/// Apply `y = x*scale[c] + shift[c]` (optionally fused ReLU) over `[N, C, ...]`.
pub fn channel_affine(x: &Tensor, scale: &[f32], shift: &[f32], relu: bool) -> Tensor {
    if let Some(y) = crate::kernels::cuda_train::channel_affine(x, scale, shift, relu) {
        return y;
    }
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let mut y = Tensor::empty(x.shape());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    parallel_for(n * c, |i| {
        let ch = i % c;
        let out = unsafe { std::slice::from_raw_parts_mut(yp.get().add(i * plane), plane) };
        affine_plane(&xd[i * plane..(i + 1) * plane], out, scale[ch], shift[ch], relu);
    });
    y
}

/// Training-mode batch norm. Updates `running_mean/var` (momentum as in PyTorch,
/// unbiased running variance) when given.
#[allow(clippy::too_many_arguments)]
pub fn batch_norm_train(x: &Tensor, gamma: Option<&Tensor>, beta: Option<&Tensor>, eps: f32, momentum: f32, mut running: Option<(&mut Tensor, &mut Tensor)>, relu: bool) -> (Tensor, NormStats) {
    if x.is_cuda() {
        let r = running.as_mut().map(|(a, b)| (&mut **a, &mut **b));
        if let Some(out) = crate::kernels::cuda_train::batch_norm_train(x, gamma, beta, eps, momentum, r, relu) {
            return out;
        }
    }
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let (mean, var) = channel_stats(x.data(), n, c, plane);
    let invstd: Vec<f64> = var.iter().map(|v| 1.0 / (v + eps as f64).sqrt()).collect();
    let g = gamma.map(|g| g.data());
    let b = beta.map(|b| b.data());
    let scale: Vec<f32> = (0..c).map(|i| (invstd[i] * g.map(|g| g[i] as f64).unwrap_or(1.0)) as f32).collect();
    let shift: Vec<f32> = (0..c).map(|i| (b.map(|b| b[i] as f64).unwrap_or(0.0) - mean[i] * scale[i] as f64) as f32).collect();
    let y = channel_affine(x, &scale, &shift, relu);
    if let Some((rm, rv)) = running {
        let m = (n * plane) as f64;
        let unbias = if m > 1.0 { m / (m - 1.0) } else { 1.0 };
        let (rmd, rvd) = (rm.data_mut(), rv.data_mut());
        for i in 0..c {
            rmd[i] = ((1.0 - momentum as f64) * rmd[i] as f64 + momentum as f64 * mean[i]) as f32;
            rvd[i] = ((1.0 - momentum as f64) * rvd[i] as f64 + momentum as f64 * var[i] * unbias) as f32;
        }
    }
    let stats = NormStats {
        mean: Tensor::from_vec(mean.iter().map(|v| *v as f32).collect(), [c]),
        invstd: Tensor::from_vec(invstd.iter().map(|v| *v as f32).collect(), [c]),
    };
    (y, stats)
}

/// Inference-mode batch norm (`relu` fuses an activation).
pub fn batch_norm_eval(x: &Tensor, gamma: Option<&Tensor>, beta: Option<&Tensor>, rmean: &Tensor, rvar: &Tensor, eps: f32, relu: bool) -> Tensor {
    let c = x.dim(1);
    let (scale, shift) = bn_fold(gamma, beta, rmean, rvar, eps, c);
    channel_affine(x, &scale, &shift, relu)
}

/// Fold BN into per-channel `(scale, shift)` (computed in f64).
pub fn bn_fold(gamma: Option<&Tensor>, beta: Option<&Tensor>, rmean: &Tensor, rvar: &Tensor, eps: f32, c: usize) -> (Vec<f32>, Vec<f32>) {
    let (rm, rv) = (rmean.data(), rvar.data());
    let mut scale = vec![0.0f32; c];
    let mut shift = vec![0.0f32; c];
    for i in 0..c {
        let inv = 1.0 / (rv[i] as f64 + eps as f64).sqrt();
        let s = inv * gamma.map(|g| g.data()[i] as f64).unwrap_or(1.0);
        scale[i] = s as f32;
        shift[i] = (beta.map(|b| b.data()[i] as f64).unwrap_or(0.0) - rm[i] as f64 * s) as f32;
    }
    (scale, shift)
}

/// Backward of training-mode batch norm. If `relu_out` is given, the forward fused a ReLU
/// and `relu_out` is its output (used to mask `dy`).
pub fn batch_norm_backward(x: &Tensor, dy: &Tensor, gamma: Option<&Tensor>, stats: &NormStats, relu_out: Option<&Tensor>, need_dx: bool) -> (Option<Tensor>, Tensor, Tensor) {
    if let Some(out) = crate::kernels::cuda_train::batch_norm_backward(x, dy, gamma, stats, relu_out, need_dx) {
        return out;
    }
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let (xd, gd) = (x.data(), dy.data());
    let ro = relu_out.map(|r| r.data());
    let (md, id) = (stats.mean.data(), stats.invstd.data());
    let mut dgamma = Tensor::empty([c]);
    let mut dbeta = Tensor::empty([c]);
    let dgp = SyncPtr(dgamma.data_mut().as_mut_ptr());
    let dbp = SyncPtr(dbeta.data_mut().as_mut_ptr());
    // pass 1: sum(dy), sum(dy * xhat) per channel
    parallel_for(c, |ch| {
        let (mu, inv) = (md[ch], id[ch]);
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for b in 0..n {
            let off = (b * c + ch) * plane;
            let (xs, gs) = (&xd[off..off + plane], &gd[off..off + plane]);
            let (a, d) = match ro {
                Some(r) => dot_sums_masked(xs, gs, &r[off..off + plane], mu),
                None => dot_sums(xs, gs, mu),
            };
            s1 += a as f64;
            s2 += d as f64;
        }
        unsafe {
            *dbp.get().add(ch) = s1 as f32;
            *dgp.get().add(ch) = (s2 * inv as f64) as f32;
        }
    });
    let dx = need_dx.then(|| {
        let mut dx = Tensor::empty(x.shape());
        let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
        let m = (n * plane) as f32;
        let (dgd, dbd) = (dgamma.data(), dbeta.data());
        parallel_for(n * c, |i| {
            let ch = i % c;
            let g = gamma.map(|g| g.data()[ch]).unwrap_or(1.0);
            let (mu, inv) = (md[ch], id[ch]);
            let k = g * inv;
            let mean_dy = dbd[ch] / m;
            let mean_dyx = dgd[ch] / m; // = sum(dy*xhat)/m
            let off = i * plane;
            let out = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(off), plane) };
            bn_dx_plane(&xd[off..off + plane], &gd[off..off + plane], ro.map(|r| &r[off..off + plane]), out, mu, inv, k, mean_dy, mean_dyx);
        });
        dx
    });
    (dx, dgamma, dbeta)
}

crate::multiversion! {
    fn dot_sums(x: &[f32], g: &[f32], mu: f32) -> (f32, f32) {
        let mut a = [0.0f32; 8];
        let mut d = [0.0f32; 8];
        let ch = x.len() / 8;
        for c in 0..ch {
            for i in 0..8 {
                let gv = g[c * 8 + i];
                a[i] += gv;
                d[i] += gv * (x[c * 8 + i] - mu);
            }
        }
        let (mut sa, mut sd) = (0.0, 0.0);
        for j in ch * 8..x.len() {
            sa += g[j];
            sd += g[j] * (x[j] - mu);
        }
        for i in 0..8 {
            sa += a[i];
            sd += d[i];
        }
        (sa, sd)
    }
}

crate::multiversion! {
    fn dot_sums_masked(x: &[f32], g: &[f32], r: &[f32], mu: f32) -> (f32, f32) {
        let mut a = [0.0f32; 8];
        let mut d = [0.0f32; 8];
        let ch = x.len() / 8;
        for c in 0..ch {
            for i in 0..8 {
                let j = c * 8 + i;
                let gv = if r[j] > 0.0 { g[j] } else { 0.0 };
                a[i] += gv;
                d[i] += gv * (x[j] - mu);
            }
        }
        let (mut sa, mut sd) = (0.0, 0.0);
        for j in ch * 8..x.len() {
            let gv = if r[j] > 0.0 { g[j] } else { 0.0 };
            sa += gv;
            sd += gv * (x[j] - mu);
        }
        for i in 0..8 {
            sa += a[i];
            sd += d[i];
        }
        (sa, sd)
    }
}

crate::multiversion! {
    #[allow(clippy::too_many_arguments)]
    fn bn_dx_plane(x: &[f32], g: &[f32], r: Option<&[f32]>, out: &mut [f32], mu: f32, inv: f32, k: f32, mean_dy: f32, mean_dyx: f32) {
        // dx = k * (dy - mean(dy) - xhat * mean(dy*xhat)),  xhat = (x-mu)*inv
        match r {
            Some(r) => for j in 0..x.len() {
                let gv = if r[j] > 0.0 { g[j] } else { 0.0 };
                let xh = (x[j] - mu) * inv;
                out[j] = k * (gv - mean_dy - xh * mean_dyx);
            },
            None => for j in 0..x.len() {
                let xh = (x[j] - mu) * inv;
                out[j] = k * (g[j] - mean_dy - xh * mean_dyx);
            },
        }
    }
}

// ---------------------------------------------------------------------------
// LayerNorm / GroupNorm share a "row" formulation: normalise contiguous rows of
// length `len`, then apply a per-element (LayerNorm) or per-channel (GroupNorm) affine.
// ---------------------------------------------------------------------------

fn row_stats(x: &[f32], rows: usize, len: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut mean = vec![0.0f32; rows];
    let mut inv = vec![0.0f32; rows];
    let (mp, ip) = (SyncPtr(mean.as_mut_ptr()), SyncPtr(inv.as_mut_ptr()));
    parallel_for(rows, |r| {
        let row = &x[r * len..(r + 1) * len];
        let k = row[0];
        let (s, q) = crate::kernels::reduce::shifted_moments(row, k);
        let mu_s = s / len as f64;
        let var = (q / len as f64 - mu_s * mu_s).max(0.0);
        unsafe {
            *mp.get().add(r) = (k as f64 + mu_s) as f32;
            *ip.get().add(r) = (1.0 / (var + eps as f64).sqrt()) as f32;
        }
    });
    (mean, inv)
}

/// LayerNorm over the trailing `normalized` elements. `gamma/beta` have `normalized` elements.
pub fn layer_norm(x: &Tensor, normalized: usize, gamma: Option<&Tensor>, beta: Option<&Tensor>, eps: f32) -> (Tensor, NormStats) {
    let rows = x.numel() / normalized;
    let (mean, inv) = row_stats(x.data(), rows, normalized, eps);
    let mut y = Tensor::empty(x.shape());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    let (g, b) = (gamma.map(|t| t.data()), beta.map(|t| t.data()));
    parallel_for(rows, |r| {
        let (mu, iv) = (mean[r], inv[r]);
        let o = unsafe { std::slice::from_raw_parts_mut(yp.get().add(r * normalized), normalized) };
        let xs = &xd[r * normalized..(r + 1) * normalized];
        for j in 0..normalized {
            let xh = (xs[j] - mu) * iv;
            o[j] = xh * g.map(|g| g[j]).unwrap_or(1.0) + b.map(|b| b[j]).unwrap_or(0.0);
        }
    });
    (y, NormStats { mean: Tensor::from_vec(mean, [rows]), invstd: Tensor::from_vec(inv, [rows]) })
}

/// Returns (dx, dgamma, dbeta).
pub fn layer_norm_backward(x: &Tensor, dy: &Tensor, normalized: usize, gamma: Option<&Tensor>, st: &NormStats) -> (Tensor, Tensor, Tensor) {
    let rows = x.numel() / normalized;
    let (xd, gd) = (x.data(), dy.data());
    let (md, id) = (st.mean.data(), st.invstd.data());
    let g = gamma.map(|t| t.data());
    let mut dx = Tensor::empty(x.shape());
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    parallel_for(rows, |r| {
        let (mu, iv) = (md[r], id[r]);
        let xs = &xd[r * normalized..(r + 1) * normalized];
        let gs = &gd[r * normalized..(r + 1) * normalized];
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for j in 0..normalized {
            let gg = gs[j] * g.map(|g| g[j]).unwrap_or(1.0);
            s1 += gg as f64;
            s2 += (gg * (xs[j] - mu) * iv) as f64;
        }
        let (m1, m2) = ((s1 / normalized as f64) as f32, (s2 / normalized as f64) as f32);
        let o = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(r * normalized), normalized) };
        for j in 0..normalized {
            let gg = gs[j] * g.map(|g| g[j]).unwrap_or(1.0);
            let xh = (xs[j] - mu) * iv;
            o[j] = iv * (gg - m1 - xh * m2);
        }
    });
    // parameter grads: reduce over rows (parallel over columns)
    let mut dgamma = Tensor::empty([normalized]);
    let mut dbeta = Tensor::empty([normalized]);
    let (dgp, dbp) = (SyncPtr(dgamma.data_mut().as_mut_ptr()), SyncPtr(dbeta.data_mut().as_mut_ptr()));
    crate::runtime::parallel::parallel_chunks(normalized, 64, |cols| {
        let mut sg = vec![0.0f64; cols.len()];
        let mut sb = vec![0.0f64; cols.len()];
        for r in 0..rows {
            let (mu, iv) = (md[r], id[r]);
            for (k, j) in cols.clone().enumerate() {
                let gv = gd[r * normalized + j];
                sb[k] += gv as f64;
                sg[k] += (gv * (xd[r * normalized + j] - mu) * iv) as f64;
            }
        }
        for (k, j) in cols.enumerate() {
            unsafe {
                *dgp.get().add(j) = sg[k] as f32;
                *dbp.get().add(j) = sb[k] as f32;
            }
        }
    });
    (dx, dgamma, dbeta)
}

/// GroupNorm over `[N, C, ...]` with `groups` groups; affine per channel.
pub fn group_norm(x: &Tensor, groups: usize, gamma: Option<&Tensor>, beta: Option<&Tensor>, eps: f32) -> (Tensor, NormStats) {
    let (n, c) = (x.dim(0), x.dim(1));
    assert!(c % groups == 0);
    let plane = x.numel() / (n * c).max(1);
    let len = (c / groups) * plane;
    let rows = n * groups;
    let (mean, inv) = row_stats(x.data(), rows, len, eps);
    let mut y = Tensor::empty(x.shape());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    let (g, b) = (gamma.map(|t| t.data()), beta.map(|t| t.data()));
    parallel_for(n * c, |i| {
        let ch = i % c;
        let r = (i / c) * groups + ch / (c / groups);
        let s = inv[r] * g.map(|g| g[ch]).unwrap_or(1.0);
        let sh = b.map(|b| b[ch]).unwrap_or(0.0) - mean[r] * s;
        let o = unsafe { std::slice::from_raw_parts_mut(yp.get().add(i * plane), plane) };
        affine_plane(&xd[i * plane..(i + 1) * plane], o, s, sh, false);
    });
    (y, NormStats { mean: Tensor::from_vec(mean, [rows]), invstd: Tensor::from_vec(inv, [rows]) })
}

/// Returns (dx, dgamma, dbeta).
pub fn group_norm_backward(x: &Tensor, dy: &Tensor, groups: usize, gamma: Option<&Tensor>, st: &NormStats) -> (Tensor, Tensor, Tensor) {
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let cg = c / groups;
    let len = cg * plane;
    let (xd, gd) = (x.data(), dy.data());
    let (md, id) = (st.mean.data(), st.invstd.data());
    let g = gamma.map(|t| t.data());
    // per (n, c): sum(dy), sum(dy * xhat)
    let mut s_dy = vec![0.0f64; n * c];
    let mut s_dyx = vec![0.0f64; n * c];
    let (p1, p2) = (SyncPtr(s_dy.as_mut_ptr()), SyncPtr(s_dyx.as_mut_ptr()));
    parallel_for(n * c, |i| {
        let r = (i / c) * groups + (i % c) / cg;
        let (a, d) = dot_sums(&xd[i * plane..(i + 1) * plane], &gd[i * plane..(i + 1) * plane], md[r]);
        unsafe {
            *p1.get().add(i) = a as f64;
            *p2.get().add(i) = d as f64 * id[r] as f64;
        }
    });
    let mut dgamma = Tensor::empty([c]);
    let mut dbeta = Tensor::empty([c]);
    {
        let (dg, db) = (dgamma.data_mut(), dbeta.data_mut());
        for ch in 0..c {
            let (mut a, mut b) = (0.0, 0.0);
            for bi in 0..n {
                a += s_dyx[bi * c + ch];
                b += s_dy[bi * c + ch];
            }
            dg[ch] = a as f32;
            db[ch] = b as f32;
        }
    }
    let mut dx = Tensor::empty(x.shape());
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    parallel_for(n * groups, |r| {
        let (bi, gi) = (r / groups, r % groups);
        // group means of gamma*dy and gamma*dy*xhat
        let (mut m1, mut m2) = (0.0f64, 0.0f64);
        for cl in 0..cg {
            let ch = gi * cg + cl;
            let gm = g.map(|g| g[ch]).unwrap_or(1.0) as f64;
            m1 += gm * s_dy[bi * c + ch];
            m2 += gm * s_dyx[bi * c + ch];
        }
        let (m1, m2) = ((m1 / len as f64) as f32, (m2 / len as f64) as f32);
        let (mu, iv) = (md[r], id[r]);
        for cl in 0..cg {
            let ch = gi * cg + cl;
            let gm = g.map(|g| g[ch]).unwrap_or(1.0);
            let off = (bi * c + ch) * plane;
            let o = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(off), plane) };
            for j in 0..plane {
                let xh = (xd[off + j] - mu) * iv;
                o[j] = iv * (gm * gd[off + j] - m1 - xh * m2);
            }
        }
    });
    (dx, dgamma, dbeta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    fn num_grad(f: &dyn Fn(&Tensor) -> f64, x: &Tensor, i: usize) -> f64 {
        let h = 1e-2f32;
        let mut a = x.clone();
        a.data_mut()[i] += h;
        let mut b = x.clone();
        b.data_mut()[i] -= h;
        (f(&a) - f(&b)) / (2.0 * h as f64)
    }

    #[test]
    fn batchnorm_stats_robust_to_offset() {
        // mean 1e4, std 1: naive E[x^2]-E[x]^2 in f32 would be garbage
        let mut rng = Rng::new(5);
        let mut x = Tensor::randn([8, 2, 16, 16], &mut rng);
        for v in x.data_mut() {
            *v += 10_000.0;
        }
        let (y, _) = batch_norm_train(&x, None, None, 1e-5, 0.1, None, false);
        let mut s = 0.0f64;
        let mut q = 0.0f64;
        for b in 0..8 {
            for i in 0..256 {
                let v = y.data()[b * 512 + i] as f64;
                s += v;
                q += v * v;
            }
        }
        let m = s / 2048.0;
        let var = q / 2048.0 - m * m;
        assert!(m.abs() < 1e-3 && (var - 1.0).abs() < 2e-3, "mean {m} var {var}");
    }

    #[test]
    fn batchnorm_backward_numeric() {
        let mut rng = Rng::new(6);
        let x = Tensor::randn([3, 2, 3, 3], &mut rng);
        let g = Tensor::randn([2], &mut rng);
        let bta = Tensor::randn([2], &mut rng);
        let w = Tensor::randn([3, 2, 3, 3], &mut rng); // loss = <w, bn(x)>
        for relu in [false, true] {
            let loss = |xx: &Tensor| -> f64 {
                let (y, _) = batch_norm_train(xx, Some(&g), Some(&bta), 1e-5, 0.1, None, relu);
                y.data().iter().zip(w.data()).map(|(a, b)| *a as f64 * *b as f64).sum()
            };
            let (y, st) = batch_norm_train(&x, Some(&g), Some(&bta), 1e-5, 0.1, None, relu);
            let (dx, _dg, _db) = batch_norm_backward(&x, &w, Some(&g), &st, relu.then_some(&y), true);
            let dx = dx.unwrap();
            for i in 0..x.numel() {
                let ng = num_grad(&loss, &x, i);
                assert!((ng - dx.data()[i] as f64).abs() < 2e-2 * (1.0 + ng.abs()), "relu={relu} i={i}: {ng} vs {}", dx.data()[i]);
            }
        }
    }

    #[test]
    fn layer_and_group_norm_backward_numeric() {
        let mut rng = Rng::new(7);
        let x = Tensor::randn([2, 4, 5], &mut rng);
        let w = Tensor::randn([2, 4, 5], &mut rng);
        let g = Tensor::randn([5], &mut rng);
        let b = Tensor::randn([5], &mut rng);
        let loss = |xx: &Tensor| -> f64 {
            let (y, _) = layer_norm(xx, 5, Some(&g), Some(&b), 1e-5);
            y.data().iter().zip(w.data()).map(|(a, b)| *a as f64 * *b as f64).sum()
        };
        let (_, st) = layer_norm(&x, 5, Some(&g), Some(&b), 1e-5);
        let (dx, _, _) = layer_norm_backward(&x, &w, 5, Some(&g), &st);
        for i in 0..x.numel() {
            let ng = num_grad(&loss, &x, i);
            assert!((ng - dx.data()[i] as f64).abs() < 1e-2 * (1.0 + ng.abs()));
        }
        let x = Tensor::randn([2, 4, 3, 3], &mut rng);
        let w = Tensor::randn([2, 4, 3, 3], &mut rng);
        let g = Tensor::randn([4], &mut rng);
        let loss = |xx: &Tensor| -> f64 {
            let (y, _) = group_norm(xx, 2, Some(&g), None, 1e-5);
            y.data().iter().zip(w.data()).map(|(a, b)| *a as f64 * *b as f64).sum()
        };
        let (_, st) = group_norm(&x, 2, Some(&g), None, 1e-5);
        let (dx, _, _) = group_norm_backward(&x, &w, 2, Some(&g), &st);
        for i in 0..x.numel() {
            let ng = num_grad(&loss, &x, i);
            assert!((ng - dx.data()[i] as f64).abs() < 1e-2 * (1.0 + ng.abs()), "gn i={i}: {ng} vs {}", dx.data()[i]);
        }
    }
}
