//! Reductions. Accuracy matters here: every sum uses 16 independent f32 lanes over
//! blocks, and the block results are combined in f64, so error stays near one
//! rounding regardless of length (naive left-to-right summation grows as O(n)).

use crate::runtime::parallel::{parallel_chunks, parallel_for, SyncPtr};
use crate::tensor::shape::Shape;
use crate::tensor::Tensor;

const BLOCK: usize = 2048;

crate::multiversion! {
    fn sum_block(x: &[f32]) -> f32 {
        let mut acc = [0.0f32; 16];
        let chunks = x.len() / 16;
        for c in 0..chunks {
            let s = &x[c * 16..c * 16 + 16];
            for i in 0..16 {
                acc[i] += s[i];
            }
        }
        let mut tail = 0.0f32;
        for v in &x[chunks * 16..] {
            tail += *v;
        }
        // pairwise combine of the lanes
        let mut w = 16;
        while w > 1 {
            w /= 2;
            for i in 0..w {
                acc[i] += acc[i + w];
            }
        }
        acc[0] + tail
    }
}

/// Accurate sum of a slice (f32 lanes per block, f64 across blocks).
pub fn sum_f32(x: &[f32]) -> f32 {
    sum_f64(x) as f32
}

/// Same as [`sum_f32`] but returns the f64 accumulator.
pub fn sum_f64(x: &[f32]) -> f64 {
    let mut s = 0.0f64;
    for b in x.chunks(BLOCK) {
        s += sum_block(b) as f64;
    }
    s
}

crate::multiversion! {
    fn sumsq_shifted_block(x: &[f32], k: f32) -> (f32, f32) {
        let mut a = [0.0f32; 8];
        let mut q = [0.0f32; 8];
        let chunks = x.len() / 8;
        for c in 0..chunks {
            let s = &x[c * 8..c * 8 + 8];
            for i in 0..8 {
                let d = s[i] - k;
                a[i] += d;
                q[i] += d * d;
            }
        }
        let (mut sa, mut sq) = (0.0f32, 0.0f32);
        for v in &x[chunks * 8..] {
            let d = *v - k;
            sa += d;
            sq += d * d;
        }
        for i in 0..8 {
            sa += a[i];
            sq += q[i];
        }
        (sa, sq)
    }
}

/// `(sum(x - k), sum((x - k)^2))` in f64, robust when `k` is near the mean.
pub fn shifted_moments(x: &[f32], k: f32) -> (f64, f64) {
    let (mut s, mut q) = (0.0f64, 0.0f64);
    for b in x.chunks(BLOCK) {
        let (a, c) = sumsq_shifted_block(b, k);
        s += a as f64;
        q += c as f64;
    }
    (s, q)
}

/// Sum of all elements (parallel).
pub fn sum_all(x: &Tensor) -> f32 {
    let d = x.data();
    if d.len() < 1 << 16 {
        return sum_f32(d);
    }
    let parts = std::sync::Mutex::new(0.0f64);
    parallel_chunks(d.len(), 1 << 15, |r| {
        let s = sum_f64(&d[r]);
        *parts.lock().unwrap() += s;
    });
    let v = *parts.lock().unwrap();
    v as f32
}

pub fn mean_all(x: &Tensor) -> f32 {
    (sum_all(x) as f64 / x.numel().max(1) as f64) as f32
}

/// Sum over `axes` (sorted, unique), keeping them as size-1 dims.
pub fn sum_axes_keepdim(x: &Tensor, axes: &[usize]) -> Tensor {
    let dims = x.dims();
    let mut out_dims = dims.to_vec();
    for &a in axes {
        out_dims[a] = 1;
    }
    sum_to_shape(x, &Shape::new(&out_dims))
}

/// Reduce `x` by summation so that it has shape `target` (the inverse of broadcasting).
/// `target` may have lower rank (leading dims are summed away).
pub fn sum_to_shape(x: &Tensor, target: &Shape) -> Tensor {
    if x.dims() == target.dims() {
        return x.clone();
    }
    let nd = x.ndim();
    let off = nd - target.ndim();
    let mut tdims = vec![1usize; nd];
    tdims[off..].copy_from_slice(target.dims());
    // Collapse into (outer-reduced?, ...) generic loops: iterate over x, accumulate into out.
    let xd = x.dims();
    let mut out = Tensor::zeros(*target);
    let ostr_full = Shape::new(&tdims).strides();
    // stride into output for each x axis (0 if reduced)
    let ost: Vec<usize> = (0..nd).map(|i| if tdims[i] == 1 && xd[i] != 1 { 0 } else { ostr_full[i] }).collect();
    let inner = xd[nd - 1];
    let inner_reduced = ost[nd - 1] == 0;
    let outer: usize = xd[..nd - 1].iter().product();
    let src = x.data();
    let o = out.data_mut();
    let mut idx = vec![0usize; nd - 1];
    for ob in 0..outer {
        let mut base = 0;
        for (i, &v) in idx.iter().enumerate() {
            base += v * ost[i];
        }
        let row = &src[ob * inner..(ob + 1) * inner];
        if inner_reduced {
            o[base] += sum_f32(row);
        } else {
            for (j, v) in row.iter().enumerate() {
                o[base + j] += *v;
            }
        }
        for ax in (0..idx.len()).rev() {
            idx[ax] += 1;
            if idx[ax] < xd[ax] {
                break;
            }
            idx[ax] = 0;
        }
    }
    out
}

/// Sum over the last axis: `[.., n] -> [..]`.
pub fn sum_last(x: &Tensor) -> Tensor {
    let n = x.dim(-1);
    let rows = x.numel() / n.max(1);
    let mut out = Tensor::empty(Shape::new(&x.dims()[..x.ndim() - 1]));
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    let d = x.data();
    parallel_chunks(rows, 64, |r| {
        for i in r {
            unsafe { *op.get().add(i) = sum_f32(&d[i * n..(i + 1) * n]) };
        }
    });
    out
}

/// Index of the max along the last axis.
pub fn argmax_last(x: &Tensor) -> Vec<usize> {
    let n = x.dim(-1);
    x.data()
        .chunks(n)
        .map(|r| {
            let mut bi = 0;
            for (i, v) in r.iter().enumerate() {
                if *v > r[bi] {
                    bi = i;
                }
            }
            bi
        })
        .collect()
}

/// Per-channel (axis 1) sums of an `[N, C, ...]` tensor.
pub fn channel_sum(x: &Tensor) -> Tensor {
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let d = x.data();
    let mut out = Tensor::empty([c]);
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    parallel_for(c, |ch| {
        let mut s = 0.0f64;
        for b in 0..n {
            s += sum_f64(&d[(b * c + ch) * plane..][..plane]);
        }
        unsafe { *op.get().add(ch) = s as f32 };
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sums_are_accurate() {
        // 1e7 copies of 0.1: naive f32 summation drifts badly; we must not.
        let v = vec![0.1f32; 10_000_000];
        let s = sum_f32(&v);
        let exact = 0.1f32 as f64 * 1e7;
        assert!(((s as f64) - exact).abs() / exact < 1e-6, "{s}");
        let t = Tensor::from_slice(&v, [10_000_000]);
        assert!(((sum_all(&t) as f64) - exact).abs() / exact < 1e-6);
    }
    #[test]
    fn sum_to_shape_works() {
        let x = Tensor::arange([2, 3, 4]);
        let s = sum_to_shape(&x, &Shape::new(&[3, 1]));
        // sum over axis 0 and 2
        for j in 0..3 {
            let mut e = 0.0;
            for i in 0..2 {
                for k in 0..4 {
                    e += (i * 12 + j * 4 + k) as f32;
                }
            }
            assert_eq!(s.data()[j], e);
        }
        let s2 = sum_to_shape(&x, &Shape::new(&[4]));
        assert_eq!(s2.data()[0], (0..6).map(|r| (r * 4) as f32).sum::<f32>());
    }
}
