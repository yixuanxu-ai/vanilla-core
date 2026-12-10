//! Loss functions (numerically stable, fused).

use super::activation::exp_f32;
use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::tensor::Tensor;

/// Cross-entropy over logits `[N, C]` with integer targets, mean reduction,
/// optional label smoothing. Returns `(loss, softmax probabilities)`; the
/// probabilities are all backward needs.
pub fn cross_entropy(logits: &Tensor, targets: &[usize], label_smoothing: f32) -> (f32, Tensor) {
    assert_eq!(logits.ndim(), 2, "cross_entropy expects [N, C] logits");
    let (n, c) = (logits.dim(0), logits.dim(1));
    assert_eq!(targets.len(), n);
    let mut probs = Tensor::empty(logits.shape());
    let pp = SyncPtr(probs.data_mut().as_mut_ptr());
    let ld = logits.data();
    let mut losses = vec![0.0f64; n];
    let lp = SyncPtr(losses.as_mut_ptr());
    parallel_for(n, |i| {
        let row = &ld[i * c..(i + 1) * c];
        let t = targets[i];
        assert!(t < c, "target {t} out of range for {c} classes");
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let p = unsafe { std::slice::from_raw_parts_mut(pp.get().add(i * c), c) };
        let mut s = 0.0f64;
        for j in 0..c {
            let e = exp_f32(row[j] - m);
            p[j] = e;
            s += e as f64;
        }
        let inv = (1.0 / s) as f32;
        for v in p.iter_mut() {
            *v *= inv;
        }
        let lse = m as f64 + s.ln();
        // -log p_t = lse - x_t ; smoothing: (1-e)*(-log p_t) + e * mean_j(-log p_j)
        let nll = lse - row[t] as f64;
        let l = if label_smoothing > 0.0 {
            let mean_x: f64 = row.iter().map(|&v| v as f64).sum::<f64>() / c as f64;
            (1.0 - label_smoothing as f64) * nll + label_smoothing as f64 * (lse - mean_x)
        } else {
            nll
        };
        unsafe { *lp.get().add(i) = l };
    });
    let loss = losses.iter().sum::<f64>() / n as f64;
    (loss as f32, probs)
}

/// Gradient of [`cross_entropy`] w.r.t. the logits, scaled by `g` (upstream grad).
pub fn cross_entropy_backward(probs: &Tensor, targets: &[usize], label_smoothing: f32, g: f32) -> Tensor {
    let (n, c) = (probs.dim(0), probs.dim(1));
    let mut dx = Tensor::empty(probs.shape());
    let dp = SyncPtr(dx.data_mut().as_mut_ptr());
    let pd = probs.data();
    let scale = g / n as f32;
    let off = label_smoothing / c as f32;
    parallel_for(n, |i| {
        let o = unsafe { std::slice::from_raw_parts_mut(dp.get().add(i * c), c) };
        for j in 0..c {
            o[j] = (pd[i * c + j] - off) * scale;
        }
        o[targets[i]] -= (1.0 - label_smoothing) * scale;
    });
    dx
}

/// Mean squared error, mean reduction. Returns the loss.
pub fn mse(pred: &Tensor, target: &Tensor) -> f32 {
    assert_eq!(pred.dims(), target.dims());
    let s: f64 = pred.data().iter().zip(target.data()).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    (s / pred.numel().max(1) as f64) as f32
}

pub fn mse_backward(pred: &Tensor, target: &Tensor, g: f32) -> Tensor {
    let k = 2.0 * g / pred.numel().max(1) as f32;
    let mut d = Tensor::empty(pred.shape());
    for ((o, a), b) in d.data_mut().iter_mut().zip(pred.data()).zip(target.data()) {
        *o = k * (a - b);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ce_matches_reference_and_grad() {
        let x = Tensor::from_vec(vec![1.0, 2.0, 3.0, -1.0, 0.5, 0.0], [2, 3]);
        let t = [2usize, 0];
        let (l, p) = cross_entropy(&x, &t, 0.0);
        let r0 = -(3.0f64 - (1f64.exp() + 2f64.exp() + 3f64.exp()).ln());
        let r1 = -(-1.0f64 - ((-1f64).exp() + 0.5f64.exp() + 1.0).ln());
        assert!(((l as f64) - (r0 + r1) / 2.0).abs() < 1e-6);
        let d = cross_entropy_backward(&p, &t, 0.0, 1.0);
        let h = 1e-3;
        for i in 0..6 {
            let mut a = x.clone();
            a.data_mut()[i] += h;
            let mut b = x.clone();
            b.data_mut()[i] -= h;
            let ng = (cross_entropy(&a, &t, 0.1).0 - cross_entropy(&b, &t, 0.1).0) / (2.0 * h);
            let d2 = cross_entropy_backward(&p, &t, 0.1, 1.0);
            assert!((ng - d2.data()[i]).abs() < 1e-3, "{ng} vs {}", d2.data()[i]);
        }
        assert!((d.data()[2] - (p.data()[2] - 1.0) / 2.0).abs() < 1e-7);
    }
}
