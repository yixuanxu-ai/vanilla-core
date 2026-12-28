//! Activation functions (forward + backward) and softmax.
//!
//! Transcendentals are branch-free so they vectorise: `exp` uses Cody-Waite
//! range reduction plus a degree-6 minimax polynomial (≈1 ulp), `tanh` switches
//! to an odd polynomial near zero to avoid cancellation, and `erf` (for exact
//! GELU) uses a Chebyshev erfc fit with < 1.2e-7 relative error.

use super::elementwise::EW_GRAIN;
use crate::runtime::parallel::{parallel_chunks, parallel_for, SyncConstPtr, SyncPtr};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Vectorisable scalar math
// ---------------------------------------------------------------------------

#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4; // ln2 high part
    const C2: f32 = -2.121_944_4e-4; // ln2 low part
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23, round-to-nearest trick
    let xc = x.clamp(-87.336_54, 88.722_83);
    let t = xc * LOG2E + MAGIC;
    let n = t - MAGIC;
    let r = xc - n * C1 - n * C2;
    let mut p = 1.987_569_1e-4f32;
    p = p * r + 1.398_199_9e-3;
    p = p * r + 8.333_452e-3;
    p = p * r + 4.166_579_6e-2;
    p = p * r + 1.666_666_5e-1;
    p = p * r + 5.000_000_1e-1;
    let y = p * r * r + r + 1.0;
    // 2^n; n in [-126, 128]. Split the scale for n == 128.
    let ni = n as i32;
    let half = ni >> 1;
    let s1 = f32::from_bits(((half + 127) as u32) << 23);
    let s2 = f32::from_bits(((ni - half + 127) as u32) << 23);
    let v = y * s1 * s2;
    if x < -87.336_54 {
        0.0
    } else if x > 88.722_83 {
        f32::INFINITY
    } else {
        v
    }
}

#[inline(always)]
pub fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-x))
}

#[inline(always)]
pub fn tanh_f32(x: f32) -> f32 {
    let ax = x.abs();
    // small |x|: odd polynomial (Cephes tanhf)
    let z = x * x;
    let mut p = -5.704_988_7e-3f32;
    p = p * z + 2.063_908_9e-2;
    p = p * z - 5.373_971_6e-2;
    p = p * z + 1.333_144_2e-1;
    p = p * z - 3.333_328_2e-1;
    let small = p * z * x + x;
    // large |x|: 1 - 2/(e^{2|x|}+1)
    let e = exp_f32(2.0 * ax.min(9.1));
    let big = (1.0 - 2.0 / (e + 1.0)).copysign(x);
    if ax < 0.625 {
        small
    } else {
        big
    }
}

/// erfc(|x|) via the Numerical-Recipes Chebyshev fit (relative error < 1.2e-7).
#[inline(always)]
fn erfc_abs(ax: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.5 * ax);
    let mut p = 0.170_872_77f32;
    p = p * t - 0.822_152_2;
    p = p * t + 1.488_515_9;
    p = p * t - 1.135_203_9;
    p = p * t + 0.278_868_07;
    p = p * t - 0.186_288_06;
    p = p * t + 0.096_784_18;
    p = p * t + 0.374_091_96;
    p = p * t + 1.000_023_7;
    p = p * t - 1.265_512_2;
    t * exp_f32(-ax * ax + p)
}

#[inline(always)]
pub fn erf_f32(x: f32) -> f32 {
    let ax = x.abs();
    // near zero use the Maclaurin series (better relative accuracy than 1 - erfc)
    let z = x * x;
    let series = x * (std::f32::consts::FRAC_2_SQRT_PI + z * (-0.376_126_4 + z * (0.112_837_92 + z * (-0.026_866_17 + z * 0.005_223_977))));
    let far = (1.0 - erfc_abs(ax)).copysign(x);
    if ax < 0.5 {
        series
    } else {
        far
    }
}

const SQRT_2_INV: f32 = std::f32::consts::FRAC_1_SQRT_2;
const INV_SQRT_2PI: f32 = 0.398_942_3;

#[inline(always)]
pub fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * SQRT_2_INV))
}
#[inline(always)]
fn gelu_grad(x: f32) -> f32 {
    0.5 * (1.0 + erf_f32(x * SQRT_2_INV)) + x * INV_SQRT_2PI * exp_f32(-0.5 * x * x)
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    Relu,
    Relu6,
    LeakyRelu(f32),
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
}

impl Activation {
    /// Whether backward needs the output (true) or the input (false).
    pub fn backward_uses_output(self) -> bool {
        matches!(self, Activation::Relu | Activation::Sigmoid | Activation::Tanh)
    }
}

crate::multiversion! {
    fn act_fwd_slice(a: Activation, x: &[f32], y: &mut [f32]) {
        match a {
            Activation::Relu => for (y, x) in y.iter_mut().zip(x) { *y = x.max(0.0) },
            Activation::Relu6 => for (y, x) in y.iter_mut().zip(x) { *y = x.clamp(0.0, 6.0) },
            Activation::LeakyRelu(s) => for (y, x) in y.iter_mut().zip(x) { *y = if *x >= 0.0 { *x } else { s * *x } },
            Activation::Sigmoid => for (y, x) in y.iter_mut().zip(x) { *y = sigmoid_f32(*x) },
            Activation::Tanh => for (y, x) in y.iter_mut().zip(x) { *y = tanh_f32(*x) },
            Activation::Gelu => for (y, x) in y.iter_mut().zip(x) { *y = gelu_f32(*x) },
            Activation::Silu => for (y, x) in y.iter_mut().zip(x) { *y = *x * sigmoid_f32(*x) },
        }
    }
}

crate::multiversion! {
    /// `saved` is the output for Relu/Sigmoid/Tanh and the input otherwise.
    fn act_bwd_slice(a: Activation, saved: &[f32], dy: &[f32], dx: &mut [f32]) {
        let it = dx.iter_mut().zip(saved).zip(dy);
        match a {
            Activation::Relu => for ((d, y), g) in it { *d = if *y > 0.0 { *g } else { 0.0 } },
            Activation::Relu6 => for ((d, x), g) in it { *d = if *x > 0.0 && *x < 6.0 { *g } else { 0.0 } },
            Activation::LeakyRelu(s) => for ((d, x), g) in it { *d = if *x > 0.0 { *g } else { s * *g } },
            Activation::Sigmoid => for ((d, y), g) in it { *d = *g * *y * (1.0 - *y) },
            Activation::Tanh => for ((d, y), g) in it { *d = *g * (1.0 - *y * *y) },
            Activation::Gelu => for ((d, x), g) in it { *d = *g * gelu_grad(*x) },
            Activation::Silu => for ((d, x), g) in it {
                let s = sigmoid_f32(*x);
                *d = *g * s * (1.0 + *x * (1.0 - s));
            },
        }
    }
}

/// Forward over a slice, using the bit-exact SIMD transcendentals where they exist.
fn fwd_slice(a: Activation, x: &[f32], y: &mut [f32]) {
    match a {
        Activation::Sigmoid => super::vmath::apply(super::vmath::VFn::Sigmoid, x, y),
        Activation::Silu => super::vmath::apply(super::vmath::VFn::Silu, x, y),
        _ => act_fwd_slice(a, x, y),
    }
}

pub fn activation(x: &Tensor, a: Activation) -> Tensor {
    if let Some(y) = crate::kernels::cuda_train::activation(x, a) {
        return y;
    }
    let mut y = Tensor::empty(x.shape());
    let xp = SyncConstPtr(x.as_ptr());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    parallel_chunks(x.numel(), EW_GRAIN, |r| unsafe {
        fwd_slice(a, std::slice::from_raw_parts(xp.get().add(r.start), r.len()), std::slice::from_raw_parts_mut(yp.get().add(r.start), r.len()));
    });
    y
}

/// In-place activation (reuses the buffer if uniquely owned).
pub fn activation_(mut x: Tensor, a: Activation) -> Tensor {
    if !x.is_unique() {
        return activation(&x, a);
    }
    let n = x.numel();
    let p = SyncPtr(x.data_mut().as_mut_ptr());
    parallel_chunks(n, EW_GRAIN, |r| unsafe {
        let s = std::slice::from_raw_parts_mut(p.get().add(r.start), r.len());
        // Stage through an L1-resident buffer so input and output never alias.
        let mut buf = [0.0f32; 512];
        for chunk in s.chunks_mut(512) {
            let b = &mut buf[..chunk.len()];
            b.copy_from_slice(chunk);
            fwd_slice(a, b, chunk);
        }
    });
    x
}

pub fn activation_backward(a: Activation, saved: &Tensor, dy: &Tensor) -> Tensor {
    assert_eq!(saved.dims(), dy.dims());
    if let Some(dx) = crate::kernels::cuda_train::activation_backward(a, saved, dy) {
        return dx;
    }
    let mut dx = Tensor::empty(dy.shape());
    let sp = SyncConstPtr(saved.as_ptr());
    let gp = SyncConstPtr(dy.as_ptr());
    let dp = SyncPtr(dx.data_mut().as_mut_ptr());
    parallel_chunks(dy.numel(), EW_GRAIN, |r| unsafe {
        act_bwd_slice(
            a,
            std::slice::from_raw_parts(sp.get().add(r.start), r.len()),
            std::slice::from_raw_parts(gp.get().add(r.start), r.len()),
            std::slice::from_raw_parts_mut(dp.get().add(r.start), r.len()),
        );
    });
    dx
}

pub fn relu(x: &Tensor) -> Tensor {
    activation(x, Activation::Relu)
}

// ---------------------------------------------------------------------------
// Softmax family (over the last axis)
// ---------------------------------------------------------------------------

crate::multiversion! {
    fn softmax_row(x: &[f32], y: &mut [f32], log: bool) {
        let mut m = f32::NEG_INFINITY;
        for v in x {
            m = m.max(*v);
        }
        if log {
            let mut s = 0.0f32;
            for v in x {
                s += exp_f32(*v - m);
            }
            // (x - m) - ln(s): never forms m + ln(s), which would round away digits for large logits
            let ls = s.ln();
            for (o, v) in y.iter_mut().zip(x) {
                *o = (*v - m) - ls;
            }
        } else {
            let mut s = 0.0f32;
            for (o, v) in y.iter_mut().zip(x) {
                let e = exp_f32(*v - m);
                *o = e;
                s += e;
            }
            let inv = 1.0 / s;
            for o in y.iter_mut() {
                *o *= inv;
            }
        }
    }
}

fn softmax_impl(x: &Tensor, log: bool) -> Tensor {
    let n = x.dim(-1);
    let rows = x.numel() / n.max(1);
    let mut y = Tensor::empty(x.shape());
    let xp = SyncConstPtr(x.as_ptr());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    parallel_chunks(rows, (4096 / n.max(1)).max(1), |r| {
        for i in r {
            unsafe { softmax_row(std::slice::from_raw_parts(xp.get().add(i * n), n), std::slice::from_raw_parts_mut(yp.get().add(i * n), n), log) };
        }
    });
    y
}

pub fn softmax(x: &Tensor) -> Tensor {
    softmax_impl(x, false)
}
pub fn log_softmax(x: &Tensor) -> Tensor {
    softmax_impl(x, true)
}

/// Backward of softmax given its output `y`: `dx = y * (dy - <dy, y>)`.
pub fn softmax_backward(y: &Tensor, dy: &Tensor) -> Tensor {
    let n = y.dim(-1);
    let rows = y.numel() / n.max(1);
    let mut dx = Tensor::empty(y.shape());
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    let (yd, gd) = (y.data(), dy.data());
    parallel_for(rows, |i| {
        let (yr, gr) = (&yd[i * n..(i + 1) * n], &gd[i * n..(i + 1) * n]);
        let dot: f32 = yr.iter().zip(gr).map(|(a, b)| a * b).sum();
        let o = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(i * n), n) };
        for j in 0..n {
            o[j] = yr[j] * (gr[j] - dot);
        }
    });
    dx
}

/// Backward of log-softmax given its output `y`: `dx = dy - exp(y) * sum(dy)`.
pub fn log_softmax_backward(y: &Tensor, dy: &Tensor) -> Tensor {
    let n = y.dim(-1);
    let rows = y.numel() / n.max(1);
    let mut dx = Tensor::empty(y.shape());
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    let (yd, gd) = (y.data(), dy.data());
    parallel_for(rows, |i| {
        let (yr, gr) = (&yd[i * n..(i + 1) * n], &gd[i * n..(i + 1) * n]);
        let s: f32 = gr.iter().sum();
        let o = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(i * n), n) };
        for j in 0..n {
            o[j] = gr[j] - exp_f32(yr[j]) * s;
        }
    });
    dx
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> u32 {
        if a == b {
            return 0;
        }
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
    }

    #[test]
    fn exp_accuracy() {
        let mut worst = 0;
        let mut x = -87.0f32;
        while x < 88.0 {
            let e = (x as f64).exp() as f32;
            worst = worst.max(ulps(exp_f32(x), e));
            x += 0.00731;
        }
        assert!(worst <= 2, "exp worst ulp error {worst}");
        assert_eq!(exp_f32(-1000.0), 0.0);
        assert_eq!(exp_f32(1000.0), f32::INFINITY);
        assert_eq!(exp_f32(0.0), 1.0);
    }

    #[test]
    fn tanh_sigmoid_erf_accuracy() {
        let mut x = -12.0f32;
        let (mut wt, mut ws, mut we) = (0.0f64, 0.0f64, 0.0f64);
        while x < 12.0 {
            let xd = x as f64;
            wt = wt.max((tanh_f32(x) as f64 - xd.tanh()).abs() / xd.tanh().abs().max(1e-30));
            let s = 1.0 / (1.0 + (-xd).exp());
            ws = ws.max((sigmoid_f32(x) as f64 - s).abs() / s);
            x += 0.001_37;
        }
        // erf against a high-precision series/continued fraction in f64
        let mut x = -5.0f64;
        while x < 5.0 {
            let r = erf_ref(x);
            if r.abs() > 1e-6 {
                we = we.max((erf_f32(x as f32) as f64 - r).abs() / r.abs());
            }
            x += 0.0011;
        }
        assert!(wt < 4e-7, "tanh rel err {wt}");
        assert!(ws < 4e-7, "sigmoid rel err {ws}");
        assert!(we < 1e-6, "erf rel err {we}");
    }

    fn erf_ref(x: f64) -> f64 {
        // Taylor series, fine in f64 for |x| <= 5 with enough terms
        if x.abs() > 3.0 {
            // continued fraction for erfc
            let ax = x.abs();
            let mut f = 0.0;
            for k in (1..200).rev() {
                f = (k as f64 / 2.0) / (ax + f);
            }
            let erfc = (-ax * ax).exp() / std::f64::consts::PI.sqrt() / (ax + f);
            return (1.0 - erfc).copysign(x);
        }
        let mut sum = 0.0;
        let mut term = x;
        let mut n = 0;
        while n < 200 {
            sum += term / (2 * n + 1) as f64;
            n += 1;
            term *= -x * x / n as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let x = Tensor::from_vec(vec![1000.0, 1001.0, 999.0, -5.0, 0.0, 5.0], [2, 3]);
        let y = softmax(&x);
        for r in y.data().chunks(3) {
            assert!((r.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        }
        let l = log_softmax(&x);
        assert!((l.data()[1] - (-(1.0f64 + (-1.0f64).exp() + (-2.0f64).exp()).ln()) as f32).abs() < 1e-6);
    }
}
