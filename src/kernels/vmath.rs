//! Vectorised transcendentals over slices: `exp`, `sigmoid`, `silu`.
//!
//! The x86 paths compute *exactly* the same operations in the same order as the scalar
//! [`exp_f32`]/[`sigmoid_f32`] (separate multiply and add, no FMA contraction, IEEE
//! division), so results are bit-identical on scalar, AVX and AVX2 machines. On AVX
//! without AVX2 the 2^n scale is built from two 128-bit integer halves.

use super::activation::{exp_f32, sigmoid_f32};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VFn {
    Exp,
    Sigmoid,
    Silu,
}

fn scalar(f: VFn, x: &[f32], y: &mut [f32]) {
    match f {
        VFn::Exp => x.iter().zip(y.iter_mut()).for_each(|(x, y)| *y = exp_f32(*x)),
        VFn::Sigmoid => x.iter().zip(y.iter_mut()).for_each(|(x, y)| *y = sigmoid_f32(*x)),
        VFn::Silu => x.iter().zip(y.iter_mut()).for_each(|(x, y)| *y = *x * sigmoid_f32(*x)),
    }
}

/// `y[i] = f(x[i])`. `x` and `y` may be the same memory only through [`apply_inplace`].
pub fn apply(f: VFn, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    {
        use crate::runtime::simd::{isa, Isa};
        match isa() {
            // SAFETY: features detected at run time; lengths checked above.
            Isa::Avx2Fma => return unsafe { x86::run_avx2(f, x.as_ptr(), y.as_mut_ptr(), x.len()) },
            Isa::Avx => return unsafe { x86::run_avx(f, x.as_ptr(), y.as_mut_ptr(), x.len()) },
            _ => {}
        }
    }
    scalar(f, x, y)
}

/// `x[i] = f(x[i])`.
pub fn apply_inplace(f: VFn, x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use crate::runtime::simd::{isa, Isa};
        let (p, n) = (x.as_mut_ptr(), x.len());
        match isa() {
            // SAFETY: each 8-lane block is loaded before it is stored.
            Isa::Avx2Fma => return unsafe { x86::run_avx2(f, p, p, n) },
            Isa::Avx => return unsafe { x86::run_avx(f, p, p, n) },
            _ => {}
        }
    }
    for v in x.iter_mut() {
        let mut o = [0.0];
        scalar(f, &[*v], &mut o);
        *v = o[0];
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::VFn;
    use std::arch::x86_64::*;

    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    const MAGIC: f32 = 12_582_912.0;
    const LO: f32 = -87.336_54;
    const HI: f32 = 88.722_83;

    /// `(2^half, 2^(n-half))` from integer-valued `n`, without AVX2 integer ops.
    #[inline(always)]
    unsafe fn pow2_split_avx(n: __m256) -> (__m256, __m256) {
        let ni = _mm256_cvtps_epi32(n);
        let (lo, hi) = (_mm256_castsi256_si128(ni), _mm256_extractf128_si256::<1>(ni));
        let bias = _mm_set1_epi32(127);
        let mk = |v: __m128i| {
            let half = _mm_srai_epi32::<1>(v);
            let a = _mm_slli_epi32::<23>(_mm_add_epi32(half, bias));
            let b = _mm_slli_epi32::<23>(_mm_add_epi32(_mm_sub_epi32(v, half), bias));
            (a, b)
        };
        let ((a0, b0), (a1, b1)) = (mk(lo), mk(hi));
        let a = _mm256_insertf128_si256::<1>(_mm256_castsi128_si256(a0), a1);
        let b = _mm256_insertf128_si256::<1>(_mm256_castsi128_si256(b0), b1);
        (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))
    }

    #[inline(always)]
    unsafe fn pow2_split_avx2(n: __m256) -> (__m256, __m256) {
        let ni = _mm256_cvtps_epi32(n);
        let bias = _mm256_set1_epi32(127);
        let half = _mm256_srai_epi32::<1>(ni);
        let a = _mm256_slli_epi32::<23>(_mm256_add_epi32(half, bias));
        let b = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_sub_epi32(ni, half), bias));
        (_mm256_castsi256_ps(a), _mm256_castsi256_ps(b))
    }

    /// Lane-wise [`super::exp_f32`], same operation order.
    #[inline(always)]
    unsafe fn exp8<const AVX2: bool>(x: __m256) -> __m256 {
        let m = |a, b| _mm256_mul_ps(a, b);
        let ad = |a, b| _mm256_add_ps(a, b);
        // clamp, NaN-propagating (max/min return the second operand on NaN)
        let xc = _mm256_min_ps(_mm256_set1_ps(HI), _mm256_max_ps(_mm256_set1_ps(LO), x));
        let t = ad(m(xc, _mm256_set1_ps(LOG2E)), _mm256_set1_ps(MAGIC));
        let n = _mm256_sub_ps(t, _mm256_set1_ps(MAGIC));
        let r = _mm256_sub_ps(_mm256_sub_ps(xc, m(n, _mm256_set1_ps(C1))), m(n, _mm256_set1_ps(C2)));
        let mut p = _mm256_set1_ps(1.987_569_1e-4);
        for c in [1.398_199_9e-3f32, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 5.000_000_1e-1] {
            p = ad(m(p, r), _mm256_set1_ps(c));
        }
        let y = ad(ad(m(m(p, r), r), r), _mm256_set1_ps(1.0));
        let (s1, s2) = if AVX2 { pow2_split_avx2(n) } else { pow2_split_avx(n) };
        let v = m(m(y, s1), s2);
        // x < LO -> 0, x > HI -> inf (comparisons are false for NaN, which stays NaN)
        let v = _mm256_blendv_ps(v, _mm256_setzero_ps(), _mm256_cmp_ps::<_CMP_LT_OQ>(x, _mm256_set1_ps(LO)));
        _mm256_blendv_ps(v, _mm256_set1_ps(f32::INFINITY), _mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_set1_ps(HI)))
    }

    #[inline(always)]
    unsafe fn f8<const AVX2: bool>(f: VFn, x: __m256) -> __m256 {
        match f {
            VFn::Exp => exp8::<AVX2>(x),
            VFn::Sigmoid | VFn::Silu => {
                let one = _mm256_set1_ps(1.0);
                // -x: flip the sign bit, exactly like scalar negation (NaN included)
                let neg = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
                let s = _mm256_div_ps(one, _mm256_add_ps(one, exp8::<AVX2>(neg)));
                if f == VFn::Silu {
                    _mm256_mul_ps(x, s)
                } else {
                    s
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn run<const AVX2: bool>(f: VFn, x: *const f32, y: *mut f32, n: usize) {
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(y.add(i), f8::<AVX2>(f, _mm256_loadu_ps(x.add(i))));
            i += 8;
        }
        if i < n {
            let mut buf = [0.0f32; 8];
            std::ptr::copy_nonoverlapping(x.add(i), buf.as_mut_ptr(), n - i);
            _mm256_storeu_ps(buf.as_mut_ptr(), f8::<AVX2>(f, _mm256_loadu_ps(buf.as_ptr())));
            std::ptr::copy_nonoverlapping(buf.as_ptr(), y.add(i), n - i);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run_avx2(f: VFn, x: *const f32, y: *mut f32, n: usize) {
        run::<true>(f, x, y, n)
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn run_avx(f: VFn, x: *const f32, y: *mut f32, n: usize) {
        run::<false>(f, x, y, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every SIMD lane result equals the scalar function bit for bit, edge cases included.
    #[test]
    fn simd_matches_scalar_bitwise() {
        let mut xs: Vec<f32> = (-200_000..200_000).map(|i| i as f32 * 1e-3).collect();
        xs.extend([0.0, -0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -87.336_54, 88.722_83, -87.4, 88.8, -103.0, 1e-30, -1e-30, f32::MIN_POSITIVE, f32::MAX, f32::MIN]);
        xs.extend((0..3).map(|i| i as f32)); // odd tail length
        for f in [VFn::Exp, VFn::Sigmoid, VFn::Silu] {
            let mut want = vec![0.0; xs.len()];
            scalar(f, &xs, &mut want);
            let mut got = vec![0.0; xs.len()];
            apply(f, &xs, &mut got);
            let mut inplace = xs.clone();
            apply_inplace(f, &mut inplace);
            for i in 0..xs.len() {
                let ok = |g: f32| g.to_bits() == want[i].to_bits() || (g.is_nan() && want[i].is_nan());
                assert!(ok(got[i]) && ok(inplace[i]), "{f:?}({}) = {} / {}, scalar {}", xs[i], got[i], inplace[i], want[i]);
            }
        }
    }
}
