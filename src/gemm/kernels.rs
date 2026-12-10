//! GEMM micro-kernels.
//!
//! A micro-kernel computes an `MR x NR` tile of `C` from a packed `MR x kc`
//! panel of `A` (column-major within the panel: `a[k*MR + i]`) and a packed
//! `kc x NR` panel of `B` (`b[k*NR + j]`), keeping the whole tile in registers.
//!
//! `c` points at the tile's top-left element, rows are `ldc` floats apart and
//! columns are contiguous. With `acc == false` the tile is overwritten,
//! otherwise the product is added to it.

pub type UkrFn = unsafe fn(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool);

/// Largest MR/NR over all kernels (for stack scratch tiles).
pub const MAX_MR: usize = 8;
pub const MAX_NR: usize = 16;

// ---------------------------------------------------------------------------
// Portable kernel (4 x 8). LLVM vectorises it with the baseline SIMD.
// ---------------------------------------------------------------------------

pub const SCALAR_MR: usize = 4;
pub const SCALAR_NR: usize = 8;

pub unsafe fn ukr_scalar(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    let mut t = [[0.0f32; SCALAR_NR]; SCALAR_MR];
    for k in 0..kc {
        let ap = a.add(k * SCALAR_MR);
        let bp = b.add(k * SCALAR_NR);
        let bv: [f32; SCALAR_NR] = std::ptr::read_unaligned(bp as *const [f32; SCALAR_NR]);
        for i in 0..SCALAR_MR {
            let av = *ap.add(i);
            for j in 0..SCALAR_NR {
                t[i][j] += av * bv[j];
            }
        }
    }
    for i in 0..SCALAR_MR {
        let row = c.add(i * ldc);
        for j in 0..SCALAR_NR {
            if acc {
                *row.add(j) += t[i][j];
            } else {
                *row.add(j) = t[i][j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// x86-64: 6 x 16 kernels (12 ymm accumulators)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub const X86_MR: usize = 6;
#[cfg(target_arch = "x86_64")]
pub const X86_NR: usize = 16;

#[cfg(target_arch = "x86_64")]
macro_rules! x86_kernel {
    ($name:ident, $feat:literal, $fma:ident) => {
        #[target_feature(enable = $feat)]
        #[allow(unused_assignments)]
        pub unsafe fn $name(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
            use std::arch::x86_64::*;
            let mut c00 = _mm256_setzero_ps();
            let mut c01 = _mm256_setzero_ps();
            let mut c10 = _mm256_setzero_ps();
            let mut c11 = _mm256_setzero_ps();
            let mut c20 = _mm256_setzero_ps();
            let mut c21 = _mm256_setzero_ps();
            let mut c30 = _mm256_setzero_ps();
            let mut c31 = _mm256_setzero_ps();
            let mut c40 = _mm256_setzero_ps();
            let mut c41 = _mm256_setzero_ps();
            let mut c50 = _mm256_setzero_ps();
            let mut c51 = _mm256_setzero_ps();
            let mut ap = a;
            let mut bp = b;
            macro_rules! step {
                () => {{
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let a0 = _mm256_broadcast_ss(&*ap);
                    c00 = $fma(a0, b0, c00);
                    c01 = $fma(a0, b1, c01);
                    let a1 = _mm256_broadcast_ss(&*ap.add(1));
                    c10 = $fma(a1, b0, c10);
                    c11 = $fma(a1, b1, c11);
                    let a2 = _mm256_broadcast_ss(&*ap.add(2));
                    c20 = $fma(a2, b0, c20);
                    c21 = $fma(a2, b1, c21);
                    let a3 = _mm256_broadcast_ss(&*ap.add(3));
                    c30 = $fma(a3, b0, c30);
                    c31 = $fma(a3, b1, c31);
                    let a4 = _mm256_broadcast_ss(&*ap.add(4));
                    c40 = $fma(a4, b0, c40);
                    c41 = $fma(a4, b1, c41);
                    let a5 = _mm256_broadcast_ss(&*ap.add(5));
                    c50 = $fma(a5, b0, c50);
                    c51 = $fma(a5, b1, c51);
                    ap = ap.add(6);
                    bp = bp.add(16);
                }};
            }
            let mut k = kc;
            while k >= 4 {
                _mm_prefetch(bp.add(16 * 8) as *const i8, _MM_HINT_T0);
                step!();
                step!();
                step!();
                step!();
                k -= 4;
            }
            while k > 0 {
                step!();
                k -= 1;
            }
            macro_rules! store {
                ($r:expr, $v0:expr, $v1:expr) => {{
                    let p = c.add($r * ldc);
                    if acc {
                        _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), $v0));
                        _mm256_storeu_ps(p.add(8), _mm256_add_ps(_mm256_loadu_ps(p.add(8)), $v1));
                    } else {
                        _mm256_storeu_ps(p, $v0);
                        _mm256_storeu_ps(p.add(8), $v1);
                    }
                }};
            }
            store!(0, c00, c01);
            store!(1, c10, c11);
            store!(2, c20, c21);
            store!(3, c30, c31);
            store!(4, c40, c41);
            store!(5, c50, c51);
        }
    };
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fma_avx2(a: std::arch::x86_64::__m256, b: std::arch::x86_64::__m256, c: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    std::arch::x86_64::_mm256_fmadd_ps(a, b, c)
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fma_avx(a: std::arch::x86_64::__m256, b: std::arch::x86_64::__m256, c: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    std::arch::x86_64::_mm256_add_ps(std::arch::x86_64::_mm256_mul_ps(a, b), c)
}

#[cfg(target_arch = "x86_64")]
x86_kernel!(ukr_avx2_6x16, "avx2,fma", fma_avx2);
#[cfg(target_arch = "x86_64")]
x86_kernel!(ukr_avx_6x16, "avx", fma_avx);

// ---------------------------------------------------------------------------
// AArch64 NEON: 8 x 12 kernel (24 q-register accumulators)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
pub const NEON_MR: usize = 8;
#[cfg(target_arch = "aarch64")]
pub const NEON_NR: usize = 12;

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_assignments)]
pub unsafe fn ukr_neon_8x12(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let (mut r00, mut r01, mut r02) = (z, z, z);
    let (mut r10, mut r11, mut r12) = (z, z, z);
    let (mut r20, mut r21, mut r22) = (z, z, z);
    let (mut r30, mut r31, mut r32) = (z, z, z);
    let (mut r40, mut r41, mut r42) = (z, z, z);
    let (mut r50, mut r51, mut r52) = (z, z, z);
    let (mut r60, mut r61, mut r62) = (z, z, z);
    let (mut r70, mut r71, mut r72) = (z, z, z);
    let mut ap = a;
    let mut bp = b;
    macro_rules! step {
        () => {{
            let a0 = vld1q_f32(ap);
            let a1 = vld1q_f32(ap.add(4));
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let b2 = vld1q_f32(bp.add(8));
            r00 = vfmaq_laneq_f32::<0>(r00, b0, a0);
            r01 = vfmaq_laneq_f32::<0>(r01, b1, a0);
            r02 = vfmaq_laneq_f32::<0>(r02, b2, a0);
            r10 = vfmaq_laneq_f32::<1>(r10, b0, a0);
            r11 = vfmaq_laneq_f32::<1>(r11, b1, a0);
            r12 = vfmaq_laneq_f32::<1>(r12, b2, a0);
            r20 = vfmaq_laneq_f32::<2>(r20, b0, a0);
            r21 = vfmaq_laneq_f32::<2>(r21, b1, a0);
            r22 = vfmaq_laneq_f32::<2>(r22, b2, a0);
            r30 = vfmaq_laneq_f32::<3>(r30, b0, a0);
            r31 = vfmaq_laneq_f32::<3>(r31, b1, a0);
            r32 = vfmaq_laneq_f32::<3>(r32, b2, a0);
            r40 = vfmaq_laneq_f32::<0>(r40, b0, a1);
            r41 = vfmaq_laneq_f32::<0>(r41, b1, a1);
            r42 = vfmaq_laneq_f32::<0>(r42, b2, a1);
            r50 = vfmaq_laneq_f32::<1>(r50, b0, a1);
            r51 = vfmaq_laneq_f32::<1>(r51, b1, a1);
            r52 = vfmaq_laneq_f32::<1>(r52, b2, a1);
            r60 = vfmaq_laneq_f32::<2>(r60, b0, a1);
            r61 = vfmaq_laneq_f32::<2>(r61, b1, a1);
            r62 = vfmaq_laneq_f32::<2>(r62, b2, a1);
            r70 = vfmaq_laneq_f32::<3>(r70, b0, a1);
            r71 = vfmaq_laneq_f32::<3>(r71, b1, a1);
            r72 = vfmaq_laneq_f32::<3>(r72, b2, a1);
            ap = ap.add(8);
            bp = bp.add(12);
        }};
    }
    let mut k = kc;
    while k >= 2 {
        step!();
        step!();
        k -= 2;
    }
    if k > 0 {
        step!();
    }
    macro_rules! store {
        ($r:expr, $v0:expr, $v1:expr, $v2:expr) => {{
            let p = c.add($r * ldc);
            if acc {
                vst1q_f32(p, vaddq_f32(vld1q_f32(p), $v0));
                vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), $v1));
                vst1q_f32(p.add(8), vaddq_f32(vld1q_f32(p.add(8)), $v2));
            } else {
                vst1q_f32(p, $v0);
                vst1q_f32(p.add(4), $v1);
                vst1q_f32(p.add(8), $v2);
            }
        }};
    }
    store!(0, r00, r01, r02);
    store!(1, r10, r11, r12);
    store!(2, r20, r21, r22);
    store!(3, r30, r31, r32);
    store!(4, r40, r41, r42);
    store!(5, r50, r51, r52);
    store!(6, r60, r61, r62);
    store!(7, r70, r71, r72);
}
