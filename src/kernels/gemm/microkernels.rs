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

/// Indirect-B variant: row `k` of B is the `NR` contiguous floats at `b + offs[k]`
/// (used for direct convolution, where those rows are slices of the input image).
pub type UkrIndFn = unsafe fn(kc: usize, a: *const f32, b: *const f32, offs: *const isize, c: *mut f32, ldc: usize, acc: bool);

/// Indirect-A variant for convolution weight gradients. The contraction runs over `nrows`
/// segments of `len` steps; in segment `r`, A's row `i` is read from
/// `a + row_offs[r] + aoffs[i]`, advancing by `astride` per step. B is packed (`b[k*NR + j]`)
/// over all `nrows * len` steps.
pub type UkrIndAFn = unsafe fn(nrows: usize, len: usize, a: *const f32, row_offs: *const isize, aoffs: *const isize, astride: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool);

/// Largest MR/NR over all kernels (for stack scratch tiles).
#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
pub const MAX_MR: usize = 8;
#[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
pub const MAX_NR: usize = 16;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub const MAX_MR: usize = 32;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub const MAX_NR: usize = 32;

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

pub unsafe fn ukr_scalar_ind(kc: usize, a: *const f32, b: *const f32, offs: *const isize, c: *mut f32, ldc: usize, acc: bool) {
    let mut t = [[0.0f32; SCALAR_NR]; SCALAR_MR];
    for k in 0..kc {
        let ap = a.add(k * SCALAR_MR);
        let bp = b.offset(*offs.add(k));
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

pub unsafe fn ukr_scalar_inda(nrows: usize, len: usize, a: *const f32, row_offs: *const isize, aoffs: *const isize, astride: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    let mut t = [[0.0f32; SCALAR_NR]; SCALAR_MR];
    let mut bp = b;
    for r in 0..nrows {
        let base = a.offset(*row_offs.add(r));
        let mut p = [std::ptr::null::<f32>(); SCALAR_MR];
        for i in 0..SCALAR_MR {
            p[i] = base.offset(*aoffs.add(i));
        }
        for _ in 0..len {
            let bv: [f32; SCALAR_NR] = std::ptr::read_unaligned(bp as *const [f32; SCALAR_NR]);
            for i in 0..SCALAR_MR {
                let av = *p[i];
                p[i] = p[i].add(astride);
                for j in 0..SCALAR_NR {
                    t[i][j] += av * bv[j];
                }
            }
            bp = bp.add(SCALAR_NR);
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
            for r in 0..6 {
                _mm_prefetch(c.add(r * ldc) as *const i8, _MM_HINT_T0);
                _mm_prefetch(c.add(r * ldc + 15) as *const i8, _MM_HINT_T0);
            }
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
macro_rules! x86_kernel_ind {
    ($name:ident, $feat:literal, $fma:ident) => {
        #[target_feature(enable = $feat)]
        #[allow(unused_assignments)]
        pub unsafe fn $name(kc: usize, a: *const f32, b: *const f32, offs: *const isize, c: *mut f32, ldc: usize, acc: bool) {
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
            for r in 0..6 {
                _mm_prefetch(c.add(r * ldc) as *const i8, _MM_HINT_T0);
                _mm_prefetch(c.add(r * ldc + 15) as *const i8, _MM_HINT_T0);
            }
            let mut ap = a;
            let mut op = offs;
            macro_rules! step {
                () => {{
                    let bp = b.offset(*op);
                    op = op.add(1);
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
                }};
            }
            let mut k = kc;
            while k >= 4 {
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
#[cfg(target_arch = "x86_64")]
x86_kernel_ind!(ukr_avx2_6x16_ind, "avx2,fma", fma_avx2);
#[cfg(target_arch = "x86_64")]
x86_kernel_ind!(ukr_avx_6x16_ind, "avx", fma_avx);

#[cfg(target_arch = "x86_64")]
macro_rules! x86_kernel_inda {
    ($name:ident, $feat:literal, $fma:ident) => {
        #[target_feature(enable = $feat)]
        #[allow(unused_assignments)]
        pub unsafe fn $name(nrows: usize, len: usize, a: *const f32, row_offs: *const isize, aoffs: *const isize, astride: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
            use std::arch::x86_64::*;
            let z = _mm256_setzero_ps();
            let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
            let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
            let o = [*aoffs, *aoffs.add(1), *aoffs.add(2), *aoffs.add(3), *aoffs.add(4), *aoffs.add(5)];
            for r in 0..6 {
                _mm_prefetch(c.add(r * ldc) as *const i8, _MM_HINT_T0);
                _mm_prefetch(c.add(r * ldc + 15) as *const i8, _MM_HINT_T0);
            }
            let mut bp = b;
            for r in 0..nrows {
                let base = a.offset(*row_offs.add(r));
                let mut p0 = base.offset(o[0]);
                let mut p1 = base.offset(o[1]);
                let mut p2 = base.offset(o[2]);
                let mut p3 = base.offset(o[3]);
                let mut p4 = base.offset(o[4]);
                let mut p5 = base.offset(o[5]);
                for _ in 0..len {
                    let b0 = _mm256_loadu_ps(bp);
                    let b1 = _mm256_loadu_ps(bp.add(8));
                    let a0 = _mm256_broadcast_ss(&*p0);
                    c00 = $fma(a0, b0, c00);
                    c01 = $fma(a0, b1, c01);
                    let a1 = _mm256_broadcast_ss(&*p1);
                    c10 = $fma(a1, b0, c10);
                    c11 = $fma(a1, b1, c11);
                    let a2 = _mm256_broadcast_ss(&*p2);
                    c20 = $fma(a2, b0, c20);
                    c21 = $fma(a2, b1, c21);
                    let a3 = _mm256_broadcast_ss(&*p3);
                    c30 = $fma(a3, b0, c30);
                    c31 = $fma(a3, b1, c31);
                    let a4 = _mm256_broadcast_ss(&*p4);
                    c40 = $fma(a4, b0, c40);
                    c41 = $fma(a4, b1, c41);
                    let a5 = _mm256_broadcast_ss(&*p5);
                    c50 = $fma(a5, b0, c50);
                    c51 = $fma(a5, b1, c51);
                    p0 = p0.add(astride);
                    p1 = p1.add(astride);
                    p2 = p2.add(astride);
                    p3 = p3.add(astride);
                    p4 = p4.add(astride);
                    p5 = p5.add(astride);
                    bp = bp.add(16);
                }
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
x86_kernel_inda!(ukr_avx2_6x16_inda, "avx2,fma", fma_avx2);
#[cfg(target_arch = "x86_64")]
x86_kernel_inda!(ukr_avx_6x16_inda, "avx", fma_avx);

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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_assignments)]
pub unsafe fn ukr_neon_8x12_ind(kc: usize, a: *const f32, b: *const f32, offs: *const isize, c: *mut f32, ldc: usize, acc: bool) {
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
    let mut op = offs;
    macro_rules! step {
        () => {{
            let a0 = vld1q_f32(ap);
            let a1 = vld1q_f32(ap.add(4));
            let bp = b.offset(*op);
            op = op.add(1);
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unused_assignments)]
pub unsafe fn ukr_neon_8x12_inda(nrows: usize, len: usize, a: *const f32, row_offs: *const isize, aoffs: *const isize, astride: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
    use std::arch::aarch64::*;
    let z = vdupq_n_f32(0.0);
    let mut r = [[z; 3]; 8];
    let mut o = [0isize; 8];
    for i in 0..8 {
        o[i] = *aoffs.add(i);
    }
    let mut bp = b;
    for row in 0..nrows {
        let base = a.offset(*row_offs.add(row));
        let mut p = [std::ptr::null::<f32>(); 8];
        for i in 0..8 {
            p[i] = base.offset(o[i]);
        }
        for _ in 0..len {
            let b0 = vld1q_f32(bp);
            let b1 = vld1q_f32(bp.add(4));
            let b2 = vld1q_f32(bp.add(8));
            for i in 0..8 {
                let av = *p[i];
                p[i] = p[i].add(astride);
                r[i][0] = vfmaq_n_f32(r[i][0], b0, av);
                r[i][1] = vfmaq_n_f32(r[i][1], b1, av);
                r[i][2] = vfmaq_n_f32(r[i][2], b2, av);
            }
            bp = bp.add(12);
        }
    }
    for i in 0..8 {
        let pc = c.add(i * ldc);
        for q in 0..3 {
            let v = if acc { vaddq_f32(vld1q_f32(pc.add(4 * q)), r[i][q]) } else { r[i][q] };
            vst1q_f32(pc.add(4 * q), v);
        }
    }
}

// ---------------------------------------------------------------------------
// Apple AMX (M1-M3): 32 x 32 kernels, written against the instruction encoding directly
// (no Accelerate). AMX has 8 X and 8 Y registers of 64 bytes and a 64 x 64-byte Z grid.
// In f32 matrix mode one `fma32` does a 16 x 16 outer product: Z[4j + zo][i] += Y[j] * X[i].
// Four of them (zo = 2*yr + xr) cover a 32 x 32 tile with A columns in Y and B rows in X.
// ---------------------------------------------------------------------------

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub mod amx {
    use std::arch::asm;

    pub const MR: usize = 32;
    pub const NR: usize = 32;

    macro_rules! op {
        ($op:literal, $v:expr) => {
            asm!(concat!(".word 0x201000 + (", stringify!($op), " << 5)"), in("x0") $v, options(nostack))
        };
    }
    #[inline(always)]
    unsafe fn set() {
        asm!("nop", "nop", "nop", ".word 0x201220", options(nostack));
    }
    #[inline(always)]
    unsafe fn clr() {
        asm!("nop", "nop", "nop", ".word 0x201221", options(nostack));
    }
    #[inline(always)]
    unsafe fn ldx(p: *const f32, reg: u64) {
        op!(0, (p as u64) | (reg << 56));
    }
    #[inline(always)]
    unsafe fn ldy(p: *const f32, reg: u64) {
        op!(1, (p as u64) | (reg << 56));
    }
    #[inline(always)]
    unsafe fn ldz(p: *const f32, row: u64) {
        op!(4, (p as u64) | (row << 56));
    }
    #[inline(always)]
    unsafe fn stz(p: *mut f32, row: u64) {
        op!(5, (p as u64) | (row << 56));
    }
    /// Z[zo] (+)= Y[yr] (x) X[xr]; `skip_z` overwrites instead of accumulating.
    #[inline(always)]
    unsafe fn fma32(xr: u64, yr: u64, zo: u64, skip_z: bool) {
        op!(12, ((xr * 64) << 10) | (yr * 64) | (zo << 20) | ((skip_z as u64) << 27));
    }

    /// The four outer products of one k step (X0/X1 hold a B row, Y0/Y1 an A column).
    #[inline(always)]
    unsafe fn step(first: bool) {
        fma32(0, 0, 0, first);
        fma32(1, 0, 1, first);
        fma32(0, 1, 2, first);
        fma32(1, 1, 3, first);
    }

    /// Load C into Z (accumulate) before the k loop.
    #[inline(always)]
    unsafe fn load_c(c: *const f32, ldc: usize) {
        for r in 0..16 {
            for zo in 0..4u64 {
                let (yr, xr) = ((zo >> 1) as usize, (zo & 1) as usize);
                ldz(c.add((yr * 16 + r) * ldc + xr * 16), 4 * r as u64 + zo);
            }
        }
    }

    #[inline(always)]
    unsafe fn store_c(c: *mut f32, ldc: usize) {
        for r in 0..16 {
            for zo in 0..4u64 {
                let (yr, xr) = ((zo >> 1) as usize, (zo & 1) as usize);
                stz(c.add((yr * 16 + r) * ldc + xr * 16), 4 * r as u64 + zo);
            }
        }
    }

    /// Zero a 32 x 32 tile of C (empty contraction).
    unsafe fn zero_c(c: *mut f32, ldc: usize) {
        for r in 0..MR {
            std::ptr::write_bytes(c.add(r * ldc), 0, NR);
        }
    }

    pub unsafe fn ukr_amx_32x32(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
        if kc == 0 {
            if !acc {
                zero_c(c, ldc);
            }
            return;
        }
        set();
        if acc {
            load_c(c, ldc);
        }
        for k in 0..kc {
            ldx(b.add(k * NR), 0);
            ldx(b.add(k * NR + 16), 1);
            ldy(a.add(k * MR), 0);
            ldy(a.add(k * MR + 16), 1);
            step(k == 0 && !acc);
        }
        store_c(c, ldc);
        clr();
    }

    pub unsafe fn ukr_amx_32x32_ind(kc: usize, a: *const f32, b: *const f32, offs: *const isize, c: *mut f32, ldc: usize, acc: bool) {
        if kc == 0 {
            if !acc {
                zero_c(c, ldc);
            }
            return;
        }
        set();
        if acc {
            load_c(c, ldc);
        }
        for k in 0..kc {
            let bp = b.offset(*offs.add(k));
            ldx(bp, 0);
            ldx(bp.add(16), 1);
            ldy(a.add(k * MR), 0);
            ldy(a.add(k * MR + 16), 1);
            step(k == 0 && !acc);
        }
        store_c(c, ldc);
        clr();
    }

    #[repr(C, align(64))]
    struct Col([f32; MR]);

    pub unsafe fn ukr_amx_32x32_inda(nrows: usize, len: usize, a: *const f32, row_offs: *const isize, aoffs: *const isize, astride: usize, b: *const f32, c: *mut f32, ldc: usize, acc: bool) {
        if nrows == 0 || len == 0 {
            if !acc {
                zero_c(c, ldc);
            }
            return;
        }
        set();
        if acc {
            load_c(c, ldc);
        }
        let mut col = Col([0.0; MR]);
        let mut o = [0isize; MR];
        for i in 0..MR {
            o[i] = *aoffs.add(i);
        }
        let mut bp = b;
        let mut first = !acc;
        for r in 0..nrows {
            let base = a.offset(*row_offs.add(r));
            for t in 0..len {
                // Gather A's column for this step (32 taps), then one Y load pair.
                let at = base.add(t * astride);
                for i in 0..MR {
                    col.0[i] = *at.offset(o[i]);
                }
                ldx(bp, 0);
                ldx(bp.add(16), 1);
                ldy(col.0.as_ptr(), 0);
                ldy(col.0.as_ptr().add(16), 1);
                step(first);
                first = false;
                bp = bp.add(NR);
            }
        }
        store_c(c, ldc);
        clr();
    }
}
