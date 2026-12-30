//! Channel-blocked ("NCHW8c") inference kernels.
//!
//! A blocked tensor stores `[n, ceil(c/8), h, w, 8]`: the 8 channels of a block sit next to
//! each other for every pixel, so one 256-bit register holds one pixel of one block. Inference
//! converts to this layout once (after the stem) and stays there until global pooling or a
//! flatten, so the per-layer copies of the plain path (padding, stride-phase split, im2col
//! packing) disappear:
//!
//! * **conv**: direct, no packing. Each step computes 6 output pixels x 16 output channels
//!   in 12 registers, holding the two weight vectors in registers and broadcasting one input
//!   value per pixel (the shape of the 6x16 GEMM microkernel). Padding is handled by clipping the
//!   kernel window, never by copying the input.
//! * **depthwise conv, max-pool, global average pool**: plain 8-wide vector operations per pixel.
//!
//! Channels beyond `c` in the last block are kept at exactly zero (zero weights and bias, and
//! every fused activation maps 0 to 0), so they never leak into real channels.
//!
//! The same idea drives ONNX Runtime's x86 CPU convolutions; this is an independent
//! implementation.

use crate::kernels::gemm::Act;
use crate::kernels::conv::ConvParams;
use crate::kernels::pool::PoolParams;
use crate::runtime::parallel::{num_threads, parallel_for, SyncPtr};
use crate::runtime::simd::Isa;
use crate::tensor::Tensor;

/// Channels per block.
pub const CB: usize = 8;

/// Is the blocked inference path used? `VANILLA_BLOCKED=0|1` overrides the default
/// (on for x86 AVX/AVX2, where it beats the plain path; Apple silicon keeps its AMX GEMM path).
pub fn enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| match std::env::var("VANILLA_BLOCKED").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        // NEON too (not Apple's AMX machines yet: their GEMM path is unmeasured against these kernels)
        _ => matches!(crate::runtime::simd::isa(), Isa::Avx2Fma | Isa::Avx | Isa::Neon),
    })
}

/// A 4-d activation in the blocked layout: storage `[n, cb, h, w, 8]`, logical channels `c`.
#[derive(Clone)]
pub struct Blocked {
    pub t: Tensor,
    pub c: usize,
}

impl Blocked {
    pub fn n(&self) -> usize {
        self.t.dims()[0]
    }
    pub fn cb(&self) -> usize {
        self.t.dims()[1]
    }
    pub fn h(&self) -> usize {
        self.t.dims()[2]
    }
    pub fn w(&self) -> usize {
        self.t.dims()[3]
    }
    /// The logical NCHW shape.
    pub fn dims(&self) -> [usize; 4] {
        [self.n(), self.c, self.h(), self.w()]
    }
}

/// An activation flowing through an inference graph, in whichever layout it is in.
#[derive(Clone)]
pub enum Feat {
    Plain(Tensor),
    Blocked(Blocked),
}

impl Feat {
    /// The plain NCHW tensor (shares storage when already plain).
    pub fn to_plain(&self) -> Tensor {
        match self {
            Feat::Plain(t) => t.clone(),
            Feat::Blocked(b) => from_blocked(b),
        }
    }
    /// Logical dims.
    pub fn dims(&self) -> Vec<usize> {
        match self {
            Feat::Plain(t) => t.dims().to_vec(),
            Feat::Blocked(b) => b.dims().to_vec(),
        }
    }
    pub fn into_plain(self) -> Tensor {
        match self {
            Feat::Plain(t) => t,
            Feat::Blocked(b) => from_blocked(&b),
        }
    }
    /// Convert a plain 4-d tensor to the blocked layout (no-op if already blocked).
    pub fn into_blocked(self) -> Feat {
        match self {
            Feat::Plain(t) if t.ndim() == 4 => Feat::Blocked(to_blocked(&t)),
            f => f,
        }
    }
    pub fn is_blocked(&self) -> bool {
        matches!(self, Feat::Blocked(_))
    }
}

// ---------------------------------------------------------------------------
// 8-lane vector abstraction (AVX2+FMA, AVX, portable)
// ---------------------------------------------------------------------------

pub(crate) trait V8: Copy {
    /// Software-prefetch the 1x1 kernel's next input tile (measured: a 2.3x gain on Zen 2 with FMA, neutral without).
    const PREFETCH: bool = false;
    unsafe fn zero() -> Self;
    unsafe fn ld(p: *const f32) -> Self;
    unsafe fn st(self, p: *mut f32);
    unsafe fn splat(p: *const f32) -> Self;
    unsafe fn set1(v: f32) -> Self;
    /// `a * b + c`
    unsafe fn fma(a: Self, b: Self, c: Self) -> Self;
    unsafe fn add(a: Self, b: Self) -> Self;
    unsafe fn sub(a: Self, b: Self) -> Self;
    /// NaN-propagating max (PyTorch's max-pool semantics).
    unsafe fn max_nan(acc: Self, x: Self) -> Self;
    /// The same activation as [`Act::apply`], lane-wise, NaN behaviour included.
    unsafe fn act(self, a: Act) -> Self;
}

#[derive(Clone, Copy)]
pub(crate) struct S8([f32; 8]);

impl V8 for S8 {
    #[inline(always)]
    unsafe fn zero() -> Self {
        S8([0.0; 8])
    }
    #[inline(always)]
    unsafe fn ld(p: *const f32) -> Self {
        S8(std::ptr::read_unaligned(p as *const [f32; 8]))
    }
    #[inline(always)]
    unsafe fn st(self, p: *mut f32) {
        std::ptr::write_unaligned(p as *mut [f32; 8], self.0)
    }
    #[inline(always)]
    unsafe fn splat(p: *const f32) -> Self {
        S8([*p; 8])
    }
    #[inline(always)]
    unsafe fn set1(v: f32) -> Self {
        S8([v; 8])
    }
    #[inline(always)]
    unsafe fn fma(a: Self, b: Self, c: Self) -> Self {
        S8(std::array::from_fn(|i| a.0[i] * b.0[i] + c.0[i]))
    }
    #[inline(always)]
    unsafe fn add(a: Self, b: Self) -> Self {
        S8(std::array::from_fn(|i| a.0[i] + b.0[i]))
    }
    #[inline(always)]
    unsafe fn sub(a: Self, b: Self) -> Self {
        S8(std::array::from_fn(|i| a.0[i] - b.0[i]))
    }
    #[inline(always)]
    unsafe fn max_nan(acc: Self, x: Self) -> Self {
        S8(std::array::from_fn(|i| {
            let (a, v) = (acc.0[i], x.0[i]);
            if a.is_nan() || v.is_nan() || v > a {
                if a.is_nan() {
                    a
                } else {
                    v
                }
            } else {
                a
            }
        }))
    }
    #[inline(always)]
    unsafe fn act(self, a: Act) -> Self {
        S8(self.0.map(|v| a.apply(v)))
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! x86_v8 {
    ($name:ident, $fma:expr, $prefetch:expr) => {
        #[derive(Clone, Copy)]
        pub(crate) struct $name(std::arch::x86_64::__m256);

        impl V8 for $name {
            const PREFETCH: bool = $prefetch;
            #[inline(always)]
            unsafe fn zero() -> Self {
                $name(std::arch::x86_64::_mm256_setzero_ps())
            }
            #[inline(always)]
            unsafe fn ld(p: *const f32) -> Self {
                $name(std::arch::x86_64::_mm256_loadu_ps(p))
            }
            #[inline(always)]
            unsafe fn st(self, p: *mut f32) {
                std::arch::x86_64::_mm256_storeu_ps(p, self.0)
            }
            #[inline(always)]
            unsafe fn splat(p: *const f32) -> Self {
                $name(std::arch::x86_64::_mm256_broadcast_ss(&*p))
            }
            #[inline(always)]
            unsafe fn set1(v: f32) -> Self {
                $name(std::arch::x86_64::_mm256_set1_ps(v))
            }
            #[inline(always)]
            unsafe fn fma(a: Self, b: Self, c: Self) -> Self {
                $name($fma(a.0, b.0, c.0))
            }
            #[inline(always)]
            unsafe fn add(a: Self, b: Self) -> Self {
                $name(std::arch::x86_64::_mm256_add_ps(a.0, b.0))
            }
            #[inline(always)]
            unsafe fn sub(a: Self, b: Self) -> Self {
                $name(std::arch::x86_64::_mm256_sub_ps(a.0, b.0))
            }
            #[inline(always)]
            unsafe fn max_nan(acc: Self, x: Self) -> Self {
                use std::arch::x86_64::*;
                // maxps returns its second operand when either is NaN: keeps a NaN acc, and the
                // blend picks x where x is NaN.
                let m = _mm256_max_ps(x.0, acc.0);
                $name(_mm256_blendv_ps(m, x.0, _mm256_cmp_ps::<_CMP_UNORD_Q>(x.0, x.0)))
            }
            #[inline(always)]
            unsafe fn act(self, a: Act) -> Self {
                use std::arch::x86_64::*;
                let z = _mm256_setzero_ps();
                $name(match a {
                    Act::None => self.0,
                    // f32::max(NaN, 0) == 0, as maxps(x, 0) gives.
                    Act::Relu => _mm256_max_ps(self.0, z),
                    // f32::clamp keeps NaN: maxps(0, x) and minps(6, .) both return NaN operands.
                    Act::Relu6 => _mm256_min_ps(_mm256_set1_ps(6.0), _mm256_max_ps(z, self.0)),
                    Act::LeakyRelu(s) => {
                        let neg = _mm256_mul_ps(self.0, _mm256_set1_ps(s));
                        _mm256_blendv_ps(neg, self.0, _mm256_cmp_ps::<_CMP_GE_OQ>(self.0, z))
                    }
                })
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
x86_v8!(Avx2V, std::arch::x86_64::_mm256_fmadd_ps, true);
#[cfg(target_arch = "x86_64")]
x86_v8!(AvxV, |a, b, c| std::arch::x86_64::_mm256_add_ps(std::arch::x86_64::_mm256_mul_ps(a, b), c), false);

/// AArch64: 8 lanes as two NEON registers. Fused multiply-add (as AVX2); activations and max-pool built from compares
/// and selects so NaN and -0.0 come out as on x86 (NEON's fmax would propagate NaN and order the zeros).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(crate) struct NeonV(std::arch::aarch64::float32x4_t, std::arch::aarch64::float32x4_t);

#[cfg(target_arch = "aarch64")]
impl V8 for NeonV {
    #[inline(always)]
    unsafe fn zero() -> Self {
        use std::arch::aarch64::*;
        NeonV(vdupq_n_f32(0.0), vdupq_n_f32(0.0))
    }
    #[inline(always)]
    unsafe fn ld(p: *const f32) -> Self {
        use std::arch::aarch64::*;
        NeonV(vld1q_f32(p), vld1q_f32(p.add(4)))
    }
    #[inline(always)]
    unsafe fn st(self, p: *mut f32) {
        use std::arch::aarch64::*;
        vst1q_f32(p, self.0);
        vst1q_f32(p.add(4), self.1)
    }
    #[inline(always)]
    unsafe fn splat(p: *const f32) -> Self {
        use std::arch::aarch64::*;
        let v = vld1q_dup_f32(p);
        NeonV(v, v)
    }
    #[inline(always)]
    unsafe fn set1(v: f32) -> Self {
        use std::arch::aarch64::*;
        NeonV(vdupq_n_f32(v), vdupq_n_f32(v))
    }
    #[inline(always)]
    unsafe fn fma(a: Self, b: Self, c: Self) -> Self {
        use std::arch::aarch64::*;
        NeonV(vfmaq_f32(c.0, a.0, b.0), vfmaq_f32(c.1, a.1, b.1))
    }
    #[inline(always)]
    unsafe fn add(a: Self, b: Self) -> Self {
        use std::arch::aarch64::*;
        NeonV(vaddq_f32(a.0, b.0), vaddq_f32(a.1, b.1))
    }
    #[inline(always)]
    unsafe fn sub(a: Self, b: Self) -> Self {
        use std::arch::aarch64::*;
        NeonV(vsubq_f32(a.0, b.0), vsubq_f32(a.1, b.1))
    }
    #[inline(always)]
    unsafe fn max_nan(acc: Self, x: Self) -> Self {
        use std::arch::aarch64::*;
        // x where x > acc, then x where x is NaN, then acc where acc is NaN (the scalar version's order)
        let one = |a: float32x4_t, v: float32x4_t| {
            let m = vbslq_f32(vcgtq_f32(v, a), v, a);
            let m = vbslq_f32(vceqq_f32(v, v), m, v);
            vbslq_f32(vceqq_f32(a, a), m, a)
        };
        NeonV(one(acc.0, x.0), one(acc.1, x.1))
    }
    #[inline(always)]
    unsafe fn act(self, a: Act) -> Self {
        use std::arch::aarch64::*;
        let z = vdupq_n_f32(0.0);
        let one = |x: float32x4_t| match a {
            Act::None => x,
            // x > 0 ? x : 0 (NaN -> 0, -0 -> +0), as maxps(x, 0)
            Act::Relu => vbslq_f32(vcgtq_f32(x, z), x, z),
            // x < 0 ? 0 : (x > 6 ? 6 : x) (NaN and -0 kept), as minps(6, maxps(0, x))
            Act::Relu6 => {
                let six = vdupq_n_f32(6.0);
                let lo = vbslq_f32(vcltq_f32(x, z), z, x);
                vbslq_f32(vcgtq_f32(lo, six), six, lo)
            }
            // x >= 0 ? x : x * s (NaN -> NaN * s)
            Act::LeakyRelu(s) => vbslq_f32(vcgeq_f32(x, z), x, vmulq_f32(x, vdupq_n_f32(s))),
        };
        NeonV(one(self.0), one(self.1))
    }
}

/// Define `$name(isa, args..)`, which calls the generic `$generic::<V>(args..)` from a function
/// compiled for that ISA's target features, so the `#[inline(always)]` kernels and their
/// intrinsics are inlined with the right instruction set.
macro_rules! isa_entry {
    ($name:ident, $generic:ident, ($($a:ident : $t:ty),* $(,)?)) => {
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(isa: Isa, $($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn v_avx2($($a: $t),*) {
                    $generic::<Avx2V>($($a),*)
                }
                #[target_feature(enable = "avx")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn v_avx($($a: $t),*) {
                    $generic::<AvxV>($($a),*)
                }
                match isa {
                    Isa::Avx2Fma => return v_avx2($($a),*),
                    Isa::Avx => return v_avx($($a),*),
                    _ => {}
                }
            }
            #[cfg(target_arch = "aarch64")]
            if isa == Isa::Neon {
                return $generic::<NeonV>($($a),*);
            }
            let _ = isa;
            $generic::<S8>($($a),*)
        }
    };
}

/// The ISA the blocked kernels run with (scalar where no 256-bit path exists).
fn kernel_isa() -> Isa {
    match crate::runtime::simd::isa() {
        i @ (Isa::Avx2Fma | Isa::Avx | Isa::Neon) => i,
        _ => Isa::Scalar,
    }
}

// ---------------------------------------------------------------------------
// Layout conversion
// ---------------------------------------------------------------------------

/// NCHW -> blocked.
pub fn to_blocked(x: &Tensor) -> Blocked {
    let d = x.dims();
    assert_eq!(d.len(), 4, "to_blocked needs a 4-d tensor");
    let (n, c, h, w) = (d[0], d[1], d[2], d[3]);
    let cb = c.div_ceil(CB);
    let hw = h * w;
    let mut out = Tensor::empty([n, cb, h, w, CB]);
    let xp = crate::runtime::parallel::SyncConstPtr(x.as_ptr());
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    // planes split into pixel chunks too: a 3-channel input is a single plane (one task, one thread, otherwise)
    let chunk = conv_chunk(hw);
    let chunks = hw.div_ceil(chunk);
    parallel_for(n * cb * chunks, |t| {
        let (plane, ch) = (t / chunks, t % chunks);
        let (img, b) = (plane / cb, plane % cb);
        let lanes = CB.min(c - b * CB);
        // SAFETY: task t writes only pixels of its chunk of its own [img, b] plane; reads are in bounds.
        unsafe {
            let src = xp.get().add((img * c + b * CB) * hw);
            let dst = op.get().add(plane * hw * CB);
            for i in ch * chunk..((ch + 1) * chunk).min(hw) {
                let o = dst.add(i * CB);
                for l in 0..lanes {
                    *o.add(l) = *src.add(l * hw + i);
                }
                for l in lanes..CB {
                    *o.add(l) = 0.0;
                }
            }
        }
    });
    Blocked { t: out, c }
}

/// Pixels per task of a layout conversion: whole planes when there are enough of them, else chunks of at least 2048.
fn conv_chunk(hw: usize) -> usize {
    hw.div_ceil(num_threads().max(1) * 2).max(2048).min(hw.max(1))
}

/// Blocked -> NCHW.
pub fn from_blocked(b: &Blocked) -> Tensor {
    let [n, c, h, w] = b.dims();
    let cb = b.cb();
    let hw = h * w;
    let mut out = Tensor::empty([n, c, h, w]);
    let xp = crate::runtime::parallel::SyncConstPtr(b.t.as_ptr());
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    let chunk = conv_chunk(hw);
    let chunks = hw.div_ceil(chunk);
    parallel_for(n * cb * chunks, |t| {
        let (plane, ch) = (t / chunks, t % chunks);
        let (img, blk) = (plane / cb, plane % cb);
        let lanes = CB.min(c - blk * CB);
        // SAFETY: task t writes only its chunk of the channels of its own block.
        unsafe {
            let src = xp.get().add(plane * hw * CB);
            let dst = op.get().add((img * c + blk * CB) * hw);
            for l in 0..lanes {
                let d = dst.add(l * hw);
                for i in ch * chunk..((ch + 1) * chunk).min(hw) {
                    *d.add(i) = *src.add(i * CB + l);
                }
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Kernel taps `[lo, hi)` that land inside `0..size` for an output at input offset `i0`.
#[inline(always)]
fn tap_range(i0: isize, k: usize, d: usize, size: usize) -> (usize, usize) {
    let lo = if i0 < 0 { ((-i0) as usize).div_ceil(d) } else { 0 };
    let room = size as isize - i0; // taps t with i0 + t*d < size
    let hi = if room <= 0 { 0 } else { (room as usize).div_ceil(d).min(k) };
    (lo.min(hi), hi)
}

/// Output columns `[l, r)` whose whole kernel window is inside the input.
fn interior(out: usize, k: usize, s: usize, p: usize, d: usize, size: usize) -> (usize, usize) {
    let l = p.div_ceil(s).min(out);
    let span = (k - 1) * d;
    let r = if size + p < span + 1 { 0 } else { ((size + p - span - 1) / s + 1).min(out) };
    (l, r.max(l))
}

/// Split `units` rows into about `threads * 4` tasks of at least one row.
fn rows_per_task(units: usize, rows: usize) -> usize {
    let want = num_threads() * 4;
    units.div_ceil(want).clamp(1, rows.max(1))
}

// ---------------------------------------------------------------------------
// Dense conv
// ---------------------------------------------------------------------------

/// A conv (2-d, groups 1 or depthwise) with weights packed for the blocked kernels.
pub struct BlockedConv {
    /// dense: `[coutb][cinb][kh][kw][8 ic][8 oc]`; depthwise: `[cb][kh][kw][8]`.
    /// 64-byte aligned (a `Tensor`): the kernels load 32-byte weight vectors, and unaligned ones that split a cache
    /// line cost Zen 2 a second load.
    w: Tensor,
    /// `coutb * 8`, zero-padded.
    bias: Vec<f32>,
    pub cin: usize,
    pub cout: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    d: [usize; 2],
    depthwise: bool,
    /// Winograd F(2x2, 3x3) filters, for the 3x3 stride-1 convs that take it (see [`wino_fits`]).
    wino: Option<Tensor>,
    /// Dense groups (each a multiple of 8 channels in and out); 1 for ordinary convs.
    groups: usize,
    pub act: Act,
}

#[derive(Clone, Copy)]
struct Geo {
    cinb: usize,
    /// Input channels in use per block: 8, or fewer for a conv with under 8 inputs (a 3-channel stem), whose block's
    /// other lanes are zero and skipped.
    ci: usize,
    /// Input pixel stride and channel stride, in floats: 8 and 1 in the blocked layout; 1 and `h * w` for a stem reading
    /// its plain NCHW input directly (only with `ci` under 8, on the row tiler).
    pxs: usize,
    cs: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 2],
    d: [usize; 2],
}

/// Every `s`-th pixel of a blocked tensor, from the first: `[n, cb, (h-1)/s0+1, (w-1)/s1+1, 8]`.
fn subsample(x: &Blocked, s: [usize; 2]) -> Blocked {
    let (n, cb, h, w) = (x.n(), x.cb(), x.h(), x.w());
    let (oh, ow) = ((h - 1) / s[0] + 1, (w - 1) / s[1] + 1);
    let mut out = Tensor::empty([n, cb, oh, ow, CB]);
    let src = x.t.data();
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    parallel_for(n * cb, |plane| {
        // SAFETY: each task writes one output plane
        let dst = unsafe { std::slice::from_raw_parts_mut(op.get().add(plane * oh * ow * CB), oh * ow * CB) };
        let sp = &src[plane * h * w * CB..][..h * w * CB];
        for y in 0..oh {
            for xo in 0..ow {
                dst[(y * ow + xo) * CB..][..CB].copy_from_slice(&sp[(y * s[0] * w + xo * s[1]) * CB..][..CB]);
            }
        }
    });
    Blocked { t: out, c: x.c }
}

impl BlockedConv {
    /// `None` if the conv is not 2-d, or is grouped with groups that are neither depthwise
    /// nor whole channel blocks.
    pub fn new(weight: &Tensor, bias: &Tensor, p: &ConvParams, act: Act) -> Option<BlockedConv> {
        let wd = weight.dims();
        if wd.len() != 4 {
            return None;
        }
        let (cout, cin_g, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
        let depthwise = p.groups > 1 && cin_g == 1 && p.groups == cout;
        let block_groups = p.groups > 1 && !depthwise && cin_g % CB == 0 && (cout / p.groups) % CB == 0;
        if p.groups != 1 && !depthwise && !block_groups {
            return None;
        }
        let groups = if depthwise { 1 } else { p.groups };
        let cin = cin_g * p.groups;
        // per group: input blocks each output block reads
        let (coutb, cinb) = (cout.div_ceil(CB), cin_g.div_ceil(CB) * if depthwise { p.groups } else { 1 });
        let src = weight.data();
        let w = if depthwise {
            let mut w = vec![0.0f32; coutb * kh * kw * CB];
            for c in 0..cout {
                for t in 0..kh * kw {
                    w[((c / CB) * kh * kw + t) * CB + c % CB] = src[c * kh * kw + t];
                }
            }
            w
        } else {
            // [coutb][cinb of its group][kh][kw][8 ic][8 oc]; `i` indexes within the group
            let mut w = vec![0.0f32; coutb * cinb * kh * kw * CB * CB];
            let wp = SyncPtr(w.as_mut_ptr());
            crate::runtime::parallel::parallel_for(coutb, |ob| {
                for o in ob * CB..((ob + 1) * CB).min(cout) {
                    for i in 0..cin_g {
                        for t in 0..kh * kw {
                            let dst = (((ob * cinb + i / CB) * kh * kw + t) * CB + i % CB) * CB + o % CB;
                            // SAFETY: `dst` lies in output block `ob`'s span, written only by this task.
                            unsafe { *wp.get().add(dst) = src[(o * cin_g + i) * kh * kw + t] };
                        }
                    }
                }
            });
            w
        };
        let mut b = vec![0.0f32; coutb * CB];
        b[..cout].copy_from_slice(&bias.data()[..cout]);
        let (s2, p2, d2) = ([p.stride[1], p.stride[2]], [p.padding[1], p.padding[2]], [p.dilation[1], p.dilation[2]]);
        let wino = (wino_fits(cin, cout, [kh, kw], s2, p2, d2, p.groups) && !depthwise).then(|| {
            let u = wino_filters(src, cout, cin);
            let n = u.len();
            Tensor::from_vec(u, [n])
        });
        let w = {
            let n = w.len();
            Tensor::from_vec(w, [n])
        };
        Some(BlockedConv { w, bias: b, cin, cout, k: [kh, kw], s: s2, p: p2, d: d2, depthwise, wino, groups, act })
    }

    /// A dense conv with fewer than 8 inputs (a 3-channel stem, 1x1 included): runs blocked from plain input,
    /// reading only its channels of the one input block.
    pub fn small_cin_stem(&self) -> bool {
        self.cin < CB && !self.depthwise && self.groups == 1
    }

    /// Can [`BlockedConv::run_plain`] read this conv's plain input in place? Stems with 1 or 3 input channels: the
    /// kernel has exact-channel instances only for those (others read the zero lanes of a blocked input instead, which
    /// a plain input does not have).
    pub fn reads_plain(&self) -> bool {
        self.small_cin_stem() && (self.cin == 1 || self.cin == 3)
    }

    /// A [`BlockedConv::reads_plain`] stem on plain NCHW input, read in place (no conversion to the blocked layout):
    /// `act(conv(x) + bias + residual)`, blocked.
    pub fn run_plain(&self, x: &Tensor, residual: Option<&Blocked>) -> Blocked {
        self.run_plain_isa(kernel_isa(), x, residual)
    }

    pub(crate) fn run_plain_isa(&self, isa: Isa, x: &Tensor, residual: Option<&Blocked>) -> Blocked {
        assert!(self.reads_plain(), "run_plain: only for stems with 1 or 3 input channels");
        let d = x.dims();
        assert!(d.len() == 4 && d[1] == self.cin, "run_plain: expects [n, {}, h, w], got {d:?}", self.cin);
        let (n, h, w) = (d[0], d[2], d[3]);
        let (oh, ow) = self.out_hw(h, w);
        let coutb = self.cout.div_ceil(CB);
        if let Some(r) = residual {
            assert_eq!(r.dims(), [n, self.cout, oh, ow], "blocked conv: residual shape");
        }
        let mut out = Tensor::empty([n, coutb, oh, ow, CB]);
        let g = Geo { cinb: 1, ci: self.cin, pxs: 1, cs: h * w, h, w, oh, ow, k: self.k, s: self.s, p: self.p, d: self.d };
        let xp = crate::runtime::parallel::SyncConstPtr(x.as_ptr());
        let rp = crate::runtime::parallel::SyncConstPtr(residual.map_or(std::ptr::null(), |r| r.t.as_ptr()));
        let op = SyncPtr(out.data_mut().as_mut_ptr());
        let (wp, bp, act) = (crate::runtime::parallel::SyncConstPtr(self.w.data().as_ptr()), crate::runtime::parallel::SyncConstPtr(self.bias.as_ptr()), self.act);
        let ws_f = self.k[0] * self.k[1] * CB * CB;
        let per = coutb.div_ceil(2);
        let sets: Vec<(usize, usize)> = (0..per).map(|s| (s * coutb / per, (s + 1) * coutb / per)).collect();
        let nsets = sets.len();
        let rpt = rows_per_task(n * nsets * oh, oh);
        let chunks = oh.div_ceil(rpt);
        parallel_for(n * nsets * chunks, |t| {
            let ch = t % chunks;
            let (img, si) = (t / chunks / nsets, t / chunks % nsets);
            let (b0, b1) = sets[si];
            let (r0, r1) = (ch * rpt, ((ch + 1) * rpt).min(oh));
            let plane = oh * ow * CB;
            // SAFETY: each task writes rows r0..r1 of output blocks b0..b1 of one image; reads its image's channels.
            unsafe {
                let x_n = xp.get().add(img * self.cin * h * w);
                let o = op.get().add((img * coutb + b0) * plane);
                let r = offset_or_null(rp.get(), (img * coutb + b0) * plane);
                conv_entry(isa, &g, b1 - b0, x_n, wp.get().add(b0 * ws_f), ws_f, bp.get().add(b0 * CB), r, o, r0, r1, act);
            }
        });
        Blocked { t: out, c: self.cout }
    }

    /// Output spatial size for an `h x w` input.
    pub fn out_hw(&self, h: usize, w: usize) -> (usize, usize) {
        let o = |i: usize, a: usize| (i + 2 * self.p[a] - self.d[a] * (self.k[a] - 1) - 1) / self.s[a] + 1;
        (o(h, 0), o(w, 1))
    }

    /// `act(conv(x) + bias + residual)`.
    pub fn run(&self, x: &Blocked, residual: Option<&Blocked>) -> Blocked {
        self.run_isa(kernel_isa(), x, residual)
    }

    pub(crate) fn run_isa(&self, isa: Isa, x: &Blocked, residual: Option<&Blocked>) -> Blocked {
        // A strided 1x1 conv without padding is a stride-1 one on every s-th pixel: gathered once, its output rows
        // run as one span of full tiles. Row by row, a 14-pixel row was tiles of 6 + 6 + 1 + 1, the 1-pixel tiles
        // loading the weights for one pixel each (ResNet-50's downsampling convs; the Pi ran them at 13 GFLOP/s
        // against 32 for stride 1).
        if self.k == [1, 1] && self.p == [0, 0] && self.s != [1, 1] && !self.depthwise && self.groups == 1 && self.cin >= CB {
            return self.run_core(isa, &subsample(x, self.s), residual, [1, 1]);
        }
        self.run_core(isa, x, residual, self.s)
    }

    /// [`BlockedConv::run_isa`] at stride `s` (this conv's own, or 1 for a pre-subsampled input).
    fn run_core(&self, isa: Isa, x: &Blocked, residual: Option<&Blocked>, s: [usize; 2]) -> Blocked {
        assert_eq!(x.c, self.cin, "blocked conv: channel mismatch");
        let (n, h, w) = (x.n(), x.h(), x.w());
        let o = |i: usize, a: usize| (i + 2 * self.p[a] - self.d[a] * (self.k[a] - 1) - 1) / s[a] + 1;
        let (oh, ow) = (o(h, 0), o(w, 1));
        let coutb = self.cout.div_ceil(CB);
        if let Some(r) = residual {
            assert_eq!(r.dims(), [n, self.cout, oh, ow], "blocked conv: residual shape");
        }
        if let Some(u) = self.wino.as_ref().map(|t| t.data()) {
            if wino_wins(isa, self.cin, h, w) {
                return self.run_wino(isa, u, x, residual);
            }
        }
        let mut out = Tensor::empty([n, coutb, oh, ow, CB]);
        let cinb_g = if self.depthwise { x.cb() } else { x.cb() / self.groups };
        let ci = if self.cin < CB && !self.depthwise { self.cin } else { CB };
        let g = Geo { cinb: cinb_g, ci, pxs: CB, cs: 1, h, w, oh, ow, k: self.k, s, p: self.p, d: self.d };
        let xp = crate::runtime::parallel::SyncConstPtr(x.t.as_ptr());
        let rp = crate::runtime::parallel::SyncConstPtr(residual.map_or(std::ptr::null(), |r| r.t.as_ptr()));
        let op = SyncPtr(out.data_mut().as_mut_ptr());
        let (wp, bp, act) = (crate::runtime::parallel::SyncConstPtr(self.w.data().as_ptr()), crate::runtime::parallel::SyncConstPtr(self.bias.as_ptr()), self.act);
        if self.depthwise {
            let rpt = rows_per_task(n * coutb * oh, oh);
            let chunks = oh.div_ceil(rpt);
            parallel_for(n * coutb * chunks, |t| {
                let (plane, ch) = (t / chunks, t % chunks);
                let blk = plane % coutb;
                let (r0, r1) = (ch * rpt, ((ch + 1) * rpt).min(oh));
                // SAFETY: each task writes its own rows of one output plane.
                unsafe {
                    dw_entry(isa, &g, xp.get().add(plane * h * w * CB), wp.get().add(blk * g.k[0] * g.k[1] * CB), bp.get().add(blk * CB), offset_or_null(rp.get(), plane * oh * ow * CB), op.get().add(plane * oh * ow * CB), r0, r1, act)
                }
            });
            return Blocked { t: out, c: self.cout };
        }
        // Filter sets of 2 blocks (16 output channels; the last may have 1). Wider sets would
        // need more than 16 vector registers for the 6-pixel tile and spill.
        // sets never straddle a group: (first block, end block, first input block)
        let coutb_g = coutb / self.groups;
        let per_group = coutb_g.div_ceil(2);
        let sets: Vec<(usize, usize, usize)> = (0..self.groups)
            .flat_map(|grp| (0..per_group).map(move |s| (grp * coutb_g + s * coutb_g / per_group, grp * coutb_g + (s + 1) * coutb_g / per_group, grp * cinb_g)))
            .collect();
        let nsets = sets.len();
        let ws_f = g.cinb * g.k[0] * g.k[1] * CB * CB;
        // 1x1 stride-1 convs whose input is far bigger than L2: block the pixels so every
        // filter set reuses an L2-resident slice of the input (otherwise each set streams the
        // whole input from L3/DRAM again).
        let in_bytes = h * w * g.cinb * CB * 4;
        if g.k == [1, 1] && g.p == [0, 0] && g.s == [1, 1] && self.groups == 1 && g.ci == CB && in_bytes > 512 * 1024 {
            let hw = h * w;
            let chunk = ((96 * 1024) / (g.cinb * CB * 4) / 6 * 6).max(24);
            let chunks = hw.div_ceil(chunk);
            parallel_for(n * chunks, |t| {
                let (img, ch) = (t / chunks, t % chunks);
                let (p0, p1) = (ch * chunk, ((ch + 1) * chunk).min(hw));
                let plane = hw * CB;
                for &(b0, b1, _) in &sets {
                    // SAFETY: each task writes pixels p0..p1 of every output block of one image.
                    unsafe {
                        let x_n = xp.get().add((img * g.cinb) * plane + p0 * CB);
                        let o = op.get().add((img * coutb + b0) * plane + p0 * CB);
                        let r = offset_or_null(rp.get(), (img * coutb + b0) * plane + p0 * CB);
                        pw_entry(isa, &g, b1 - b0, x_n, wp.get().add(b0 * ws_f), ws_f, bp.get().add(b0 * CB), r, o, p1 - p0, act);
                    }
                }
            });
            return Blocked { t: out, c: self.cout };
        }
        // Small feature maps (7x7): most columns are edge columns, which the row tiler
        // runs one pixel at a time. Instead zero-pad the input once and tile the flattened
        // output pixels across row boundaries, so almost every tile is 6 pixels wide.
        // With FMA (Zen 2) the flat tiles also beat the row tiler on big maps: 101 vs 57 GFLOP/s per core on 64->64 56x56
        // (the row tiler is the faster one on AVX without FMA, by about 10%).
        // (unpadded stride-1 convs too with FMA: 56 -> ~100 GFLOP/s per core; they need no copy)
        let flat = g.s == [1, 1] && self.groups == 1 && ((g.p != [0, 0] && ow < 10) || (isa == Isa::Avx2Fma && g.k != [1, 1]));
        if flat {
            let (hp, wpd) = (h + 2 * g.p[0], w + 2 * g.p[1]);
            let planes = n * g.cinb;
            let padded = if g.p != [0, 0] {
                let mut padded = vec![0.0f32; planes * hp * wpd * CB];
                let src = x.t.data();
                for pl in 0..planes {
                    for r in 0..h {
                        let d = ((pl * hp + r + g.p[0]) * wpd + g.p[1]) * CB;
                        let s0 = (pl * h + r) * w * CB;
                        padded[d..d + w * CB].copy_from_slice(&src[s0..s0 + w * CB]);
                    }
                }
                Some(padded)
            } else {
                None
            };
            let gp = Geo { h: hp, w: wpd, p: [0, 0], ..g };
            let pp = crate::runtime::parallel::SyncConstPtr(padded.as_ref().map_or(x.t.as_ptr(), |v| v.as_ptr()));
            let rpt = rows_per_task(n * nsets * oh, oh);
            let chunks = oh.div_ceil(rpt);
            parallel_for(n * nsets * chunks, |t| {
                let ch = t % chunks;
                let (img, si) = (t / chunks / nsets, t / chunks % nsets);
                let (b0, b1, _) = sets[si];
                let (r0, r1) = (ch * rpt, ((ch + 1) * rpt).min(oh));
                let plane = oh * ow * CB;
                // SAFETY: each task writes pixels of rows r0..r1 of output blocks b0..b1 of one image.
                unsafe {
                    let x_n = pp.get().add(img * g.cinb * hp * wpd * CB);
                    let o = op.get().add((img * coutb + b0) * plane);
                    let r = offset_or_null(rp.get(), (img * coutb + b0) * plane);
                    flat_entry(isa, &gp, b1 - b0, x_n, wp.get().add(b0 * ws_f), ws_f, bp.get().add(b0 * CB), r, o, r0 * ow, r1 * ow, act);
                }
            });
            return Blocked { t: out, c: self.cout };
        }
        let rpt = rows_per_task(n * nsets * oh, oh);
        let chunks = oh.div_ceil(rpt);
        parallel_for(n * nsets * chunks, |t| {
            let ch = t % chunks;
            let (img, si) = (t / chunks / nsets, t / chunks % nsets);
            let (b0, b1, ib0) = sets[si];
            let (r0, r1) = (ch * rpt, ((ch + 1) * rpt).min(oh));
            let plane = oh * ow * CB;
            // SAFETY: each task writes rows r0..r1 of output blocks b0..b1 of one image.
            unsafe {
                let x_n = xp.get().add((img * cinb_g * self.groups + ib0) * h * w * CB);
                let o = op.get().add((img * coutb + b0) * plane);
                let r = offset_or_null(rp.get(), (img * coutb + b0) * plane);
                let (w0, bias0) = (wp.get().add(b0 * ws_f), bp.get().add(b0 * CB));
                conv_entry(isa, &g, b1 - b0, x_n, w0, ws_f, bias0, r, o, r0, r1, act);
            }
        });
        Blocked { t: out, c: self.cout }
    }
}

/// Dispatch on the filter-set size (1 or 2 blocks of 8 output channels).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_set<V: V8>(g: &Geo, fsz: usize, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, r0: usize, r1: usize, act: Act) {
    // the 1x1 kernels read whole input blocks: stems (fewer channels, maybe plain input) take the row tiler below
    if g.k == [1, 1] && g.p == [0, 0] && g.ci == CB {
        return match fsz {
            2 => pw_rows::<V, 2>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
            _ => pw_rows::<V, 1>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
        };
    }
    // C: input channels per block that are read (stems with 1 or 3 inputs skip the zero lanes)
    match (fsz, g.ci) {
        (2, 3) => conv_rows::<V, 2, 3>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
        (_, 3) => conv_rows::<V, 1, 3>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
        (2, 1) => conv_rows::<V, 2, 1>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
        (_, 1) => conv_rows::<V, 1, 1>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
        (2, _) => conv_rows::<V, 2, 8>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
        _ => conv_rows::<V, 1, 8>(g, x_n, w0, ws_f, bias, res, out, r0, r1, act),
    }
}
/// `count` pixels of a stride-1 1x1 conv (pointers already at the first pixel).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pw_pixels<V: V8>(g: &Geo, fsz: usize, x: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, count: usize, act: Act) {
    assert!(res.is_null() || !std::ptr::eq(res, out), "pw: residual must not be the output (partial sums are kept there)");
    let a = PwArgs { cinb: g.cinb, xs_icb: g.h * g.w * CB, w0, ws_f, os_f: g.oh * g.ow * CB, bias, res, out, act };
    match fsz {
        2 => pw_span::<V, 2, 8>(&a, x, 0, count, CB as isize),
        _ => pw_span::<V, 1, 8>(&a, x, 0, count, CB as isize),
    }
}
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn flat_set<V: V8>(g: &Geo, fsz: usize, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, p0: usize, p1: usize, act: Act) {
    match fsz {
        2 => conv_flat::<V, 2>(g, x_n, w0, ws_f, bias, res, out, p0, p1, act),
        _ => conv_flat::<V, 1>(g, x_n, w0, ws_f, bias, res, out, p0, p1, act),
    }
}
isa_entry!(flat_entry, flat_set, (g: &Geo, fsz: usize, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, p0: usize, p1: usize, act: Act));
isa_entry!(pw_entry, pw_pixels, (g: &Geo, fsz: usize, x: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, count: usize, act: Act));
isa_entry!(conv_entry, conv_set, (g: &Geo, fsz: usize, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, r0: usize, r1: usize, act: Act));
isa_entry!(dw_entry, dw_rows, (g: &Geo, x: *const f32, w: *const f32, bias: *const f32, res: *const f32, out: *mut f32, r0: usize, r1: usize, act: Act));
isa_entry!(pool_entry, pool_rows, (src: *const f32, dst: *mut f32, h: usize, w: usize, ow: usize, k: [usize; 2], s: [usize; 2], pd: [usize; 2], r0: usize, r1: usize));

#[inline(always)]
unsafe fn offset_or_null(p: *const f32, off: usize) -> *const f32 {
    if p.is_null() {
        p
    } else {
        p.add(off)
    }
}

/// Rows `r0..r1` of `F` consecutive output blocks for one image. Input channel blocks are the
/// outer loop, so one block's weights (`F * kh * kw * 64` floats) stay in L1 across all rows;
/// partial sums live in the (L1-resident) output rows between blocks.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_rows<V: V8, const F: usize, const C: usize>(g: &Geo, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, r0: usize, r1: usize, act: Act) {
    let (kh, kw) = (g.k[0], g.k[1]);
    let os_f = g.oh * g.ow * CB;
    let pxs = if C == 8 { CB } else { g.pxs }; // input pixel stride (compile-time for full blocks)
    let xs_kw = (g.d[1] * pxs) as isize;
    let xs_kh = (g.d[0] * g.w * pxs) as isize;
    let row_px = (g.w * pxs) as isize;
    let (il, ir) = interior(g.ow, kw, g.s[1], g.p[1], g.d[1], g.w);
    // Rows whose kernel window is fully inside the input.
    let (rl, rr) = interior(g.oh, kh, g.s[0], g.p[0], g.d[0], g.h);
    let (ra, rb) = (r0.max(rl), r1.min(rr).max(r0.max(rl)));
    let px = |c: usize| (c * g.s[1]) as isize - g.p[1] as isize;
    let py = |r: usize| (r * g.s[0]) as isize - g.p[0] as isize;
    for icb in 0..g.cinb {
        let (first, last) = (icb == 0, icb + 1 == g.cinb);
        let xb = x_n.add(icb * g.h * g.w * CB);
        let wb = w0.add(icb * kh * kw * CB * CB);
        let t = Taps { xs_kh, xs_kw, kw, ws_f, os_f, bias, res, out, first, last, act, cs: g.cs as isize };
        let span = |x0: *const f32, xs_px: isize, o0: usize, os_px: usize, count: usize, kh_n: usize, kw_lo: usize, kw_hi: usize, w_row: *const f32| {
            conv_span::<V, F, C>(&t, x0, xs_px, o0, os_px, count, kh_n, kw_lo, kw_hi, w_row)
        };
        for r in r0..r1 {
            let (kh_lo, kh_hi) = tap_range(py(r), kh, g.d[0], g.h);
            let x_row = xb.wrapping_offset((py(r) + (kh_lo * g.d[0]) as isize) * row_px);
            let w_row = wb.add(kh_lo * kw * CB * CB);
            // Interior columns of every row, tiled along the row.
            span(x_row.wrapping_offset(px(il) * pxs as isize), (g.s[1] * pxs) as isize, (r * g.ow + il) * CB, CB, ir - il, kh_hi - kh_lo, 0, kw, w_row);
            // Edge columns of rows clipped at the top or bottom: one pixel at a time.
            if r < ra || r >= rb {
                for c in (0..il).chain(ir..g.ow) {
                    let (lo, hi) = tap_range(px(c), kw, g.d[1], g.w);
                    span(x_row.wrapping_offset(px(c) * pxs as isize), 0, (r * g.ow + c) * CB, CB, 1, kh_hi - kh_lo, lo, hi, w_row);
                }
            }
        }
        // Edge columns of the unclipped rows, tiled down the column (same window for each).
        if ra < rb {
            for c in (0..il).chain(ir..g.ow) {
                let (lo, hi) = tap_range(px(c), kw, g.d[1], g.w);
                let x0 = xb.wrapping_offset(py(ra) * row_px + px(c) * pxs as isize);
                span(x0, (g.s[0] * g.w * pxs) as isize, (ra * g.ow + c) * CB, g.ow * CB, rb - ra, kh, lo, hi, wb);
            }
        }
    }
}

/// Output pixels `p0..p1` (flattened over rows) of `F` output blocks, on an input that is
/// already zero-padded (`g.p == 0`, stride 1), so every tap of every pixel is in bounds.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_flat<V: V8, const F: usize>(g: &Geo, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, p0: usize, p1: usize, act: Act) {
    let (kh, kw) = (g.k[0], g.k[1]);
    let os_f = g.oh * g.ow * CB;
    let xs_kw = (g.d[1] * CB) as isize;
    let xs_kh = (g.d[0] * g.w * CB) as isize;
    let in_off = |px: usize| (((px / g.ow) * g.w + px % g.ow) * CB) as isize;
    for icb in 0..g.cinb {
        let (first, last) = (icb == 0, icb + 1 == g.cinb);
        let xb = x_n.add(icb * g.h * g.w * CB);
        let wb = w0.add(icb * kh * kw * CB * CB);
        let t = Taps { xs_kh, xs_kw, kw, ws_f, os_f, bias, res, out, first, last, act, cs: 1 };
        let mut i = p0;
        while i + 6 <= p1 {
            let offs: [isize; 6] = std::array::from_fn(|k| in_off(i + k) - in_off(i));
            conv_tile_off::<V, F, 6, 1>(&t, xb.offset(in_off(i)), &offs, kh, wb, i * CB);
            i += 6;
        }
        if i + 3 <= p1 {
            let offs: [isize; 3] = std::array::from_fn(|k| in_off(i + k) - in_off(i));
            conv_tile_off::<V, F, 3, 2>(&t, xb.offset(in_off(i)), &offs, kh, wb, i * CB);
            i += 3;
        }
        while i < p1 {
            conv_tile_off::<V, F, 1, 4>(&t, xb.offset(in_off(i)), &[0], kh, wb, i * CB);
            i += 1;
        }
    }
}

/// Like [`conv_tile`] for contiguous output pixels whose inputs sit at arbitrary offsets
/// `offs` from `x` (all taps in bounds).
#[inline(always)]
unsafe fn conv_tile_off<V: V8, const F: usize, const P: usize, const S: usize>(t: &Taps, x: *const f32, offs: &[isize; P], kh: usize, w: *const f32, o: usize) {
    let out = t.out.add(o);
    // two-level sum, as in conv_tile
    let mut acc = [[[V::zero(); F]; P]; S];
    let px: [*const f32; P] = std::array::from_fn(|p| x.offset(offs[p]));
    for i in 0..kh {
        for j in 0..t.kw {
            let tap = i as isize * t.xs_kh + j as isize * t.xs_kw;
            let wp = w.add((i * t.kw + j) * CB * CB);
            for c0 in (0..CB).step_by(S) {
                for (sidx, acs) in acc.iter_mut().enumerate() {
                    let c = c0 + sidx;
                    let mut wv = [V::zero(); F];
                    for (f, v) in wv.iter_mut().enumerate() {
                        *v = V::ld(wp.add(f * t.ws_f + c * CB));
                    }
                    for (p, a) in acs.iter_mut().enumerate() {
                        let b = V::splat(px[p].offset(tap + c as isize));
                        for (f, v) in a.iter_mut().enumerate() {
                            *v = V::fma(b, wv[f], *v);
                        }
                    }
                }
            }
        }
    }
    for p in 0..P {
        for f in 0..F {
            let mut v = acc[0][p][f];
            for sidx in 1..S {
                v = V::add(v, acc[sidx][p][f]);
            }
            let off = f * t.os_f + p * CB;
            v = V::add(if t.first { V::ld(t.bias.add(f * CB)) } else { V::ld(out.add(off)) }, v);
            if t.last {
                if !t.res.is_null() {
                    v = V::add(v, V::ld(t.res.add(o + off)));
                }
                v = v.act(t.act);
            }
            v.st(out.add(off));
        }
    }
}

/// Per-input-block constants shared by every tile of [`conv_rows`].
struct Taps {
    /// input channel stride (1 in the blocked layout; used only with fewer than 8 channels)
    cs: isize,
    xs_kh: isize,
    xs_kw: isize,
    kw: usize,
    ws_f: usize,
    os_f: usize,
    bias: *const f32,
    res: *const f32,
    out: *mut f32,
    first: bool,
    last: bool,
    act: Act,
}

/// `count` pixels spaced `xs_px` apart in the input and `os_px` in the output, all with the
/// same kernel window: 6-wide tiles, then 3, then singles.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_span<V: V8, const F: usize, const C: usize>(t: &Taps, x0: *const f32, xs_px: isize, o0: usize, os_px: usize, count: usize, kh_n: usize, kw_lo: usize, kw_hi: usize, w_row: *const f32) {
    let mut i = 0;
    // Full tiles get a compile-time pixel stride for the common strides 1 and 2: the six
    // broadcast addresses become immediate offsets of one register (~20% faster on AVX).
    macro_rules! tile {
        ($p:literal, $xs:expr) => {{
            let o = o0 + i * os_px;
            conv_tile::<V, F, $p, { $xs }, { if $p >= 6 { 1 } else if $p >= 3 { 2 } else { 4 } }, C>(x0.wrapping_offset(i as isize * xs_px), xs_px, t.xs_kh, t.xs_kw, kh_n, kw_lo, kw_hi, w_row, t.ws_f, t.kw, t.out.add(o), os_px, t.os_f, t.bias, offset_or_null(t.res, o), t.first, t.last, t.act, t.cs);
            i += $p;
        }};
    }
    const S1: isize = CB as isize;
    const S2: isize = 2 * CB as isize;
    match xs_px {
        S1 => {
            while i + 6 <= count {
                tile!(6, S1);
            }
        }
        S2 => {
            while i + 6 <= count {
                tile!(6, S2);
            }
        }
        _ => {
            while i + 6 <= count {
                tile!(6, 0);
            }
        }
    }
    if i + 3 <= count {
        tile!(3, 0);
    }
    while i < count {
        tile!(1, 0);
    }
}

/// `P` output pixels x `F` output blocks, accumulated in registers over one input block.
/// `x` points at kernel tap (kh_lo, kw = 0) of the first pixel (possibly outside the
/// buffer; only taps in `kw_lo..kw_hi` are read).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_tile<V: V8, const F: usize, const P: usize, const XS: isize, const S: usize, const C: usize>(
    x: *const f32,
    xs_px: isize,
    xs_kh: isize,
    xs_kw: isize,
    kh_n: usize,
    kw_lo: usize,
    kw_hi: usize,
    w: *const f32,
    ws_f: usize,
    kw: usize,
    out: *mut f32,
    os_px: usize,
    os_f: usize,
    bias: *const f32,
    res: *const f32,
    first: bool,
    last: bool,
    act: Act,
    cs: isize,
) {
    // input channel stride: 1 in the blocked layout (full blocks); plain NCHW stems pass h * w
    let cs = if C == 8 { 1 } else { cs };
    // pixel stride: compile-time when XS != 0
    let xs_px = if XS != 0 { XS } else { xs_px };
    // Small tiles have too few accumulators to hide the add latency, so the channel sum is
    // split over S independent chains (channels c, c+S, ...) and combined once at the end.
    // Two-level sum: this input block's taps in a fresh chain (8 * kh * kw terms), then added to the running total
    // (bias first). One chain over all `cin * kh * kw` terms lost up to 2x accuracy on deep convs (AlexNet).
    let mut acc = [[[V::zero(); F]; P]; S];
    for i in 0..kh_n {
        for j in kw_lo..kw_hi {
            let xp = x.wrapping_offset(i as isize * xs_kh + j as isize * xs_kw);
            let wp = w.add((i * kw + j) * CB * CB);
            // Weights in registers, inputs streamed: P*F accumulators + F weights + 1
            // broadcast (15 of 16 registers for 6 x 2).
            for c0 in (0..C).step_by(S) {
                for (sidx, acs) in acc.iter_mut().enumerate() {
                    let c = c0 + sidx;
                    if c >= C {
                        break; // C under 8 (a stem): no lanes past it
                    }
                    let mut wv = [V::zero(); F];
                    for (f, v) in wv.iter_mut().enumerate() {
                        *v = V::ld(wp.add(f * ws_f + c * CB));
                    }
                    for (p, a) in acs.iter_mut().enumerate() {
                        let b = V::splat(xp.wrapping_offset(p as isize * xs_px + c as isize * cs));
                        for (f, v) in a.iter_mut().enumerate() {
                            *v = V::fma(b, wv[f], *v);
                        }
                    }
                }
            }
        }
    }
    let at = |p: usize, f: usize| f * os_f + p * os_px;
    let mut v = sum_chains(&acc);
    if first {
        add_at(&mut v, bias, |_, f| f * CB);
    } else {
        add_at(&mut v, out as *const f32, at);
    }
    if last {
        if !res.is_null() {
            add_res(&mut v, res, at);
        }
        act_all(&mut v, act);
    }
    for p in 0..P {
        for f in 0..F {
            v[p][f].st(out.add(at(p, f)));
        }
    }
}

// ---------------------------------------------------------------------------
// Pointwise (1x1, no padding) conv: GEMM-like, every input block summed in registers
// ---------------------------------------------------------------------------

/// Rows `r0..r1` of `F` output blocks of a 1x1 conv. Stride 1 runs the rows as one long span
/// of pixels; other strides go row by row.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pw_rows<V: V8, const F: usize>(g: &Geo, x_n: *const f32, w0: *const f32, ws_f: usize, bias: *const f32, res: *const f32, out: *mut f32, r0: usize, r1: usize, act: Act) {
    let (xs_icb, os_f) = (g.h * g.w * CB, g.oh * g.ow * CB);
    assert!(res.is_null() || !std::ptr::eq(res, out), "pw: residual must not be the output (partial sums are kept there)");
    let pw = PwArgs { cinb: g.cinb, xs_icb, w0, ws_f, os_f, bias, res, out, act };
    if g.s == [1, 1] {
        // output pixel i reads input pixel i
        pw_span::<V, F, 8>(&pw, x_n.add(r0 * g.w * CB), r0 * g.ow * CB, (r1 - r0) * g.ow, CB as isize);
    } else {
        for r in r0..r1 {
            let x_row = x_n.add(r * g.s[0] * g.w * CB);
            let xs = (g.s[1] * CB) as isize;
            if xs == 2 * CB as isize {
                pw_span::<V, F, 16>(&pw, x_row, r * g.ow * CB, g.ow, xs);
            } else {
                pw_span::<V, F, 0>(&pw, x_row, r * g.ow * CB, g.ow, xs);
            }
        }
    }
}

struct PwArgs {
    cinb: usize,
    xs_icb: usize,
    w0: *const f32,
    ws_f: usize,
    os_f: usize,
    bias: *const f32,
    res: *const f32,
    out: *mut f32,
    act: Act,
}

#[inline(always)]
unsafe fn pw_span<V: V8, const F: usize, const XS: isize>(a: &PwArgs, x0: *const f32, o0: usize, count: usize, xs_px: isize) {
    let mut i = 0;
    while i + 6 <= count {
        pw_tile::<V, F, 6, XS, 1>(a, x0.offset(i as isize * xs_px), xs_px, o0 + i * CB);
        i += 6;
    }
    if i + 3 <= count {
        pw_tile::<V, F, 3, XS, 2>(a, x0.offset(i as isize * xs_px), xs_px, o0 + i * CB);
        i += 3;
    }
    while i < count {
        pw_tile::<V, F, 1, XS, 4>(a, x0.offset(i as isize * xs_px), xs_px, o0 + i * CB);
        i += 1;
    }
}

/// `P` pixels x `F` output blocks of a 1x1 conv, summed over every input block in registers
/// (`S` independent chains for small tiles), then bias + residual + activation, stored once.
#[inline(always)]
unsafe fn pw_tile<V: V8, const F: usize, const P: usize, const XS: isize, const S: usize>(a: &PwArgs, x: *const f32, xs_px: isize, o: usize) {
    let xs_px = if XS != 0 { XS } else { xs_px };
    // Two-level sum: a fresh chain per 8 input blocks (64 channels), added to a running total (bias first). One chain
    // over every input channel (up to 2048 in Winograd's GEMMs) cost ResNet-18 ~1.4x its error vs float64. The total
    // lives in this tile's own output, not in registers: P*F more vectors than there are registers would be spilled
    // to the stack, and on the main thread (stack at a random offset in its page) the spills alias the streamed
    // buffers mod 4 KB: Winograd's GEMMs ran 1.4x slower in some processes (Ivy Bridge).
    const FOLD: usize = 8;
    // Chunks of FOLD blocks, the fold after each chunk's loop: with the fold under a branch inside the block loop,
    // some builds (the library; the engine without LTO) kept all accumulators on the stack, stored and reloaded
    // around every block: small 1x1 convs 18% slower (Ivy Bridge). Same sums in the same order.
    for k0 in (0..a.cinb).step_by(FOLD) {
        let mut acc = [[[V::zero(); F]; P]; S];
        for icb in k0..(k0 + FOLD).min(a.cinb) {
            let xp = x.add(icb * a.xs_icb);
            let wp = a.w0.add(icb * CB * CB);
            if V::PREFETCH && P == 6 {
                // the next tile's input lines of this block (8 planes are read at once: too many streams for the
                // hardware prefetcher on Zen 2)
                #[cfg(target_arch = "x86_64")]
                {
                    // 6 pixels at stride xs_px floats: 3 lines at stride 1, 6 at stride 2
                    let lines = ((6 * xs_px as usize * 4).div_ceil(64)).min(6);
                    for l in 0..lines {
                        std::arch::x86_64::_mm_prefetch(xp.offset(6 * xs_px + l as isize * 16) as *const i8, std::arch::x86_64::_MM_HINT_T0);
                    }
                }
            }
            for c0 in (0..CB).step_by(S) {
                for (sidx, acs) in acc.iter_mut().enumerate() {
                    let c = c0 + sidx;
                    let mut wv = [V::zero(); F];
                    for (f, v) in wv.iter_mut().enumerate() {
                        *v = V::ld(wp.add(f * a.ws_f + c * CB));
                    }
                    for (p, ac) in acs.iter_mut().enumerate() {
                        let b = V::splat(xp.offset(p as isize * xs_px + c as isize));
                        for (f, v) in ac.iter_mut().enumerate() {
                            *v = V::fma(b, wv[f], *v);
                        }
                    }
                }
            }
        }
        let at = |p: usize, f: usize| o + f * a.os_f + p * CB;
        let mut v = sum_chains(&acc);
        if k0 > 0 {
            add_at(&mut v, a.out as *const f32, at);
        } else {
            add_at(&mut v, a.bias, |_, f| f * CB);
        }
        if k0 + FOLD >= a.cinb {
            if !a.res.is_null() {
                add_res(&mut v, a.res, at);
            }
            act_all(&mut v, a.act);
        }
        for p in 0..P {
            for f in 0..F {
                v[p][f].st(a.out.add(at(p, f)));
            }
        }
    }
}

// Tile epilogues, each step one pass over the tile with its condition tested once outside it. Tested per vector
// (as `if first { .. } else { .. }`, `if !res.is_null()`, `v.act(act)` inside the loop) the result depended on whether
// LLVM unswitched it, which differed between builds: one Winograd build ran an `act` jump table per vector (3x3 conv
// 10% slower). The same operations on each vector in the same order either way.

/// The S chains of each accumulator, summed in chain order.
#[inline(always)]
unsafe fn sum_chains<V: V8, const F: usize, const P: usize, const S: usize>(acc: &[[[V; F]; P]; S]) -> [[V; F]; P] {
    let mut v = acc[0];
    for chain in &acc[1..] {
        for p in 0..P {
            for f in 0..F {
                v[p][f] = V::add(v[p][f], chain[p][f]);
            }
        }
    }
    v
}

/// `v[p][f] = src[at(p, f)] + v[p][f]`.
#[inline(always)]
unsafe fn add_at<V: V8, const F: usize, const P: usize>(v: &mut [[V; F]; P], src: *const f32, at: impl Fn(usize, usize) -> usize) {
    for p in 0..P {
        for f in 0..F {
            v[p][f] = V::add(V::ld(src.add(at(p, f))), v[p][f]);
        }
    }
}

/// `v[p][f] = v[p][f] + src[at(p, f)]` (the residual: the original operand order).
#[inline(always)]
unsafe fn add_res<V: V8, const F: usize, const P: usize>(v: &mut [[V; F]; P], src: *const f32, at: impl Fn(usize, usize) -> usize) {
    for p in 0..P {
        for f in 0..F {
            v[p][f] = V::add(v[p][f], V::ld(src.add(at(p, f))));
        }
    }
}

/// Activation on the whole tile: one `match`, each arm a loop with the activation known.
#[inline(always)]
unsafe fn act_all<V: V8, const F: usize, const P: usize>(v: &mut [[V; F]; P], act: Act) {
    macro_rules! each {
        ($a:expr) => {
            for row in v.iter_mut() {
                for x in row.iter_mut() {
                    *x = x.act($a);
                }
            }
        };
    }
    match act {
        Act::None => {}
        Act::Relu => each!(Act::Relu),
        Act::Relu6 => each!(Act::Relu6),
        Act::LeakyRelu(s) => each!(Act::LeakyRelu(s)),
    }
}

// ---------------------------------------------------------------------------
// Depthwise conv
// ---------------------------------------------------------------------------

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_rows<V: V8>(g: &Geo, x: *const f32, w: *const f32, bias: *const f32, res: *const f32, out: *mut f32, r0: usize, r1: usize, act: Act) {
    const P: usize = 4;
    let (kh, kw) = (g.k[0], g.k[1]);
    let (il, ir) = interior(g.ow, kw, g.s[1], g.p[1], g.d[1], g.w);
    let bv = V::ld(bias);
    for r in r0..r1 {
        let ih0 = (r * g.s[0]) as isize - g.p[0] as isize;
        let (kh_lo, kh_hi) = tap_range(ih0, kh, g.d[0], g.h);
        let px = |c: usize| (c * g.s[1]) as isize - g.p[1] as isize;
        let tile = |c: usize, n: usize, lo: usize, hi: usize| dw_tile::<V>(g, x, w, bv, res, out, r, ih0, kh_lo, kh_hi, c, n, lo, hi, act);
        for c in (0..il).chain(ir..g.ow) {
            let (lo, hi) = tap_range(px(c), kw, g.d[1], g.w);
            tile(c, 1, lo, hi);
        }
        let mut c = il;
        // 3x3 stride 1: 8-pixel tiles that load each input vector once per kernel row (same sums, same order). Measured
        // 1.3-1.7x on Zen 2 and up to 1.4x on Ivy Bridge; at stride 2 they were slower (Zen 2 8.1 -> 6.8 GFLOP/s), so not there.
        if kw == 3 && g.d[1] == 1 && g.s[1] == 1 {
            while c + 8 <= ir {
                dw_tile3::<V, 8, 1>(g, x, w, bv, res, out, r, ih0, kh_lo, kh_hi, c, act);
                c += 8;
            }
        }
        while c < ir {
            let n = P.min(ir - c);
            tile(c, n, 0, kw);
            c += n;
        }
    }
}

/// `P` interior depthwise output pixels `c..c+P` of row `r` for a 3-wide kernel at stride `S`: per kernel row, each of
/// the `(P-1)*S + 3` input vectors is loaded once and fed to every tap that reads it. Each output's sum runs over the
/// taps in the same order as [`dw_tile`] (rows, then columns), so the results are identical.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_tile3<V: V8, const P: usize, const S: usize>(g: &Geo, x: *const f32, w: *const f32, bv: V, res: *const f32, out: *mut f32, r: usize, ih0: isize, kh_lo: usize, kh_hi: usize, c: usize, act: Act) {
    let x0 = (c * S) as isize - g.p[1] as isize;
    let mut acc = [bv; P];
    for i in kh_lo..kh_hi {
        let row = x.wrapping_offset((ih0 + (i * g.d[0]) as isize) * (g.w * CB) as isize + x0 * CB as isize);
        let wv = [V::ld(w.add(i * 3 * CB)), V::ld(w.add((i * 3 + 1) * CB)), V::ld(w.add((i * 3 + 2) * CB))];
        // q: input column from x0; output p reads columns p*S + j. For a fixed p, q rises with j, so the taps stay in order.
        let mut q = 0;
        while q < (P - 1) * S + 3 {
            let xv = V::ld(row.wrapping_offset((q * CB) as isize));
            let mut j = 0;
            while j < 3 {
                if q >= j && (q - j) % S == 0 && (q - j) / S < P {
                    let p = (q - j) / S;
                    acc[p] = V::fma(xv, wv[j], acc[p]);
                }
                j += 1;
            }
            q += 1;
        }
    }
    for (p, a) in acc.iter().enumerate() {
        let o = (r * g.ow + c + p) * CB;
        let mut v = *a;
        if !res.is_null() {
            v = V::add(v, V::ld(res.add(o)));
        }
        v.act(act).st(out.add(o));
    }
}

/// Up to 4 depthwise output pixels `c..c+n` of row `r`, kernel columns `lo..hi`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dw_tile<V: V8>(g: &Geo, x: *const f32, w: *const f32, bv: V, res: *const f32, out: *mut f32, r: usize, ih0: isize, kh_lo: usize, kh_hi: usize, c: usize, n: usize, lo: usize, hi: usize, act: Act) {
    const P: usize = 4;
    let kw = g.k[1];
    let px = |c: usize| (c * g.s[1]) as isize - g.p[1] as isize;
    let mut acc = [bv; P];
    for i in kh_lo..kh_hi {
        let row = x.wrapping_offset((ih0 + (i * g.d[0]) as isize) * (g.w * CB) as isize);
        for j in lo..hi {
            let wv = V::ld(w.add((i * kw + j) * CB));
            for (p, a) in acc.iter_mut().enumerate().take(n) {
                let xp = row.wrapping_offset((px(c + p) + (j * g.d[1]) as isize) * CB as isize);
                *a = V::fma(V::ld(xp), wv, *a);
            }
        }
    }
    for (p, a) in acc.iter().enumerate().take(n) {
        let o = (r * g.ow + c + p) * CB;
        let mut v = *a;
        if !res.is_null() {
            v = V::add(v, V::ld(res.add(o)));
        }
        v.act(act).st(out.add(o));
    }
}

// ---------------------------------------------------------------------------
// Pooling
// ---------------------------------------------------------------------------

crate::multiversion! {
    fn scale8(x: &mut [f32], s: &[f32]) {
        let s: [f32; 8] = s.try_into().unwrap();
        for px in x.chunks_exact_mut(8) {
            for l in 0..8 {
                px[l] *= s[l];
            }
        }
    }
}

/// `x[n][c][..] *= s[n or 0][c]` (squeeze-and-excitation gating) without leaving the blocked
/// layout. `s` holds `c` values (shared by every image) or `n * c`. In place when `x` is
/// the only owner of its buffer.
pub fn channel_scale(mut x: Blocked, s: &[f32]) -> Blocked {
    let (n, cb, c) = (x.n(), x.cb(), x.c);
    assert!(s.len() == c || s.len() == n * c, "channel_scale: {} scales for {n}x{c}", s.len());
    let plane = x.h() * x.w() * CB;
    let per_image = s.len() == n * c;
    let p = crate::runtime::parallel::SyncPtr(x.t.data_mut().as_mut_ptr());
    crate::runtime::parallel::parallel_for(n * cb, |i| {
        let (img, b) = (i / cb, i % cb);
        let mut s8 = [0.0f32; 8];
        for l in 0..CB.min(c - b * CB) {
            s8[l] = s[if per_image { img * c } else { 0 } + b * CB + l];
        }
        // SAFETY: each task owns one (image, channel block) plane.
        scale8(unsafe { std::slice::from_raw_parts_mut(p.get().add(i * plane), plane) }, &s8);
    });
    x
}

/// `v * 1.0`, bit for bit, without the multiply: every value is itself, except that a signalling
/// NaN comes out quiet (payload kept), as the multiply's would on x86 and Arm.
#[inline(always)]
pub fn times_one(v: f32) -> f32 {
    if v.is_nan() {
        f32::from_bits(v.to_bits() | 0x0040_0000)
    } else {
        v
    }
}

/// Nearest-neighbour upsampling by whole factors (each pixel repeated `fh x fw` times), in either
/// layout: `[n, c, h, w]` plain or `[n, cb, h, w, 8]` blocked (`lanes` = 1 or 8). The values are
/// [`times_one`] of the input: the same bits as the `reshape * ones` form models are saved with.
pub fn upsample_planes(src: &[f32], planes: usize, h: usize, w: usize, lanes: usize, fh: usize, fw: usize) -> Vec<f32> {
    let (oh, ow) = (h * fh, w * fw);
    let (ip, op) = (h * w * lanes, oh * ow * lanes);
    let mut out = vec![0.0f32; planes * op];
    let o = SyncPtr(out.as_mut_ptr());
    parallel_for(planes, |p| {
        // SAFETY: each task writes its own output plane.
        let dst = unsafe { std::slice::from_raw_parts_mut(o.get().add(p * op), op) };
        let plane = &src[p * ip..(p + 1) * ip];
        let row = ow * lanes;
        for y in 0..h {
            let first = y * fh * row;
            for x in 0..w {
                let px = &plane[(y * w + x) * lanes..(y * w + x + 1) * lanes];
                for r in 0..fw {
                    let at = first + (x * fw + r) * lanes;
                    for (d, v) in dst[at..at + lanes].iter_mut().zip(px) {
                        *d = times_one(*v);
                    }
                }
            }
            for r in 1..fh {
                dst.copy_within(first..first + row, first + r * row);
            }
        }
    });
    out
}

/// [`upsample_planes`] on a blocked tensor (padded lanes stay zero).
pub fn upsample(x: &Blocked, fh: usize, fw: usize) -> Blocked {
    let (n, cb, h, w) = (x.n(), x.cb(), x.h(), x.w());
    let data = upsample_planes(x.t.data(), n * cb, h, w, CB, fh, fw);
    Blocked { t: Tensor::from_vec(data, vec![n, cb, h * fh, w * fw, CB]), c: x.c }
}

/// Can [`max_pool`] run these parameters? (2-d, floor mode.)
pub fn pool_supported(p: &PoolParams) -> bool {
    p.kernel[0] == 1 && p.padding[1] < p.kernel[1] && p.padding[2] < p.kernel[2]
}

/// Max pooling (NaN-propagating, like PyTorch).
pub fn max_pool(x: &Blocked, p: &PoolParams) -> Blocked {
    max_pool_isa(kernel_isa(), x, p)
}

pub(crate) fn max_pool_isa(isa: Isa, x: &Blocked, p: &PoolParams) -> Blocked {
    assert!(pool_supported(p));
    let (n, cb, h, w) = (x.n(), x.cb(), x.h(), x.w());
    let (k, s, pd) = ([p.kernel[1], p.kernel[2]], [p.stride[1], p.stride[2]], [p.padding[1], p.padding[2]]);
    // output size as the plain path computes it (ceil mode included); windows past the edge are clipped to the input
    let od = crate::kernels::pool::pool_out_dims(&[n, x.c, 1, h, w], p);
    let (oh, ow) = (od[3], od[4]);
    let mut out = Tensor::empty([n, cb, oh, ow, CB]);
    let xp = crate::runtime::parallel::SyncConstPtr(x.t.as_ptr());
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    let rpt = rows_per_task(n * cb * oh, oh);
    let chunks = oh.div_ceil(rpt);
    parallel_for(n * cb * chunks, |t| {
        let (plane, ch) = (t / chunks, t % chunks);
        let (r0, r1) = (ch * rpt, ((ch + 1) * rpt).min(oh));
        // SAFETY: each task writes its own rows of one plane; taps are clipped to the input.
        unsafe { pool_entry(isa, xp.get().add(plane * h * w * CB), op.get().add(plane * oh * ow * CB), h, w, ow, k, s, pd, r0, r1) }
    });
    Blocked { t: out, c: x.c }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pool_rows<V: V8>(src: *const f32, dst: *mut f32, h: usize, w: usize, ow: usize, k: [usize; 2], s: [usize; 2], pd: [usize; 2], r0: usize, r1: usize) {
    // columns whose window is whole: no clipping per output (the same taps in the same order)
    let (il, ir) = interior(ow, k[1], s[1], pd[1], 1, w);
    for r in r0..r1 {
        let (ylo, yhi) = tap_range((r * s[0]) as isize - pd[0] as isize, k[0], 1, h);
        let y0 = r * s[0] + ylo - pd[0];
        let ny = yhi - ylo;
        if k[1] == 3 {
            for c in il..ir {
                let x0 = c * s[1] - pd[1];
                let mut m = V::set1(f32::NEG_INFINITY);
                for y in y0..y0 + ny {
                    let p = src.add((y * w + x0) * CB);
                    m = V::max_nan(m, V::ld(p));
                    m = V::max_nan(m, V::ld(p.add(CB)));
                    m = V::max_nan(m, V::ld(p.add(2 * CB)));
                }
                m.st(dst.add((r * ow + c) * CB));
            }
        }
        for c in 0..ow {
            if k[1] == 3 && c >= il && c < ir {
                continue;
            }
            let (xlo, xhi) = tap_range((c * s[1]) as isize - pd[1] as isize, k[1], 1, w);
            let x0 = c * s[1] + xlo - pd[1];
            let mut m = V::set1(f32::NEG_INFINITY);
            for y in y0..y0 + (yhi - ylo) {
                let row = src.add(y * w * CB);
                for xx in x0..x0 + (xhi - xlo) {
                    m = V::max_nan(m, V::ld(row.add(xx * CB)));
                }
            }
            m.st(dst.add((r * ow + c) * CB));
        }
    }
}

/// Global average pooling to a plain `[n, c]` tensor (f64 sums, like the plain path's accuracy).
pub fn global_avg_pool(x: &Blocked) -> Tensor {
    let (n, cb, hw) = (x.n(), x.cb(), x.h() * x.w());
    let c = x.c;
    let mut out = Tensor::empty([n, c]);
    let src = x.t.data();
    let dst = out.data_mut();
    for img in 0..n {
        for b in 0..cb {
            let plane = &src[(img * cb + b) * hw * CB..][..hw * CB];
            let mut s = [0.0f64; CB];
            for px in plane.chunks_exact(CB) {
                for l in 0..CB {
                    s[l] += px[l] as f64;
                }
            }
            for l in 0..CB.min(c - b * CB) {
                dst[img * c + b * CB + l] = (s[l] / hw as f64) as f32;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    /// Stems on plain input (`run_plain`) give exactly the blocked path's result, on every ISA.
    #[test]
    fn plain_stem_matches_blocked() {
        let mut r = Rng::new(5);
        // (a 4-channel stem must not read plain input: see reads_plain)
        let four = BlockedConv::new(&Tensor::randn([8, 4, 3, 3], &mut r), &Tensor::randn([8], &mut r), &ConvParams::uniform(2, 1, 1, 1, 1), Act::None).unwrap();
        assert!(four.small_cin_stem() && !four.reads_plain());
        for &(cin, cout, k, s, p, h, w, n) in &[(3, 64, 3, 2, 0, 33, 29, 1), (3, 32, 3, 2, 1, 40, 41, 2), (3, 64, 7, 2, 3, 37, 35, 1), (3, 64, 11, 4, 2, 50, 47, 1), (1, 16, 3, 1, 1, 19, 23, 2), (3, 24, 5, 1, 2, 17, 15, 1), (3, 96, 1, 1, 0, 37, 31, 2), (3, 64, 1, 2, 0, 33, 29, 1)] {
            let x = Tensor::randn([n, cin, h, w], &mut r);
            let wt = Tensor::randn([cout, cin, k, k], &mut r);
            let b = Tensor::randn([cout], &mut r);
            let bc = BlockedConv::new(&wt, &b, &ConvParams::uniform(2, s, p, 1, 1), Act::Relu).unwrap();
            assert!(bc.small_cin_stem());
            let (oh, ow) = bc.out_hw(h, w);
            let res = to_blocked(&Tensor::randn([n, cout, oh, ow], &mut r));
            for isa in isas() {
                for rs in [None, Some(&res)] {
                    let want = bc.run_isa(isa, &to_blocked(&x), rs);
                    let got = bc.run_plain_isa(isa, &x, rs);
                    let what = format!("{isa:?} {cin}->{cout} k{k} s{s} p{p} {h}x{w} n{n} res={}", rs.is_some());
                    // and both against the plain (non-blocked) conv
                    let rp = rs.map(from_blocked);
                    let plain = crate::kernels::conv::conv_forward_fused(&x, &wt, Some(&b), rp.as_ref(), &ConvParams::uniform(2, s, p, 1, 1), Act::Relu, None);
                    let scale = plain.data().iter().fold(0f32, |m, v| m.max(v.abs()));
                    let diff = from_blocked(&got).data().iter().zip(plain.data()).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(diff <= 1e-5 * scale, "{what}: differs from the plain conv by {diff} (scale {scale})");
                    if isa == Isa::Avx2Fma && s == 1 {
                        // the blocked route takes the flat tiles there (other tile splits, other roundings)
                        let scale = want.t.data().iter().fold(0f32, |m, v| m.max(v.abs()));
                        let diff = got.t.data().iter().zip(want.t.data()).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                        assert!(diff <= 1e-5 * scale, "{what}: differs by {diff} (scale {scale})");
                    } else {
                        assert_eq!(got.t.data(), want.t.data(), "{what}");
                    }
                }
            }
        }
    }

    /// The direct blocked kernels on every ISA (deep 3x3 and 1x1 layers as in ResNets, a strided conv, a stem), against a
    /// float64 conv: within 1.5x the plain path's own error. Inputs are ReLU-like (non-negative) as in real networks.
    #[test]
    fn direct_matches_float64() {
        let mut r = Rng::new(5);
        // (cin, cout, h, w, k, s, p)
        let cases = [(64, 64, 14, 14, 3, 1, 1), (256, 256, 7, 7, 3, 1, 1), (512, 512, 7, 7, 3, 1, 1), (256, 256, 14, 14, 1, 1, 0), (2048, 64, 7, 7, 1, 1, 0), (128, 128, 14, 14, 3, 2, 1), (3, 64, 32, 32, 7, 2, 3), (256, 512, 28, 28, 1, 2, 0), (64, 96, 15, 13, 1, 3, 0)];
        for &(cin, cout, h, w, k, s, pd) in &cases {
            let prm = ConvParams::uniform(2, s, pd, 1, 1);
            let x = Tensor::from_vec(Tensor::randn([1, cin, h, w], &mut r).data().iter().map(|v| v.abs()).collect(), [1, cin, h, w]);
            let fan = (cin * k * k) as f32;
            let wt = Tensor::from_vec(Tensor::randn([cout, cin, k, k], &mut r).data().iter().map(|v| v / fan.sqrt()).collect(), [cout, cin, k, k]);
            let b = Tensor::randn([cout], &mut r);
            let (oh, ow) = ((h + 2 * pd - k) / s + 1, (w + 2 * pd - k) / s + 1);
            let (xd, wd, bd) = (x.data(), wt.data(), b.data());
            let mut want = vec![0.0f64; cout * oh * ow];
            for o in 0..cout {
                for y in 0..oh {
                    for xx in 0..ow {
                        let mut acc = bd[o] as f64;
                        for c in 0..cin {
                            for ky in 0..k {
                                for kx in 0..k {
                                    let (iy, ix) = ((y * s + ky) as isize - pd as isize, (xx * s + kx) as isize - pd as isize);
                                    if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < w {
                                        acc += xd[(c * h + iy as usize) * w + ix as usize] as f64 * wd[((o * cin + c) * k + ky) * k + kx] as f64;
                                    }
                                }
                            }
                        }
                        want[(o * oh + y) * ow + xx] = acc;
                    }
                }
            }
            // RMS error relative to the output's RMS (a max over one element is too noisy to compare paths with)
            let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
            let err = |got: &[f32]| (got.iter().zip(&want).map(|(&g, &f)| (g as f64 - f).powi(2)).sum::<f64>() / want.len() as f64).sqrt() / rms;
            let ep = err(crate::kernels::conv::conv_forward_fused(&x, &wt, Some(&b), None, &prm, Act::None, None).data());
            let mut bc = BlockedConv::new(&wt, &b, &prm, Act::None).unwrap();
            bc.wino = None;
            for isa in isas() {
                let e = err(from_blocked(&bc.run_isa(isa, &to_blocked(&x), None)).data());
                eprintln!("direct {cin}->{cout} {h}x{w} k{k} s{s} {isa:?}: {e:.3e} (plain {ep:.3e})");
                assert!(e <= ep * 1.5 + 1e-9, "{cin}->{cout} {h}x{w} k{k} s{s} {isa:?}: direct {e:.3e}, plain {ep:.3e}");
            }
        }
    }

    /// Winograd F(2x2) convs (random sizes, odd ones included; padding 0 and 1; batches; residual; activations), on
    /// every ISA: within the direct plain path's own error of a float64 direct conv (or 1e-6 of the output's scale).
    #[test]
    fn winograd_matches_float64() {
        let mut r = Rng::new(21);
        let pick = |r: &mut Rng, v: &[usize]| v[r.below(v.len())];
        let mut ran = 0;
        for case in 0..40 {
            let (n, cin, cout) = (pick(&mut r, &[1, 2, 3]), pick(&mut r, &[16, 24, 64]), pick(&mut r, &[64, 67, 72, 96]));
            let (h, w) = (pick(&mut r, &[3, 4, 5, 7, 14, 17]), pick(&mut r, &[3, 6, 7, 9, 16]));
            let pd = pick(&mut r, &[0, 1, 1]);
            if h + 2 * pd < 3 || w + 2 * pd < 3 {
                continue;
            }
            let act = [Act::None, Act::Relu, Act::Relu6, Act::LeakyRelu(0.1)][r.below(4)];
            let prm = ConvParams::uniform(2, 1, pd, 1, 1);
            let x = Tensor::randn([n, cin, h, w], &mut r);
            let wt = Tensor::randn([cout, cin, 3, 3], &mut r);
            let b = Tensor::randn([cout], &mut r);
            let (oh, ow) = (h + 2 * pd - 2, w + 2 * pd - 2);
            let res = (r.below(2) == 0).then(|| Tensor::randn([n, cout, oh, ow], &mut r));
            // float64 reference
            let (xd, wd, bd) = (x.data(), wt.data(), b.data());
            let mut want = vec![0.0f64; n * cout * oh * ow];
            for i in 0..n {
                for o in 0..cout {
                    for y in 0..oh {
                        for xx in 0..ow {
                            let mut s = bd[o] as f64;
                            for c in 0..cin {
                                for ky in 0..3 {
                                    for kx in 0..3 {
                                        let (iy, ix) = (y as isize + ky as isize - pd as isize, xx as isize + kx as isize - pd as isize);
                                        if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < w {
                                            s += xd[((i * cin + c) * h + iy as usize) * w + ix as usize] as f64 * wd[((o * cin + c) * 3 + ky) * 3 + kx] as f64;
                                        }
                                    }
                                }
                            }
                            let k = ((i * cout + o) * oh + y) * ow + xx;
                            if let Some(rt) = &res {
                                s += rt.data()[k] as f64;
                            }
                            want[k] = act.apply(s as f32) as f64;
                        }
                    }
                }
            }
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
            let err = |got: &[f32]| got.iter().zip(&want).map(|(&g, &f)| (g as f64 - f).abs()).fold(0.0, f64::max) / scale;
            let plain = crate::kernels::conv::conv_forward_fused(&x, &wt, Some(&b), res.as_ref(), &prm, act, None);
            let ep = err(plain.data());
            let bc = BlockedConv::new(&wt, &b, &prm, act).unwrap();
            assert!(bc.wino.is_some(), "case {case}: Winograd should take {cin}->{cout} p{pd}");
            let rb = res.as_ref().map(to_blocked);
            for isa in isas() {
                // the Winograd path itself, on every ISA (run_isa picks it only where it wins)
                let got = from_blocked(&bc.run_wino(isa, bc.wino.as_ref().unwrap().data(), &to_blocked(&x), rb.as_ref()));
                let e = err(got.data());
                assert!(e <= ep.max(1e-6) * 1.5, "case {case} {isa:?}: n{n} {cin}->{cout} {h}x{w} p{pd} {act:?} res={}: winograd {e:.2e}, direct {ep:.2e}", res.is_some());
            }
            ran += 1;
        }
        assert!(ran > 30);
    }

    fn isas() -> Vec<Isa> {
        #[allow(unused_mut)] // only x86 adds entries
        let mut v = vec![Isa::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx") {
                v.push(Isa::Avx);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                v.push(Isa::Avx2Fma);
            }
        }
        #[cfg(target_arch = "aarch64")]
        v.push(Isa::Neon);
        v
    }

    #[test]
    fn roundtrip() {
        let x = Tensor::randn([2, 11, 5, 3], &mut Rng::new(1));
        let b = to_blocked(&x);
        assert_eq!(b.dims(), [2, 11, 5, 3]);
        assert_eq!(from_blocked(&b).data(), x.data());
        // padded lanes are zero
        assert!(b.t.data()[15 * CB..].chunks(CB).take(15).all(|px| px[3..].iter().all(|&v| v == 0.0)));
    }

    #[test]
    #[allow(clippy::type_complexity)]
    fn conv_matches_plain() {
        let mut rng = Rng::new(7);
        // (x dims, w dims, stride, pad, dilation, groups, residual, act)
        let cases: Vec<([usize; 4], [usize; 4], usize, usize, usize, usize, bool, Act)> = vec![
            ([2, 16, 9, 9], [32, 16, 3, 3], 1, 1, 1, 1, false, Act::Relu),
            ([1, 13, 11, 7], [21, 13, 3, 3], 1, 1, 1, 1, true, Act::Relu),
            ([2, 24, 14, 14], [40, 24, 3, 3], 2, 1, 1, 1, false, Act::None),
            ([1, 8, 12, 12], [16, 8, 1, 1], 2, 0, 1, 1, false, Act::Relu6),
            ([1, 9, 15, 15], [10, 9, 7, 7], 2, 3, 1, 1, false, Act::LeakyRelu(0.1)),
            ([1, 16, 10, 10], [24, 16, 3, 3], 1, 2, 2, 1, true, Act::Relu),
            ([1, 64, 4, 4], [64, 64, 3, 3], 1, 1, 1, 1, true, Act::Relu),
            ([1, 3, 6, 5], [8, 3, 5, 5], 1, 0, 1, 1, false, Act::None),
            ([2, 24, 13, 13], [24, 1, 3, 3], 1, 1, 1, 24, true, Act::Relu),
            ([1, 20, 16, 16], [20, 1, 3, 3], 2, 1, 1, 20, false, Act::Relu6),
            ([1, 8, 9, 9], [8, 1, 5, 5], 1, 4, 2, 8, false, Act::None),
            // pointwise: long flattened spans, odd counts, strides, many input blocks, residual
            ([2, 40, 7, 9], [24, 40, 1, 1], 1, 0, 1, 1, true, Act::Relu),
            ([1, 64, 5, 3], [72, 64, 1, 1], 1, 0, 1, 1, false, Act::None),
            ([1, 16, 11, 13], [8, 16, 1, 1], 2, 0, 1, 1, true, Act::Relu6),
            ([1, 13, 10, 10], [11, 13, 1, 1], 3, 0, 1, 1, false, Act::LeakyRelu(0.2)),
            ([2, 24, 9, 11], [16, 24, 1, 1], 2, 0, 1, 1, true, Act::Relu),
            // grouped with whole channel blocks (RegNet / ResNeXt style)
            ([2, 48, 9, 9], [48, 8, 3, 3], 1, 1, 1, 6, true, Act::Relu),
            ([1, 32, 12, 12], [64, 16, 3, 3], 2, 1, 1, 2, false, Act::None),
            ([1, 64, 7, 7], [32, 16, 1, 1], 1, 0, 1, 4, false, Act::Relu),
        ];
        for (xd, wd, s, p, d, gr, use_res, act) in cases {
            let prm = ConvParams::uniform(2, s, p, d, gr);
            let x = Tensor::randn(xd, &mut rng);
            let w = Tensor::randn(wd, &mut rng);
            let b = Tensor::randn([wd[0]], &mut rng);
            let plain0 = crate::kernels::conv::conv_forward_fused(&x, &w, Some(&b), None, &prm, Act::None, None);
            let res = use_res.then(|| Tensor::randn(plain0.dims(), &mut rng));
            let want = crate::kernels::conv::conv_forward_fused(&x, &w, Some(&b), res.as_ref(), &prm, act, None);
            let bc = BlockedConv::new(&w, &b, &prm, act).unwrap();
            let xb = to_blocked(&x);
            let rb = res.as_ref().map(to_blocked);
            for isa in isas() {
                let got = bc.run_isa(isa, &xb, rb.as_ref());
                // padded lanes stay zero
                let cb = got.cb();
                if wd[0] % CB != 0 {
                    let lanes = wd[0] % CB;
                    let t = got.t.data();
                    let hw = got.h() * got.w();
                    for img in 0..got.n() {
                        for px in 0..hw {
                            let o = ((img * cb + cb - 1) * hw + px) * CB;
                            assert!(t[o + lanes..o + CB].iter().all(|&v| v == 0.0), "{isa:?} padded lanes not zero");
                        }
                    }
                }
                let got = from_blocked(&got);
                assert_eq!(got.dims(), want.dims());
                assert!(got.allclose(&want, 1e-4, 1e-4), "{isa:?} {xd:?} {wd:?} s{s} p{p} d{d} g{gr}: max diff {}", got.max_abs_diff(&want));
            }
        }
    }

    #[test]
    fn pools_match_plain() {
        let mut rng = Rng::new(3);
        for (xd, k, s, p) in [([2, 13, 12, 12], 3, 2, 1), ([1, 8, 9, 7], 2, 2, 0), ([1, 16, 8, 8], 3, 1, 1)] {
            let mut x = Tensor::randn(xd, &mut rng);
            x.data_mut()[5] = f32::NAN;
            let prm = PoolParams::uniform(2, k, s, p);
            let want = crate::kernels::pool::max_pool_forward(&x, &prm, false).0;
            for isa in isas() {
                let got = from_blocked(&max_pool_isa(isa, &to_blocked(&x), &prm));
                assert_eq!(got.dims(), want.dims());
                for (a, b) in got.data().iter().zip(want.data()) {
                    assert!(a == b || (a.is_nan() && b.is_nan()), "{isa:?} maxpool {a} vs {b}");
                }
            }
            let x = Tensor::randn(xd, &mut rng);
            let want = crate::kernels::pool::global_avg_pool(&x).flatten_from(1);
            let got = global_avg_pool(&to_blocked(&x));
            assert!(got.allclose(&want, 1e-6, 1e-6));
        }
    }
}

/// Channel concat of blocked activations that are each a whole number of blocks (same n, h, w): per image, the inputs'
/// block runs one after another.
pub fn concat(xs: &[&Blocked]) -> Blocked {
    concat_map(xs, None)
}

/// [`concat`] then [`channel_affine`] in one pass (the same values as the two in turn).
pub fn concat_affine(xs: &[&Blocked], scale: &[f32], shift: &[f32], relu: bool) -> Blocked {
    concat_map(xs, Some((scale, shift, relu)))
}

fn concat_map(xs: &[&Blocked], aff: Option<(&[f32], &[f32], bool)>) -> Blocked {
    let (n, h, w) = (xs[0].n(), xs[0].h(), xs[0].w());
    debug_assert!(xs.iter().all(|b| b.c % CB == 0 && (b.n(), b.h(), b.w()) == (n, h, w)));
    let cb: usize = xs.iter().map(|b| b.cb()).sum();
    let plane = h * w * CB;
    let mut t = Tensor::empty([n, cb, h, w, CB]);
    let out = SyncPtr(t.data_mut().as_mut_ptr());
    let srcs: Vec<&[f32]> = xs.iter().map(|b| b.t.data()).collect();
    // one task per (image, input)
    let jobs: Vec<(usize, usize, usize)> = (0..n)
        .flat_map(|i| {
            let mut at = 0;
            xs.iter().enumerate().map(move |(k, b)| {
                let j = (i, k, at);
                at += b.cb();
                j
            }).collect::<Vec<_>>()
        })
        .collect();
    parallel_for(jobs.len(), |j| {
        let (i, k, at) = jobs[j];
        let len = xs[k].cb() * plane;
        let src = &srcs[k][i * len..(i + 1) * len];
        let dst = unsafe { out.get().add((i * cb + at) * plane) };
        match aff {
            // SAFETY: each job writes its own range of the output
            None => unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, len) },
            Some((scale, shift, relu)) => {
                let dst = unsafe { std::slice::from_raw_parts_mut(dst, len) };
                for (bi, (dp, sp)) in dst.chunks_exact_mut(plane).zip(src.chunks_exact(plane)).enumerate() {
                    let ch0 = (at + bi) * CB;
                    let sc: [f32; CB] = std::array::from_fn(|l| scale[ch0 + l]);
                    let sh: [f32; CB] = std::array::from_fn(|l| shift[ch0 + l]);
                    for (d, s) in dp.chunks_exact_mut(CB).zip(sp.chunks_exact(CB)) {
                        for l in 0..CB {
                            let v = s[l] * sc[l] + sh[l];
                            d[l] = if relu { v.max(0.0) } else { v };
                        }
                    }
                }
            }
        }
    });
    Blocked { t, c: cb * CB }
}

/// `y = x * scale[c] + shift[c]` (then max with 0 when `relu`), in the blocked layout: the plain path's expression per
/// value (a product then a sum, no fused multiply-add), so the same bits. Padding lanes get scale and shift 0.
pub fn channel_affine(x: &Blocked, scale: &[f32], shift: &[f32], relu: bool) -> Blocked {
    let (n, cb, h, w) = (x.n(), x.cb(), x.h(), x.w());
    let plane = h * w * CB;
    let mut t = Tensor::empty([n, cb, h, w, CB]);
    let out = SyncPtr(t.data_mut().as_mut_ptr());
    let xd = x.t.data();
    parallel_for(n * cb, |i| {
        let b = i % cb;
        let mut sc = [0.0f32; CB];
        let mut sh = [0.0f32; CB];
        for l in 0..CB {
            if let Some(&v) = scale.get(b * CB + l) {
                sc[l] = v;
                sh[l] = shift[b * CB + l];
            }
        }
        let src = &xd[i * plane..(i + 1) * plane];
        // SAFETY: each task writes its own plane
        let dst = unsafe { std::slice::from_raw_parts_mut(out.get().add(i * plane), plane) };
        for (d, s) in dst.chunks_exact_mut(CB).zip(src.chunks_exact(CB)) {
            for l in 0..CB {
                let v = s[l] * sc[l] + sh[l];
                d[l] = if relu { v.max(0.0) } else { v };
            }
        }
    });
    Blocked { t, c: x.c }
}

// ---------------------------------------------------------------------------
// Winograd F(2x2, 3x3)
// ---------------------------------------------------------------------------

/// Is Winograd F(2x2, 3x3) used for this conv? 3x3, stride 1, no dilation, one group, padding 0 or 1 on both axes,
/// input channels whole blocks, at least 64 outputs (fewer leave the transforms unpaid: DenseNet's 128 -> 32).
/// `VANILLA_WINO=0` turns it off (the direct kernel for every conv).
fn wino_fits(cin: usize, cout: usize, k: [usize; 2], s: [usize; 2], p: [usize; 2], d: [usize; 2], groups: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VANILLA_WINO").as_deref() != Ok("0"));
    on && k == [3, 3] && s == [1, 1] && d == [1, 1] && groups == 1 && p[0] == p[1] && p[0] <= 1 && cin % CB == 0 && cin >= 16 && cout >= 64
}

/// Does Winograd beat the direct kernel here? Measured per ISA (ResNet-18/50 layers): without FMA (AVX, scalar) the
/// direct kernel is slow enough that it wins on every 3x3 layer; with FMA the direct kernel runs 200-320 GFLOP/s on
/// Zen 2 and Winograd only wins with deep inputs (>= 256 channels) on maps of at least 14x14; on NEON (Cortex-A72) it
/// never wins.
fn wino_wins(isa: Isa, cin: usize, h: usize, w: usize) -> bool {
    match isa {
        Isa::Avx2Fma => cin >= 256 && h >= 14 && w >= 14,
        // Cortex-A72: ResNet-18 155-162 ms with Winograd, 100 ms without
        Isa::Neon => false,
        _ => true,
    }
}

/// U = G g G^T per (out, in) filter, in f64, as 16 pointwise weight sets `[16][coutb][cinb][8 ic][8 oc]`.
fn wino_filters(src: &[f32], cout: usize, cin: usize) -> Vec<f32> {
    let (coutb, cinb) = (cout.div_ceil(CB), cin / CB);
    let set = coutb * cinb * CB * CB;
    let mut u = vec![0.0f32; 16 * set];
    const G: [[f64; 3]; 4] = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]];
    let up = SyncPtr(u.as_mut_ptr());
    // one task per block of output channels: each writes only its block's entries of the 16 sets
    crate::runtime::parallel::parallel_for(coutb, |ob| {
        for o in ob * CB..((ob + 1) * CB).min(cout) {
            for i in 0..cin {
                let g = &src[(o * cin + i) * 9..][..9];
                let mut t = [[0.0f64; 3]; 4]; // G g
                for a in 0..4 {
                    for j in 0..3 {
                        t[a][j] = (0..3).map(|k| G[a][k] * g[k * 3 + j] as f64).sum();
                    }
                }
                for a in 0..4 {
                    for b in 0..4 {
                        let v: f64 = (0..3).map(|k| t[a][k] * G[b][k]).sum();
                        // SAFETY: the index's output-block part is `ob`, owned by this task; it is below 16 * set.
                        unsafe { *up.get().add((a * 4 + b) * set + ((ob * cinb + i / CB) * CB + i % CB) * CB + o % CB) = v as f32 };
                    }
                }
            }
        }
    });
    u
}

thread_local! {
    static WINO_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Where the tiles are: `n` images of `th x tw` 2x2 output tiles over an `h x w` input padded by `p`.
#[derive(Clone, Copy)]
struct WinoGeo {
    cinb: usize,
    coutb: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    th: usize,
    tw: usize,
    p: usize,
    tiles: usize,
}

/// V[xi][cb][t] = (B^T d B)[xi] for tiles t0..t0+cnt of input block cb; V `[16][cinb][tiles][8]`.
#[inline(always)]
unsafe fn wino_in<V: V8>(g: &WinoGeo, x: *const f32, v: *mut f32, cb: usize, t0: usize, cnt: usize) {
    let (h, w) = (g.h as isize, g.w as isize);
    let vs = g.cinb * g.tiles * CB; // between positions
    for t in t0..t0 + cnt {
        let (img, r) = (t / (g.th * g.tw), t % (g.th * g.tw));
        let (y0, x0) = ((r / g.tw * 2) as isize - g.p as isize, (r % g.tw * 2) as isize - g.p as isize);
        let plane = x.add((img * g.cinb + cb) * g.h * g.w * CB);
        let mut d = [[V::zero(); 4]; 4];
        for (a, row) in d.iter_mut().enumerate() {
            let yy = y0 + a as isize;
            if yy < 0 || yy >= h {
                continue;
            }
            for (b, px) in row.iter_mut().enumerate() {
                let xx = x0 + b as isize;
                if xx >= 0 && xx < w {
                    *px = V::ld(plane.add((yy as usize * g.w + xx as usize) * CB));
                }
            }
        }
        // B^T d (rows d0 - d2, d1 + d2, d2 - d1, d1 - d3), then the same on columns
        let mut e = [[V::zero(); 4]; 4];
        for b in 0..4 {
            e[0][b] = V::sub(d[0][b], d[2][b]);
            e[1][b] = V::add(d[1][b], d[2][b]);
            e[2][b] = V::sub(d[2][b], d[1][b]);
            e[3][b] = V::sub(d[1][b], d[3][b]);
        }
        let o = v.add((cb * g.tiles + t) * CB);
        for (a, er) in e.iter().enumerate() {
            V::sub(er[0], er[2]).st(o.add((a * 4) * vs));
            V::add(er[1], er[2]).st(o.add((a * 4 + 1) * vs));
            V::sub(er[2], er[1]).st(o.add((a * 4 + 2) * vs));
            V::sub(er[1], er[3]).st(o.add((a * 4 + 3) * vs));
        }
    }
}

/// Y = A^T m A (rows m0 + m1 + m2, m1 - m2 - m3) for tiles t0..t0+cnt of output block ob, from the local M
/// `[16][nb][tc][8]` (block ob - b0); then bias, residual and activation.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn wino_out<V: V8>(g: &WinoGeo, m: *const f32, ms: usize, bias: *const f32, res: *const f32, out: *mut f32, ob: usize, t0: usize, cnt: usize, act: Act) {
    let bl = V::ld(bias.add(ob * CB));
    for j in 0..cnt {
        let t = t0 + j;
        let (img, r) = (t / (g.th * g.tw), t % (g.th * g.tw));
        let (oy, ox) = (r / g.tw * 2, r % g.tw * 2);
        let mp = m.add(j * CB);
        let ld = |xi: usize| V::ld(mp.add(xi * ms));
        let mut q = [[V::zero(); 4]; 2];
        for b in 0..4 {
            let (m0, m1, m2, m3) = (ld(b), ld(4 + b), ld(8 + b), ld(12 + b));
            q[0][b] = V::add(V::add(m0, m1), m2);
            q[1][b] = V::sub(V::sub(m1, m2), m3);
        }
        for (a, qa) in q.iter().enumerate() {
            let yy = oy + a;
            if yy >= g.oh {
                continue;
            }
            let ys = [V::add(V::add(qa[0], qa[1]), qa[2]), V::sub(V::sub(qa[1], qa[2]), qa[3])];
            for (b, y) in ys.into_iter().enumerate() {
                let xx = ox + b;
                if xx >= g.ow {
                    continue;
                }
                let o = (((img * g.coutb + ob) * g.oh + yy) * g.ow + xx) * CB;
                let mut y = V::add(y, bl);
                if !res.is_null() {
                    y = V::add(y, V::ld(res.add(o)));
                }
                y.act(act).st(out.add(o));
            }
        }
    }
}
isa_entry!(wino_in_entry, wino_in, (g: &WinoGeo, x: *const f32, v: *mut f32, cb: usize, t0: usize, cnt: usize));
isa_entry!(wino_out_entry, wino_out, (g: &WinoGeo, m: *const f32, ms: usize, bias: *const f32, res: *const f32, out: *mut f32, ob: usize, t0: usize, cnt: usize, act: Act));

impl BlockedConv {
    /// `act(conv(x) + bias + residual)` by Winograd F(2x2, 3x3). Phase A: V = B^T d B of every input tile. Phase B,
    /// a task per (two output blocks, run of tiles): the 16 pointwise GEMMs (the 1x1 kernel) into a local M, then
    /// Y = A^T M A. Each task reads its slice of the transformed filters once.
    fn run_wino(&self, isa: Isa, u: &[f32], x: &Blocked, residual: Option<&Blocked>) -> Blocked {
        let (n, h, w, cinb) = (x.n(), x.h(), x.w(), x.cb());
        let p = self.p[0];
        let (oh, ow) = (h + 2 * p - 2, w + 2 * p - 2);
        let coutb = self.cout.div_ceil(CB);
        let (th, tw) = (oh.div_ceil(2), ow.div_ceil(2));
        let tiles = n * th * tw;
        let g = WinoGeo { cinb, coutb, h, w, oh, ow, th, tw, p, tiles };
        // a tensor: 64-byte aligned (a Vec is only 4-byte aligned, and 32-byte loads that split cache lines are slow)
        let mut v = Tensor::zeros([16 * cinb * tiles * CB]);
        let xp = crate::runtime::parallel::SyncConstPtr(x.t.as_ptr());
        let vp = SyncPtr(v.data_mut().as_mut_ptr());
        let tin = 64;
        let ichunks = tiles.div_ceil(tin);
        parallel_for(cinb * ichunks, |i| {
            let (cb, c) = (i / ichunks, i % ichunks);
            let t0 = c * tin;
            // SAFETY: each task writes its own tiles of one input block
            unsafe { wino_in_entry(isa, &g, xp.get(), vp.get(), cb, t0, tin.min(tiles - t0)) };
        });
        // phase B: tasks of two output blocks and a run of tiles (a multiple of the 6-pixel GEMM tile)
        let pairs = coutb.div_ceil(2);
        let mut nch = tiles.div_ceil(120).max(1);
        let want = 2 * num_threads();
        if pairs * nch < want {
            nch = want.div_ceil(pairs).min(tiles.div_ceil(6)).max(1);
        }
        let tc = tiles.div_ceil(nch).div_ceil(6) * 6;
        let nch = tiles.div_ceil(tc);
        let mut out = Tensor::empty([n, coutb, oh, ow, CB]);
        let rp = crate::runtime::parallel::SyncConstPtr(residual.map_or(std::ptr::null(), |r| r.t.as_ptr()));
        let op = SyncPtr(out.data_mut().as_mut_ptr());
        let up = crate::runtime::parallel::SyncConstPtr(u.as_ptr());
        let zeros = vec![0.0f32; coutb * CB];
        let zp = crate::runtime::parallel::SyncConstPtr(zeros.as_ptr());
        let bp = crate::runtime::parallel::SyncConstPtr(self.bias.as_ptr());
        let vcp = crate::runtime::parallel::SyncConstPtr(v.as_ptr());
        let set = coutb * cinb * CB * CB;
        let ws_f = cinb * CB * CB;
        let gg = Geo { cinb, ci: CB, pxs: CB, cs: 1, h: 1, w: tiles, oh: 1, ow: tc, k: [1, 1], s: [1, 1], p: [0, 0], d: [1, 1] };
        let act = self.act;
        parallel_for(pairs * nch, |i| {
            let (pr, c) = (i / nch, i % nch);
            let (b0, t0) = (pr * 2, c * tc);
            let nb = (coutb - b0).min(2);
            let cnt = tc.min(tiles - t0);
            WINO_SCRATCH.with(|sc| {
                let mut sc = sc.borrow_mut();
                let need = 16 * 2 * tc * CB;
                // The local M starts on a page boundary with at least 4 KB unused on each side: the Vec shares the
                // heap with whatever the process put next to it, and a neighbour another core writes (false sharing)
                // cost phase B 40% from Python on Ivy Bridge (2.84 ms vs 2.04 for conv 64->64 56x56, 2 threads).
                const PAD: usize = 1024; // floats
                if sc.len() < need + 2 * PAD {
                    sc.resize(need + 2 * PAD, 0.0);
                }
                let base = sc.as_mut_ptr();
                // SAFETY: align_offset to 4096 bytes of an f32 pointer is under 1024 elements, inside the padding
                let mb = unsafe { base.add(base.align_offset(4096).min(PAD)) };
                let ms = nb * tc * CB; // between positions in the local M
                // SAFETY: V, U and the local M; each task writes its own blocks and tiles of the output
                unsafe {
                    for xi in 0..16 {
                        pw_entry(isa, &gg, nb, vcp.get().add((xi * cinb * tiles + t0) * CB), up.get().add(xi * set + b0 * ws_f), ws_f, zp.get(), std::ptr::null(), mb.add(xi * ms), cnt, Act::None);
                    }
                    for k in 0..nb {
                        wino_out_entry(isa, &g, mb.add(k * tc * CB), ms, bp.get(), rp.get(), op.get(), b0 + k, t0, cnt, act);
                    }
                }
            });
        });
        Blocked { t: out, c: self.cout }
    }
}
