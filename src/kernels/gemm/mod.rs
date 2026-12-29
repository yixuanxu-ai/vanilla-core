//! Blocked, packed, multithreaded SGEMM (BLIS-style), with CNN-aware operand sources.
//!
//! `C[m x n] (+)= A[m x k] * B[k x n]`, followed by an optional fused epilogue
//! (bias + activation) applied while the output tile is still hot in cache.
//!
//! Operands are *sources* rather than plain matrices:
//! * [`Mat`] — any strided matrix, optionally "grouped" along columns, which lets a
//!   batch of NCHW images look like one wide `C x (N*H*W)` matrix with no copy;
//! * [`BSrc::Im2col`] / [`BSrc::Im2colT`] — the im2col matrix of a convolution input
//!   (and its transpose), generated on the fly while packing, so the full im2col
//!   buffer is never materialised;
//! * [`PackedA`] — weights packed once ahead of time for inference.

pub mod microkernels;

use crate::tensor::memory::Workspace;
use crate::runtime::parallel::{num_threads, parallel_for, SyncConstPtr, SyncPtr};
use crate::runtime::simd::{isa, Isa};
use microkernels::*;

// ---------------------------------------------------------------------------
// Kernel selection & blocking parameters
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct Kernel {
    pub mr: usize,
    pub nr: usize,
    pub kc: usize,
    pub mc: usize,
    pub nc: usize,
    pub ukr: UkrFn,
    pub ukr_ind: UkrIndFn,
    pub ukr_inda: UkrIndAFn,
    pub id: u8,
}

/// K-block size for a GEMM with inner dimension `k`: split `k` into equal blocks no larger
/// than the kernel's `kc` (e.g. K = 288 runs as one block, not 256 + a wasteful 32 tail).
#[inline]
pub fn k_block(kern: &Kernel, k: usize) -> usize {
    let blocks = k.div_ceil(kern.kc).max(1);
    k.div_ceil(blocks).div_ceil(4) * 4
}

pub fn kernel() -> Kernel {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma => Kernel { mr: X86_MR, nr: X86_NR, kc: 256, mc: 144, nc: 4096, ukr: ukr_avx2_6x16, ukr_ind: ukr_avx2_6x16_ind, ukr_inda: ukr_avx2_6x16_inda, id: 1 },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx => Kernel { mr: X86_MR, nr: X86_NR, kc: 256, mc: 96, nc: 4096, ukr: ukr_avx_6x16, ukr_ind: ukr_avx_6x16_ind, ukr_inda: ukr_avx_6x16_inda, id: 2 },
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        Isa::Amx => Kernel { mr: amx::MR, nr: amx::NR, kc: 1024, mc: 128, nc: 4096, ukr: amx::ukr_amx_32x32, ukr_ind: amx::ukr_amx_32x32_ind, ukr_inda: amx::ukr_amx_32x32_inda, id: 4 },
        // kc 256, not 512: on Cortex-A72 GEMM-1024 runs 68 ms instead of 89, and the shorter chains of fused
        // multiply-adds cut ResNet-18/50 error vs float64 by ~1.3x (RMS), back to the scalar path's
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => Kernel { mr: NEON_MR, nr: NEON_NR, kc: 256, mc: 128, nc: 4092, ukr: ukr_neon_8x12, ukr_ind: ukr_neon_8x12_ind, ukr_inda: ukr_neon_8x12_inda, id: 3 },
        _ => Kernel { mr: SCALAR_MR, nr: SCALAR_NR, kc: 256, mc: 128, nc: 4096, ukr: ukr_scalar, ukr_ind: ukr_scalar_ind, ukr_inda: ukr_scalar_inda, id: 0 },
    }
}

// ---------------------------------------------------------------------------
// Operand descriptions
// ---------------------------------------------------------------------------

/// A strided matrix view. Element `(r, c)` lives at
/// `ptr + r*rs + (c / cg)*cgs + (c % cg)*cs`.
/// Set `cg = usize::MAX` (see [`Mat::new`]) for an ordinary strided matrix.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub ptr: *const f32,
    pub rs: usize,
    pub cs: usize,
    pub cg: usize,
    pub cgs: usize,
}
unsafe impl Send for Mat {}
unsafe impl Sync for Mat {}

impl Mat {
    /// Ordinary strided matrix.
    pub fn new(ptr: *const f32, rs: usize, cs: usize) -> Mat {
        Mat { ptr, rs, cs, cg: usize::MAX, cgs: 0 }
    }
    /// Row-major contiguous matrix with `ld` floats per row.
    pub fn rowmajor(ptr: *const f32, ld: usize) -> Mat {
        Mat::new(ptr, ld, 1)
    }
    /// Columns come in groups of `cg` contiguous elements, groups `cgs` apart.
    pub fn grouped(ptr: *const f32, rs: usize, cg: usize, cgs: usize) -> Mat {
        Mat { ptr, rs, cs: 1, cg, cgs }
    }
    #[inline(always)]
    fn col_off(&self, c: usize) -> usize {
        if self.cg == usize::MAX {
            c * self.cs
        } else {
            (c / self.cg) * self.cgs + (c % self.cg) * self.cs
        }
    }
    #[inline(always)]
    fn off(&self, r: usize, c: usize) -> usize {
        r * self.rs + self.col_off(c)
    }
}

/// Geometry of an N-d (1/2/3-d) convolution, in its 3-d generic form
/// (2-d convs have `d = kd = od = 1`, 1-d convs additionally `h = kh = oh = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvGeom {
    pub c: usize,
    pub d: usize,
    pub h: usize,
    pub w: usize,
    pub k: [usize; 3],
    pub s: [usize; 3],
    pub p: [usize; 3],
    pub dl: [usize; 3],
    pub od: usize,
    pub oh: usize,
    pub ow: usize,
    /// Distance between consecutive images in the input buffer.
    pub batch_stride: usize,
}

impl ConvGeom {
    #[inline]
    pub fn kvol(&self) -> usize {
        self.k[0] * self.k[1] * self.k[2]
    }
    /// Rows of the im2col matrix.
    #[inline]
    pub fn krows(&self) -> usize {
        self.c * self.kvol()
    }
    #[inline]
    pub fn opix(&self) -> usize {
        self.od * self.oh * self.ow
    }
    #[inline]
    fn plane(&self) -> usize {
        self.d * self.h * self.w
    }
}

/// Left operand.
#[derive(Clone, Copy)]
pub enum ASrc<'a> {
    Mat(Mat),
    Packed(&'a PackedA),
}

/// Right operand.
#[derive(Clone, Copy)]
pub enum BSrc {
    Mat(Mat),
    /// `B[(c,kz,ky,kx)][(b,oz,oy,ox)] = input[b, c, oz*s-p+kz*dl, ...]` (0 outside).
    Im2col { ptr: *const f32, g: ConvGeom },
    /// Transpose of the above: rows are output pixels, columns are kernel taps.
    Im2colT { ptr: *const f32, g: ConvGeom },
}
unsafe impl Send for BSrc {}
unsafe impl Sync for BSrc {}

/// Activation fused into the GEMM epilogue.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum Act {
    #[default]
    None,
    Relu,
    Relu6,
    LeakyRelu(f32),
}

impl Act {
    #[inline(always)]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Act::None => x,
            Act::Relu => x.max(0.0),
            Act::Relu6 => x.clamp(0.0, 6.0),
            Act::LeakyRelu(a) => {
                if x >= 0.0 {
                    x
                } else {
                    a * x
                }
            }
        }
    }
}

/// Fused epilogue: `C = act(C + bias + residual)`.
#[derive(Clone, Copy, Default)]
pub struct Epilogue<'a> {
    pub bias: Option<&'a [f32]>,
    /// `true`: one bias per row of C (conv channels); `false`: per column (linear layers).
    pub bias_per_row: bool,
    /// A tensor laid out exactly like C (same offsets from its base pointer) added before the activation.
    pub residual: Option<SyncConstPtr<f32>>,
    pub act: Act,
}

impl<'a> Epilogue<'a> {
    pub fn none() -> Self {
        Epilogue::default()
    }
    fn is_noop(&self) -> bool {
        self.bias.is_none() && self.act == Act::None && self.residual.is_none()
    }
}

// ---------------------------------------------------------------------------
// Pre-packed A (weights)
// ---------------------------------------------------------------------------

/// `A` packed into micro-panels once, reused across calls (inference weights).
pub struct PackedA {
    data: crate::tensor::memory::AlignedBuf,
    pub m: usize,
    pub k: usize,
    kid: u8,
    mr: usize,
    kc: usize,
}

impl PackedA {
    pub fn pack(m: usize, k: usize, a: Mat) -> PackedA {
        let kern = kernel();
        let mpad = m.div_ceil(kern.mr) * kern.mr;
        let mut data = crate::tensor::memory::AlignedBuf::new_uninit(mpad * k.max(1));
        let dst = SyncPtr(data.as_mut_ptr());
        let panels = mpad / kern.mr;
        let kc = k_block(&kern, k);
        let blocks: Vec<usize> = (0..k).step_by(kc).collect();
        parallel_for(blocks.len() * panels, |t| {
            let (bi, p) = (t / panels, t % panels);
            let pc = blocks[bi];
            let kcur = kc.min(k - pc);
            // SAFETY: each task writes a disjoint panel.
            unsafe {
                let d = dst.get().add(pc * mpad + p * kern.mr * kcur);
                pack_a_panel(&a, m, p * kern.mr, pc, kcur, kern.mr, d);
            }
        });
        PackedA { data, m, k, kid: kern.id, mr: kern.mr, kc }
    }

    fn block(&self, pc: usize) -> *const f32 {
        let mpad = self.m.div_ceil(self.mr) * self.mr;
        // SAFETY: in bounds by construction.
        unsafe { self.data.as_ptr().add(pc * mpad) }
    }
}

// ---------------------------------------------------------------------------
// Packing
// ---------------------------------------------------------------------------

/// Pack rows `i0..i0+mr` (zero padded past `m`) and columns `k0..k0+kc` of A.
#[inline(always)]
unsafe fn pack_a_panel_inner(a: &Mat, m: usize, i0: usize, k0: usize, kc: usize, mr: usize, dst: *mut f32) {
    let rows = mr.min(m.saturating_sub(i0));
    if a.cg == usize::MAX && a.cs == 1 {
        // Row-major A: read each row contiguously.
        for i in 0..rows {
            let src = a.ptr.add((i0 + i) * a.rs + k0);
            for k in 0..kc {
                *dst.add(k * mr + i) = *src.add(k);
            }
        }
    } else if a.cg == usize::MAX && a.rs == 1 {
        // Column-major A (e.g. W^T): each k gives `rows` contiguous floats.
        for k in 0..kc {
            let src = a.ptr.add((k0 + k) * a.cs + i0);
            copy_small(src, dst.add(k * mr), rows);
        }
    } else {
        for k in 0..kc {
            let co = a.col_off(k0 + k);
            for i in 0..rows {
                *dst.add(k * mr + i) = *a.ptr.add((i0 + i) * a.rs + co);
            }
        }
    }
    if rows < mr {
        for k in 0..kc {
            for i in rows..mr {
                *dst.add(k * mr + i) = 0.0;
            }
        }
    }
}

/// Packing routines are compiled once per ISA (they run inside thread-pool closures,
/// which would otherwise only get the baseline instruction set).
macro_rules! isa_dispatch {
    ($vis:vis unsafe fn $name:ident => $inner:ident ($($a:ident : $t:ty),*)) => {
        $vis unsafe fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn v2($($a: $t),*) { $inner($($a),*) }
                #[target_feature(enable = "avx")]
                unsafe fn v1($($a: $t),*) { $inner($($a),*) }
                match isa() {
                    Isa::Avx2Fma => return v2($($a),*),
                    Isa::Avx => return v1($($a),*),
                    _ => {}
                }
            }
            $inner($($a),*)
        }
    };
}

isa_dispatch!(unsafe fn pack_b_panel => pack_b_panel_inner(b: &BSrc, n: usize, j0: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32));
isa_dispatch!(unsafe fn pack_a_panel => pack_a_panel_inner(a: &Mat, m: usize, i0: usize, k0: usize, kc: usize, mr: usize, dst: *mut f32));

/// Copy `n` floats (small, unknown n): an inlinable loop instead of a `memcpy` call.
#[inline(always)]
unsafe fn copy_small(src: *const f32, dst: *mut f32, n: usize) {
    for t in 0..n {
        *dst.add(t) = *src.add(t);
    }
}

/// Pack columns `j0..j0+nr_valid` (zero padded to `nr`) and rows `k0..k0+kc` of B.
#[inline(always)]
unsafe fn pack_b_panel_inner(b: &BSrc, n: usize, j0: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    let cols = nr.min(n.saturating_sub(j0));
    match b {
        BSrc::Mat(bm) => pack_b_mat(bm, j0, cols, k0, kc, nr, dst),
        BSrc::Im2col { ptr, g } => pack_b_im2col(*ptr, g, j0, cols, k0, kc, nr, dst),
        BSrc::Im2colT { ptr, g } => pack_b_im2col_t(*ptr, g, j0, cols, k0, kc, nr, dst),
    }
}

#[inline(always)]
unsafe fn pack_b_mat(b: &Mat, j0: usize, cols: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    let one_group = b.cg == usize::MAX || (j0 % b.cg) + cols <= b.cg;
    if b.cs == 1 && one_group {
        let co = b.col_off(j0);
        for k in 0..kc {
            let src = b.ptr.add((k0 + k) * b.rs + co);
            let d = dst.add(k * nr);
            copy_small(src, d, cols);
            for j in cols..nr {
                *d.add(j) = 0.0;
            }
        }
        return;
    }
    let mut offs = [0usize; MAX_NR];
    for (j, o) in offs.iter_mut().enumerate().take(cols) {
        *o = b.col_off(j0 + j);
    }
    for j in 0..cols {
        let src = b.ptr.add(offs[j] + k0 * b.rs);
        for k in 0..kc {
            *dst.add(k * nr + j) = *src.add(k * b.rs);
        }
    }
    if cols < nr {
        for k in 0..kc {
            for j in cols..nr {
                *dst.add(k * nr + j) = 0.0;
            }
        }
    }
}

/// A run of output pixels sharing (image, oz, oy) with consecutive ox.
#[derive(Clone, Copy, Default)]
struct Seg {
    start: usize,
    len: usize,
    img: usize,
    iz0: isize,
    iy0: isize,
    ix0: isize,
}

/// The row segment starting at output pixel `j` (clipped to `end`).
#[inline(always)]
fn seg_at(g: &ConvGeom, j: usize, end: usize, base: usize) -> Seg {
    let opix = g.opix();
    let b = j / opix;
    let r = j % opix;
    let ox = r % g.ow;
    let t = r / g.ow;
    let oy = t % g.oh;
    let oz = t / g.oh;
    Seg {
        start: j - base,
        len: (g.ow - ox).min(end - j),
        img: b * g.batch_stride,
        iz0: (oz * g.s[0]) as isize - g.p[0] as isize,
        iy0: (oy * g.s[1]) as isize - g.p[1] as isize,
        ix0: (ox * g.s[2]) as isize - g.p[2] as isize,
    }
}

/// Valid `t` range for `ix = ix0 + t*s` inside `[0, w)`, clipped to `[0, len)`.
#[inline(always)]
fn valid_range(ix0: isize, s: usize, w: usize, len: usize) -> (usize, usize) {
    let s = s as isize;
    let lo = if ix0 >= 0 { 0 } else { ((-ix0) + s - 1) / s };
    let last = w as isize - 1 - ix0;
    let hi = if last < 0 { 0 } else { last / s + 1 };
    let lo = (lo as usize).min(len);
    let hi = (hi as usize).min(len).max(lo);
    (lo, hi)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn pack_b_im2col(inp: *const f32, g: &ConvGeom, j0: usize, cols: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    {
        // A panel has at most `cols` <= MAX_NR row segments.
        let mut segs = [Seg::default(); MAX_NR];
        let mut nseg = 0;
        let mut j = j0;
        while j < j0 + cols {
            let sg = seg_at(g, j, j0 + cols, j0);
            j += sg.len;
            segs[nseg] = sg;
            nseg += 1;
        }
        let segs = &segs[..nseg];
        let (kd, kh, kw) = (g.k[0], g.k[1], g.k[2]);
        let plane = g.plane();
        if g.p == [0, 0, 0] {
            // Fast path (input was pre-padded): no bounds checks, no divisions.
            let hw = g.h * g.w;
            let mut x = k0 % kw;
            let mut y = (k0 / kw) % kh;
            let mut z = (k0 / (kw * kh)) % kd;
            let mut c = k0 / (kw * kh * kd);
            let sx = g.s[2];
            for k in 0..kc {
                let d = dst.add(k * nr);
                let off = (c * plane + z * g.dl[0] * hw + y * g.dl[1] * g.w + x * g.dl[2]) as isize;
                for sg in segs {
                    let row = inp.offset(sg.img as isize + off + sg.iz0 * hw as isize + sg.iy0 * g.w as isize + sg.ix0);
                    let dd = d.add(sg.start);
                    if sx == 1 {
                        copy_small(row, dd, sg.len);
                    } else {
                        for t in 0..sg.len {
                            *dd.add(t) = *row.add(t * sx);
                        }
                    }
                }
                for j in cols..nr {
                    *d.add(j) = 0.0;
                }
                x += 1;
                if x == kw {
                    x = 0;
                    y += 1;
                    if y == kh {
                        y = 0;
                        z += 1;
                        if z == kd {
                            z = 0;
                            c += 1;
                        }
                    }
                }
            }
            return;
        }
        // decompose k0 -> (c, z, y, x)
        let mut x = k0 % kw;
        let mut y = (k0 / kw) % kh;
        let mut z = (k0 / (kw * kh)) % kd;
        let mut c = k0 / (kw * kh * kd);
        for k in 0..kc {
            let d = dst.add(k * nr);
            let chan = c * plane;
            let dz = (z * g.dl[0]) as isize;
            let dy = (y * g.dl[1]) as isize;
            let dx = (x * g.dl[2]) as isize;
            for sg in segs.iter() {
                let dd = d.add(sg.start);
                let iz = sg.iz0 + dz;
                let iy = sg.iy0 + dy;
                if iz < 0 || iz >= g.d as isize || iy < 0 || iy >= g.h as isize {
                    for t in 0..sg.len {
                        *dd.add(t) = 0.0;
                    }
                    continue;
                }
                let ix0 = sg.ix0 + dx;
                let (lo, hi) = valid_range(ix0, g.s[2], g.w, sg.len);
                let row = inp.add(sg.img + chan + (iz as usize * g.h + iy as usize) * g.w);
                for t in 0..lo {
                    *dd.add(t) = 0.0;
                }
                if g.s[2] == 1 {
                    copy_small(row.offset(ix0 + lo as isize), dd.add(lo), hi - lo);
                } else {
                    let s = g.s[2] as isize;
                    for t in lo..hi {
                        *dd.add(t) = *row.offset(ix0 + t as isize * s);
                    }
                }
                for t in hi..sg.len {
                    *dd.add(t) = 0.0;
                }
            }
            for j in cols..nr {
                *d.add(j) = 0.0;
            }
            x += 1;
            if x == kw {
                x = 0;
                y += 1;
                if y == kh {
                    y = 0;
                    z += 1;
                    if z == kd {
                        z = 0;
                        c += 1;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn pack_b_im2col_t(inp: *const f32, g: &ConvGeom, j0: usize, cols: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    // Rows: output pixels k0..k0+kc. Columns: kernel taps j0..j0+cols.
    let (kd, kh, kw) = (g.k[0], g.k[1], g.k[2]);
    let plane = g.plane();
    let mut tap = [(0usize, 0isize, 0isize, 0isize); MAX_NR];
    for j in 0..cols {
        let t = j0 + j;
        let x = t % kw;
        let y = (t / kw) % kh;
        let z = (t / (kw * kh)) % kd;
        let c = t / (kw * kh * kd);
        tap[j] = (c * plane, (z * g.dl[0]) as isize, (y * g.dl[1]) as isize, (x * g.dl[2]) as isize);
    }
    if g.p == [0, 0, 0] {
        let hw = (g.h * g.w) as isize;
        let sx = g.s[2];
        let mut kk = k0;
        while kk < k0 + kc {
            let sg = seg_at(g, kk, k0 + kc, k0);
            kk += sg.len;
            let base = sg.img as isize + sg.iz0 * hw + sg.iy0 * g.w as isize + sg.ix0;
            for (j, &(chan, dz, dy, dx)) in tap.iter().enumerate().take(cols) {
                let row = inp.offset(base + chan as isize + dz * hw + dy * g.w as isize + dx);
                let d = dst.add(sg.start * nr + j);
                for t in 0..sg.len {
                    *d.add(t * nr) = *row.add(t * sx);
                }
            }
        }
    } else {
        let mut kk = k0;
        while kk < k0 + kc {
            let sg = seg_at(g, kk, k0 + kc, k0);
            kk += sg.len;
            for j in 0..cols {
                let (chan, dz, dy, dx) = tap[j];
                let iz = sg.iz0 + dz;
                let iy = sg.iy0 + dy;
                let d = dst.add(sg.start * nr + j);
                if iz < 0 || iz >= g.d as isize || iy < 0 || iy >= g.h as isize {
                    for t in 0..sg.len {
                        *d.add(t * nr) = 0.0;
                    }
                    continue;
                }
                let ix0 = sg.ix0 + dx;
                let (lo, hi) = valid_range(ix0, g.s[2], g.w, sg.len);
                let row = inp.add(sg.img + chan + (iz as usize * g.h + iy as usize) * g.w);
                for t in 0..lo {
                    *d.add(t * nr) = 0.0;
                }
                let s = g.s[2] as isize;
                for t in lo..hi {
                    *d.add(t * nr) = *row.offset(ix0 + t as isize * s);
                }
                for t in hi..sg.len {
                    *d.add(t * nr) = 0.0;
                }
            }
        }
    }
    if cols < nr {
        for k in 0..kc {
            for j in cols..nr {
                *dst.add(k * nr + j) = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

#[repr(C, align(64))]
struct Tile([f32; MAX_MR * MAX_NR]);

/// Write `rows x cols` of a scratch tile (row stride `tld`, starting at column `jt`) to C at
/// (i0, j0), adding when `acc`, then apply the epilogue if `last`. Runs that are contiguous
/// in C are copied as slices.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn store_tile(c: &Mat, cptr: *mut f32, tile: &[f32], tld: usize, jt: usize, i0: usize, j0: usize, rows: usize, cols: usize, acc: bool, last: bool, epi: &Epilogue) {
    if c.cs == 1 && (c.cg == usize::MAX || (j0 % c.cg) + cols <= c.cg) {
        let off0 = c.off(i0, j0);
        for i in 0..rows {
            let d = std::slice::from_raw_parts_mut(cptr.add(off0 + i * c.rs), cols);
            let s = &tile[i * tld + jt..i * tld + jt + cols];
            if acc {
                for (d, s) in d.iter_mut().zip(s) {
                    *d += *s;
                }
            } else {
                d.copy_from_slice(s);
            }
        }
        if last && !epi.is_noop() {
            epilogue_rows(cptr.add(off0), off0, c.rs, i0, j0, rows, cols, epi);
        }
        return;
    }
    for i in 0..rows {
        for j in 0..cols {
            let p = cptr.add(c.off(i0 + i, j0 + j));
            let v = tile[i * tld + jt + j];
            *p = if acc { *p + v } else { v };
        }
    }
    if last && !epi.is_noop() {
        epilogue_block(c, cptr, i0, j0, rows, cols, epi);
    }
}

/// One packed B panel kept in L1 (fused pack-and-compute mode).
const PANEL_CAP: usize = 8192;
#[repr(C, align(64))]
struct PanelBuf([f32; PANEL_CAP]);

/// Multiply all row tiles `[i_start, i_end)` of the packed A block against one packed B panel.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn compute_panel(
    kern: &Kernel, c: &Mat, cptr: *mut f32, a_block: *const f32, a_row0: usize, bp: *const f32, m: usize, n: usize, j0: usize,
    i_start: usize, i_end: usize, kcur: usize, acc: bool, last: bool, epi: &Epilogue,
) {
    let (mr, nr) = (kern.mr, kern.nr);
    let cols = nr.min(n - j0);
    let contiguous_cols = c.cs == 1 && (c.cg == usize::MAX || (j0 % c.cg) + cols <= c.cg);
    let mut tile = Tile([0.0; MAX_MR * MAX_NR]);
    let mut i0 = i_start;
    while i0 < i_end {
        let rows = mr.min(m - i0);
        let ap = a_block.add(((i0 - a_row0) / mr) * mr * kcur);
        if rows == mr && cols == nr && contiguous_cols {
            let off0 = c.off(i0, j0);
            let cp = cptr.add(off0);
            (kern.ukr)(kcur, ap, bp, cp, c.rs, acc);
            if last && !epi.is_noop() {
                epilogue_rows(cp, off0, c.rs, i0, j0, rows, cols, epi);
            }
        } else {
            (kern.ukr)(kcur, ap, bp, tile.0.as_mut_ptr(), nr, false);
            store_tile(c, cptr, &tile.0, nr, 0, i0, j0, rows, cols, acc, last, epi);
        }
        i0 += mr;
    }
}

/// Apply the epilogue to the `rows x cols` block at (i0, j0).
#[inline(always)]
unsafe fn epilogue_block(c: &Mat, cptr: *mut f32, i0: usize, j0: usize, rows: usize, cols: usize, epi: &Epilogue) {
    for i in 0..rows {
        let rb = if epi.bias_per_row { epi.bias.map(|b| b[i0 + i]).unwrap_or(0.0) } else { 0.0 };
        for j in 0..cols {
            let o = c.off(i0 + i, j0 + j);
            let p = cptr.add(o);
            let mut v = *p + rb;
            if let Some(r) = epi.residual {
                v += *r.get().add(o);
            }
            if !epi.bias_per_row {
                if let Some(b) = epi.bias {
                    v += b[j0 + j];
                }
            }
            *p = epi.act.apply(v);
        }
    }
}

/// Contiguous-row fast path of the epilogue.
#[inline(always)]
unsafe fn epilogue_rows(p: *mut f32, off0: usize, ldc: usize, i0: usize, j0: usize, rows: usize, cols: usize, epi: &Epilogue) {
    for i in 0..rows {
        let row = std::slice::from_raw_parts_mut(p.add(i * ldc), cols);
        let res = epi.residual.map(|r| std::slice::from_raw_parts(r.get().add(off0 + i * ldc), cols));
        let (bs, bv) = match (epi.bias, epi.bias_per_row) {
            (Some(b), true) => (Some(b[i0 + i]), None),
            (Some(b), false) => (None, Some(&b[j0..j0 + cols])),
            (None, _) => (None, None),
        };
        epilogue_row(row, res, bs, bv, epi.act);
    }
}

/// One fused pass: `v = act(((v + residual) + bias))`, in the same order as the unfused
/// definition (so results are bit-identical).
#[inline(always)]
fn epi_pass<F: Fn(f32) -> f32>(row: &mut [f32], res: Option<&[f32]>, bs: Option<f32>, bv: Option<&[f32]>, act: F) {
    match (res, bs, bv) {
        (Some(r), Some(b), _) => row.iter_mut().zip(r).for_each(|(v, x)| *v = act((*v + *x) + b)),
        (Some(r), None, Some(bb)) => row.iter_mut().zip(r).zip(bb).for_each(|((v, x), b)| *v = act((*v + *x) + *b)),
        (Some(r), None, None) => row.iter_mut().zip(r).for_each(|(v, x)| *v = act(*v + *x)),
        (None, Some(b), _) => row.iter_mut().for_each(|v| *v = act(*v + b)),
        (None, None, Some(bb)) => row.iter_mut().zip(bb).for_each(|(v, b)| *v = act(*v + *b)),
        (None, None, None) => row.iter_mut().for_each(|v| *v = act(*v)),
    }
}

crate::multiversion! {
    fn epilogue_row(row: &mut [f32], res: Option<&[f32]>, bs: Option<f32>, bv: Option<&[f32]>, act: Act) {
        match act {
            Act::None => epi_pass(row, res, bs, bv, |x| x),
            Act::Relu => epi_pass(row, res, bs, bv, |x| x.max(0.0)),
            Act::Relu6 => epi_pass(row, res, bs, bv, |x| x.clamp(0.0, 6.0)),
            Act::LeakyRelu(a) => epi_pass(row, res, bs, bv, |x| if x >= 0.0 { x } else { a * x }),
        }
    }
}

/// `C (+)= A * B` then the epilogue. `C` is `m x n`, described by `c` (its `ptr` is written).
///
/// * `accumulate == false`: `C = A*B` (old contents ignored).
/// * `accumulate == true`:  `C += A*B`.
#[allow(clippy::too_many_arguments)]
pub fn gemm(m: usize, n: usize, k: usize, a: ASrc, b: BSrc, c: Mat, accumulate: bool, epi: Epilogue) {
    if m == 0 || n == 0 {
        return;
    }
    let cptr = SyncPtr(c.ptr as *mut f32);
    // Split-K: a small output with a long inner dimension (e.g. a conv weight gradient, which
    // sums over every pixel) gives too little work per K-block to parallelise well. Each
    // thread then computes a partial product over its own K range, and the partials are summed.
    let threads = num_threads();
    let splits = threads.min(k / 1024);
    if splits > 1 && m * n <= 128 * 1024 && k >= 4096 && matches!(a, ASrc::Mat(_)) && !crate::runtime::parallel::in_worker() {
        let mut ws = Workspace::new(splits * m * n);
        let wp = SyncPtr(ws.ptr());
        let chunk = k.div_ceil(splits).div_ceil(16) * 16;
        let splits = k.div_ceil(chunk);
        parallel_for(splits, |sidx| {
            let lo = sidx * chunk;
            let hi = (lo + chunk).min(k);
            // SAFETY: each split owns its partial buffer; nested gemm runs on this thread.
            let part = Mat::rowmajor(unsafe { wp.get().add(sidx * m * n) }, n);
            gemm_range(m, n, lo, hi, a, b, part, false, Epilogue::none());
        });
        // Reduce partials (and apply the epilogue) in row bands.
        parallel_for(m, |i| {
            // SAFETY: each task owns row i of C.
            unsafe {
                for jj in 0..n {
                    let mut v = *wp.get().add(i * n + jj);
                    for sidx in 1..splits {
                        v += *wp.get().add(sidx * m * n + i * n + jj);
                    }
                    let p = cptr.get().add(c.off(i, jj));
                    *p = if accumulate { *p + v } else { v };
                }
                if !epi.is_noop() {
                    epilogue_block(&c, cptr.get(), i, 0, 1, n, &epi);
                }
            }
        });
        return;
    }
    gemm_range(m, n, 0, k, a, b, c, accumulate, epi);
}

/// `gemm` restricted to the inner-dimension range `k_lo..k_hi` (absolute indices into A's
/// columns and B's rows).
#[allow(clippy::too_many_arguments)]
fn gemm_range(m: usize, n: usize, k_lo: usize, k_hi: usize, a: ASrc, b: BSrc, c: Mat, accumulate: bool, epi: Epilogue) {
    let k = k_hi;
    let klen = k_hi - k_lo;
    let cptr = SyncPtr(c.ptr as *mut f32);
    if klen == 0 {
        // SAFETY: caller guarantees C is a valid m x n view.
        unsafe {
            if !accumulate {
                for i in 0..m {
                    for j in 0..n {
                        *cptr.get().add(c.off(i, j)) = 0.0;
                    }
                }
            }
            if !epi.is_noop() {
                epilogue_block(&c, cptr.get(), 0, 0, m, n, &epi);
            }
        }
        return;
    }
    let kern = kernel();
    let (mr, nr) = (kern.mr, kern.nr);
    if let ASrc::Packed(p) = a {
        assert!(p.m == m && p.k == k && k_lo == 0, "packed A has the wrong shape");
        if p.kid != kern.id || p.mr != mr || p.kc != k_block(&kern, k) {
            panic!("PackedA was packed for a different kernel");
        }
    }
    let threads = num_threads();
    let nc = kern.nc.min(n.div_ceil(nr) * nr);
    let kcb = k_block(&kern, klen);
    let kc_max = kcb.min(klen);
    let mpad = m.div_ceil(mr) * mr;
    let a_panels = mpad / mr;

    let mut wb = Workspace::new(kc_max * nc);
    let bpk = SyncPtr(wb.ptr());
    let packed_a_needed = matches!(a, ASrc::Mat(_));
    let mut wa = Workspace::new(if packed_a_needed { mpad * kc_max } else { 16 });
    let apk = SyncPtr(wa.ptr());

    // Compute-task decomposition (independent of jc/pc).
    let mc = {
        // Shrink MC if that is the only way to get enough parallelism.
        let mut mc = kern.mc.min(mpad);
        let b_panels = nc.div_ceil(nr);
        while mc > mr && m.div_ceil(mc) * b_panels < threads * 2 {
            mc = (mc / 2).div_ceil(mr) * mr;
        }
        mc.max(mr)
    };

    // Fused mode: when all of A's K-block fits in L2, each task packs one B panel into an
    // L1 buffer and runs every row tile against it, so packed B never goes to memory.
    if mpad * kc_max <= 64 * 1024 && kc_max * nr <= PANEL_CAP && std::env::var_os("VANILLA_NO_FUSED_PACK").is_none() {
        let b_panels = n.div_ceil(nr);
        let chunks = (threads * 4).min(b_panels);
        let per = b_panels.div_ceil(chunks);
        let chunks = b_panels.div_ceil(per);
        for pc in (k_lo..k).step_by(kcb) {
            let kcur = kcb.min(k - pc);
            let acc = accumulate || pc > k_lo;
            let last = pc + kcur >= k;
            let a_block: SyncConstPtr<f32> = match a {
                ASrc::Packed(p) => SyncConstPtr(p.block(pc)),
                ASrc::Mat(am) => {
                    let grain = if a_panels * kcur * mr < 32 * 1024 { a_panels } else { 1 };
                    parallel_for(a_panels.div_ceil(grain), |g| {
                        for t in g * grain..((g + 1) * grain).min(a_panels) {
                            // SAFETY: disjoint destination panels.
                            unsafe { pack_a_panel(&am, m, t * mr, pc, kcur, mr, apk.get().add(t * mr * kcur)) };
                        }
                    });
                    SyncConstPtr(apk.get() as *const f32)
                }
            };
            parallel_for(chunks, |ci| {
                let mut buf = PanelBuf([0.0; PANEL_CAP]);
                for q in ci * per..((ci + 1) * per).min(b_panels) {
                    let j0 = q * nr;
                    // SAFETY: each task owns the C columns of its panels; buffers are local.
                    unsafe {
                        pack_b_panel(&b, n, j0, pc, kcur, nr, buf.0.as_mut_ptr());
                        compute_panel(&kern, &c, cptr.get(), a_block.get(), 0, buf.0.as_ptr(), m, n, j0, 0, m, kcur, acc, last, &epi);
                    }
                }
            });
        }
        return;
    }

    // Whole-B mode: few columns, long K (e.g. late conv layers at batch 1). Pack all of B
    // once, then let every task run the full K loop for its own C block, so there is one
    // barrier instead of one per K-block. Tasks pack their own A panels when A is not packed.
    let npad = n.div_ceil(nr) * nr;
    let kblocks = klen.div_ceil(kcb);
    if n <= nc && kblocks >= 2 && klen * npad <= 512 * 1024 {
        let b_panels = npad / nr;
        let mut wbb = Workspace::new(klen * npad);
        let bfull = SyncPtr(wbb.ptr());
        // Block pc starts at offset (pc - k_lo) * npad; panel q of it at + q * nr * kcur.
        let jobs = kblocks * b_panels;
        let grain = if jobs * kcb * nr < 64 * 1024 { jobs } else { 1 };
        parallel_for(jobs.div_ceil(grain), |g| {
            for t in g * grain..((g + 1) * grain).min(jobs) {
                let (bi, q) = (t / b_panels, t % b_panels);
                let pc = k_lo + bi * kcb;
                let kcur = kcb.min(k - pc);
                // SAFETY: disjoint destination panels inside the workspace.
                unsafe { pack_b_panel(&b, n, q * nr, pc, kcur, nr, bfull.get().add((pc - k_lo) * npad + q * nr * kcur)) };
            }
        });
        // Task = 4 row panels x a third of the columns: enough tasks to balance 6+ threads,
        // while each A panel (often large weights here) is streamed only ~3 times and each
        // task reuses its B columns across 4 panels. (Swept on Zen 2 with 14x14x256 and
        // 7x7x512 convs at batch 1.)
        let m_panels = m.div_ceil(mr);
        let n_chunks = b_panels.min(3);
        let mut mcp = 4.min(kern.mc / mr).max(1);
        while mcp > 1 && m_panels.div_ceil(mcp) * n_chunks < threads * 2 {
            mcp /= 2;
        }
        let mc = mcp * mr;
        let m_blocks = m.div_ceil(mc);
        let per = b_panels.div_ceil(n_chunks);
        let n_chunks = b_panels.div_ceil(per);
        let a_mat = if let ASrc::Mat(am) = a { Some(am) } else { None };
        parallel_for(m_blocks * n_chunks, |t| {
            let (mb, nch) = (t % m_blocks, t / m_blocks);
            let i_start = mb * mc;
            let i_end = (i_start + mc).min(m);
            let rows_pad = (i_end - i_start).div_ceil(mr) * mr;
            let mut abuf = if a_mat.is_some() { Some(crate::tensor::memory::AlignedBuf::new_uninit(rows_pad * kcb)) } else { None };
            for pc in (k_lo..k).step_by(kcb) {
                let kcur = kcb.min(k - pc);
                let acc = accumulate || pc > k_lo;
                let last = pc + kcur >= k;
                // A block for rows i_start.., laid out like the packed A (panel p at p*mr*kcur).
                let ablk: *const f32 = match (&a, abuf.as_mut()) {
                    (ASrc::Packed(p), _) => unsafe { p.block(pc).add((i_start / mr) * mr * kcur) },
                    (ASrc::Mat(am), Some(buf)) => {
                        let d = buf.as_mut_ptr();
                        let mut i0 = i_start;
                        while i0 < i_end {
                            // SAFETY: buf holds rows_pad x kcb floats.
                            unsafe { pack_a_panel(am, m, i0, pc, kcur, mr, d.add((i0 - i_start) * kcur)) };
                            i0 += mr;
                        }
                        d as *const f32
                    }
                    _ => unreachable!(),
                };
                for q in nch * per..((nch + 1) * per).min(b_panels) {
                    // SAFETY: B panel inside the workspace; C tiles owned by this task.
                    unsafe {
                        let bp = bfull.get().add((pc - k_lo) * npad + q * nr * kcur) as *const f32;
                        compute_panel(&kern, &c, cptr.get(), ablk, i_start, bp, m, n, q * nr, i_start, i_end, kcur, acc, last, &epi);
                    }
                }
            }
        });
        return;
    }

    for jc in (0..n).step_by(nc) {
        let ncur = nc.min(n - jc);
        let b_panels = ncur.div_ceil(nr);
        for pc in (k_lo..k).step_by(kcb) {
            let kcur = kcb.min(k - pc);
            let acc = accumulate || pc > k_lo;
            let last = pc + kcur >= k;

            // ---- pack A and B (in parallel) ----
            let a_tasks = if packed_a_needed { a_panels } else { 0 };
            let work = (a_tasks + b_panels) * kcur * nr;
            let pack_grain = if work < 32 * 1024 { usize::MAX } else { 1 };
            let total = a_tasks + b_panels;
            let groups = if pack_grain == usize::MAX { 1 } else { total.min(threads * 4) };
            let per = total.div_ceil(groups);
            let a_mat = if let ASrc::Mat(am) = a { Some(am) } else { None };
            parallel_for(groups, |gi| {
                for t in gi * per..((gi + 1) * per).min(total) {
                    // SAFETY: disjoint destination panels.
                    unsafe {
                        if t < a_tasks {
                            let am = a_mat.as_ref().unwrap();
                            pack_a_panel(am, m, t * mr, pc, kcur, mr, apk.get().add(t * mr * kcur));
                        } else {
                            let q = t - a_tasks;
                            pack_b_panel(&b, n, jc + q * nr, pc, kcur, nr, bpk.get().add(q * nr * kcur));
                        }
                    }
                }
            });

            let a_block: SyncConstPtr<f32> = match a {
                ASrc::Packed(p) => SyncConstPtr(p.block(pc)),
                ASrc::Mat(_) => SyncConstPtr(apk.get() as *const f32),
            };

            // ---- compute ----
            let m_blocks = m.div_ceil(mc);
            let want = threads * 3;
            let n_chunks = want.div_ceil(m_blocks).clamp(1, b_panels);
            let panels_per_chunk = b_panels.div_ceil(n_chunks);
            let n_chunks = b_panels.div_ceil(panels_per_chunk);
            parallel_for(m_blocks * n_chunks, |t| {
                let (mb, nchunk) = (t % m_blocks, t / m_blocks);
                let i_start = mb * mc;
                let i_end = (i_start + mc).min(m);
                let q_start = nchunk * panels_per_chunk;
                let q_end = (q_start + panels_per_chunk).min(b_panels);
                for q in q_start..q_end {
                    let j0 = jc + q * nr;
                    let bp = unsafe { bpk.get().add(q * nr * kcur) } as *const f32;
                    // SAFETY: tiles are disjoint across tasks; panels are valid.
                    unsafe { compute_panel(&kern, &c, cptr.get(), a_block.get(), 0, bp, m, n, j0, i_start, i_end, kcur, acc, last, &epi) };
                }
            });
        }
    }
}

/// Useful fraction of the columns computed by direct convolution, per tiling mode:
/// `(row, flat)`. Row mode tiles each output row separately (wastes the last tile's tail);
/// flat mode runs tiles across rows of the padded-width layout (wastes the padding columns).
fn direct_efficiencies(g: &ConvGeom, nr: usize) -> (f64, f64) {
    let pg = PhaseGeom::new(g);
    let row = g.ow as f64 / (g.ow.div_ceil(nr) * nr) as f64;
    let span = ((g.od - 1) * pg.hq + (g.oh - 1)) * pg.wq + g.ow;
    let flat = (g.od * g.oh * g.ow) as f64 / (span.div_ceil(nr) * nr) as f64;
    (row, flat)
}

/// Fraction of computed columns that are useful in direct convolution (best tiling mode).
pub fn direct_conv_efficiency(g: &ConvGeom) -> f64 {
    let (row, flat) = direct_efficiencies(g, kernel().nr);
    row.max(flat)
}

/// Layout of a convolution input prepared for [`conv_direct`]: zero padded, then split into
/// `s0*s1*s2` stride phases per channel (space-to-depth), so that for every kernel tap the
/// inputs of consecutive output pixels along x are consecutive in memory.
///
/// Channel `c`, phase `(a, b, e)`, element `(zq, yq, xq)` holds padded input
/// `(zq*s0 + a, yq*s1 + b, xq*s2 + e)` at `c*chan + ((a*s1 + b)*s2 + e)*qplane + (zq*hq + yq)*wq + xq`.
/// With stride 1 this is just the padded input.
#[derive(Clone, Copy, Debug)]
pub struct PhaseGeom {
    pub s: [usize; 3],
    pub dq: usize,
    pub hq: usize,
    pub wq: usize,
    pub qplane: usize,
    pub chan: usize,
}

impl PhaseGeom {
    /// For a conv whose geometry `g` still carries its padding.
    pub fn new(g: &ConvGeom) -> PhaseGeom {
        let pd = [g.d + 2 * g.p[0], g.h + 2 * g.p[1], g.w + 2 * g.p[2]];
        let (dq, hq, wq) = (pd[0].div_ceil(g.s[0]), pd[1].div_ceil(g.s[1]), pd[2].div_ceil(g.s[2]));
        let qplane = dq * hq * wq;
        PhaseGeom { s: g.s, dq, hq, wq, qplane, chan: g.s[0] * g.s[1] * g.s[2] * qplane }
    }
}

/// Direct convolution: `C[m, pixels] = A[m, cin*kvol] * im2col(x)` without packing B.
///
/// `inp` holds `x` (from its first channel of interest; images `bstride` floats apart) in
/// the [`PhaseGeom`] layout of `g`, and must be readable for `kernel().nr` floats past its
/// end: tiles that overhang an output row read (and then discard) a few neighbouring floats.
#[allow(clippy::too_many_arguments)]
pub fn conv_direct(m: usize, a: ASrc, inp: *const f32, g: &ConvGeom, cin: usize, bstride: usize, nimg: usize, c: Mat, epi: Epilogue) {
    let pg = PhaseGeom::new(g);
    let kern = kernel();
    let (mr, nr) = (kern.mr, kern.nr);
    let kvol = g.kvol();
    let k = cin * kvol;
    let mut offs = Vec::with_capacity(k);
    for ci in 0..cin {
        for z in 0..g.k[0] {
            for y in 0..g.k[1] {
                for x in 0..g.k[2] {
                    let (tz, ty, tx) = (z * g.dl[0], y * g.dl[1], x * g.dl[2]);
                    let phase = ((tz % g.s[0]) * g.s[1] + ty % g.s[1]) * g.s[2] + tx % g.s[2];
                    let o = ci * pg.chan + phase * pg.qplane + ((tz / g.s[0]) * pg.hq + ty / g.s[1]) * pg.wq + tx / g.s[2];
                    offs.push(o as isize);
                }
            }
        }
    }
    let owned;
    let pa: &PackedA = match a {
        ASrc::Packed(p) => {
            assert!(p.m == m && p.k == k && p.kid == kern.id, "packed A does not match");
            p
        }
        ASrc::Mat(am) => {
            owned = PackedA::pack(m, k, am);
            &owned
        }
    };
    let kcb = pa.kc;
    let (od, oh, ow) = (g.od, g.oh, g.ow);
    let opix = od * oh * ow;
    let rows_total = nimg * od * oh;
    let tiles = ow.div_ceil(nr);
    let threads = num_threads();
    let cptr = SyncPtr(c.ptr as *mut f32);
    let (eff_row, eff_flat) = direct_efficiencies(g, nr);
    if eff_flat > eff_row + 0.02 {
        // Flat mode: tile the image's "virtual pixels" v = (oz*hq + oy)*wq + ox, where ox runs
        // over the padded width wq. Input for v is at v + offs[k], so tiles may straddle
        // rows; columns with ox >= ow (or oy >= oh) are computed and dropped.
        let (hq, wq) = (pg.hq, pg.wq);
        let span = ((od - 1) * hq + (oh - 1)) * wq + ow;
        let tiles_img = span.div_ceil(nr);
        let total = nimg * tiles_img;
        let tile_flops = 2 * m * nr * k;
        let per = total.div_ceil(threads * 4).max((65536 / tile_flops.max(1)).max(1)).min(total.max(1));
        let ntasks = total.div_ceil(per);
        let inp = SyncConstPtr(inp);
        let offs = SyncConstPtr(offs.as_ptr());
        parallel_for(ntasks, |t| {
            let mut tile = Tile([0.0; MAX_MR * MAX_NR]);
            for ti in t * per..((t + 1) * per).min(total) {
                let b = ti / tiles_img;
                let v0 = (ti % tiles_img) * nr;
                let cols = nr.min(span - v0);
                for pc in (0..k).step_by(kcb) {
                    let kcur = kcb.min(k - pc);
                    let acc = pc > 0;
                    let last = pc + kcur >= k;
                    let ablk = pa.block(pc);
                    let mut i0 = 0;
                    while i0 < m {
                        let rows = mr.min(m - i0);
                        // SAFETY: reads stay inside the input plus nr slack; each task writes
                        // only the output pixels of its own tiles.
                        unsafe {
                            let ap = ablk.add((i0 / mr) * mr * kcur);
                            let bb = inp.get().add(b * bstride + v0);
                            (kern.ukr_ind)(kcur, ap, bb, offs.get().add(pc), tile.0.as_mut_ptr(), nr, false);
                            let mut j = 0;
                            while j < cols {
                                let v = v0 + j;
                                let ox = v % wq;
                                let rem = v / wq;
                                let (oy, oz) = (rem % hq, rem / hq);
                                let run = (wq - ox).min(cols - j);
                                if ox < ow && oy < oh {
                                    let len = (ow - ox).min(run);
                                    let jcol = b * opix + (oz * oh + oy) * ow + ox;
                                    store_tile(&c, cptr.get(), &tile.0, nr, j, i0, jcol, rows, len, acc, last, &epi);
                                }
                                j += run;
                            }
                        }
                        i0 += mr;
                    }
                }
            }
        });
        return;
    }
    // Row mode. Task = a run of output rows. Aim for a few tasks per thread, but keep each
    // task big enough (>= ~64 kFLOP) that claiming it is negligible.
    let row_flops = 2 * m * ow * k;
    let per = rows_total.div_ceil(threads * 4).max((65536 / row_flops.max(1)).max(1)).min(rows_total.max(1));
    let ntasks = rows_total.div_ceil(per);
    let inp = SyncConstPtr(inp);
    let offs = SyncConstPtr(offs.as_ptr());
    parallel_for(ntasks, |t| {
        let mut tile = Tile([0.0; MAX_MR * MAX_NR]);
        for r in t * per..((t + 1) * per).min(rows_total) {
            let b = r / (od * oh);
            let rr = r % (od * oh);
            let (oz, oy) = (rr / oh, rr % oh);
            let in_base = b * bstride + (oz * pg.hq + oy) * pg.wq;
            let j_row = b * opix + rr * ow;
            for pc in (0..k).step_by(kcb) {
                let kcur = kcb.min(k - pc);
                let acc = pc > 0;
                let last = pc + kcur >= k;
                let ablk = pa.block(pc);
                let mut i0 = 0;
                while i0 < m {
                    let rows = mr.min(m - i0);
                    // SAFETY: A panel in bounds; B reads stay inside the input (+ nr slack);
                    // each task writes only its own output rows.
                    unsafe {
                        let ap = ablk.add((i0 / mr) * mr * kcur);
                        for tx in 0..tiles {
                            let ox = tx * nr;
                            let cols = nr.min(ow - ox);
                            let bb = inp.get().add(in_base + ox);
                            let j0 = j_row + ox;
                            let op_ = offs.get().add(pc);
                            if rows == mr && cols == nr && c.cs == 1 {
                                let off0 = c.off(i0, j0);
                                let cp = cptr.get().add(off0);
                                (kern.ukr_ind)(kcur, ap, bb, op_, cp, c.rs, acc);
                                if last && !epi.is_noop() {
                                    epilogue_rows(cp, off0, c.rs, i0, j0, rows, cols, &epi);
                                }
                            } else {
                                (kern.ukr_ind)(kcur, ap, bb, op_, tile.0.as_mut_ptr(), nr, false);
                                store_tile(&c, cptr.get(), &tile.0, nr, 0, i0, j0, rows, cols, acc, last, &epi);
                            }
                        }
                    }
                    i0 += mr;
                }
            }
        }
    });
}

/// Convolution weight gradient without im2col:
/// `dW[co, tap] = sum_pixels dy[co, pixel] * x[tap at pixel]` for one group.
///
/// Computes `dW^T = im2col(x) * dy^T` with A read directly from the (pre-padded, `g.p == 0`)
/// input and only `dy^T` packed. Pixels are split across threads (each with a private
/// partial result, summed at the end), so it suits outputs of modest size.
/// `dy` is a `cout x pixels` view, `dw` row-major `cout x (cin*kvol)`.
#[allow(clippy::too_many_arguments)]
pub fn conv_weight_grad_direct(cout: usize, dy: Mat, inp: *const f32, g: &ConvGeom, cin: usize, nimg: usize, dw: *mut f32) {
    assert!(g.p == [0, 0, 0], "conv_weight_grad_direct needs pre-padded input");
    let kern = kernel();
    let (mr, nr) = (kern.mr, kern.nr);
    let kvol = g.kvol();
    let taps = cin * kvol;
    let (hw, w) = ((g.h * g.w) as isize, g.w as isize);
    let plane = g.plane() as isize;
    let mut toffs = Vec::with_capacity(taps.div_ceil(mr) * mr);
    for ci in 0..cin as isize {
        for z in 0..g.k[0] {
            for y in 0..g.k[1] {
                for x in 0..g.k[2] {
                    toffs.push(ci * plane + (z * g.dl[0]) as isize * hw + (y * g.dl[1]) as isize * w + (x * g.dl[2]) as isize);
                }
            }
        }
    }
    let last_off = *toffs.last().unwrap();
    toffs.resize(taps.div_ceil(mr) * mr, last_off); // tail rows read valid data, then are dropped
    let cpad = cout.div_ceil(nr) * nr;
    let (od, oh, ow) = (g.od, g.oh, g.ow);
    let opix = od * oh * ow;
    let rows_total = nimg * od * oh;
    let threads = num_threads();
    let splits = threads.min(rows_total).max(1);
    let per = rows_total.div_ceil(splits);
    let splits = rows_total.div_ceil(per);
    let part_len = taps * cpad;
    let mut ws = Workspace::new(splits * part_len);
    let wp = SyncPtr(ws.ptr());
    let blk_rows = (256 / ow).max(1);
    let (s0, s1, s2) = (g.s[0], g.s[1], g.s[2]);
    let inp = SyncConstPtr(inp);
    let toffs = SyncConstPtr(toffs.as_ptr());
    parallel_for(splits, |sidx| {
        // SAFETY: each split owns its partial buffer; all reads are inside the padded input.
        unsafe {
            let part = wp.get().add(sidx * part_len);
            std::ptr::write_bytes(part, 0, part_len);
            let mut bbuf = crate::tensor::memory::AlignedBuf::new_uninit(blk_rows * ow * cpad);
            let bpk = bbuf.as_mut_ptr();
            let mut row_offs = vec![0isize; blk_rows];
            let mut tile = Tile([0.0; MAX_MR * MAX_NR]);
            let r_end = ((sidx + 1) * per).min(rows_total);
            let mut r0 = sidx * per;
            while r0 < r_end {
                let nrows = blk_rows.min(r_end - r0);
                let npx = nrows * ow;
                // Pack dy^T for these pixels: panel q holds b[p*nr + j] = dy[q*nr + j, pixel p].
                for (ri, r) in (r0..r0 + nrows).enumerate() {
                    let b = r / (od * oh);
                    let rr = r % (od * oh);
                    let (oz, oy) = (rr / oh, rr % oh);
                    row_offs[ri] = (b * g.batch_stride + oz * s0 * hw as usize + oy * s1 * g.w) as isize;
                    let j_row = b * opix + rr * ow;
                    for co in 0..cpad {
                        let (q, jj) = (co / nr, co % nr);
                        let dst = bpk.add(q * npx * nr + ri * ow * nr + jj);
                        if co < cout {
                            let src = (dy.ptr).add(dy.off(co, j_row));
                            if dy.cs == 1 {
                                for ox in 0..ow {
                                    *dst.add(ox * nr) = *src.add(ox);
                                }
                            } else {
                                for ox in 0..ow {
                                    *dst.add(ox * nr) = *(dy.ptr).add(dy.off(co, j_row + ox));
                                }
                            }
                        } else {
                            for ox in 0..ow {
                                *dst.add(ox * nr) = 0.0;
                            }
                        }
                    }
                }
                for q in 0..cpad / nr {
                    let bp = bpk.add(q * npx * nr) as *const f32;
                    let mut i0 = 0;
                    while i0 < taps {
                        let rows = mr.min(taps - i0);
                        let ao = toffs.get().add(i0);
                        let cp = part.add(i0 * cpad + q * nr);
                        if rows == mr {
                            (kern.ukr_inda)(nrows, ow, inp.get(), row_offs.as_ptr(), ao, s2, bp, cp, cpad, true);
                        } else {
                            (kern.ukr_inda)(nrows, ow, inp.get(), row_offs.as_ptr(), ao, s2, bp, tile.0.as_mut_ptr(), nr, false);
                            for i in 0..rows {
                                for j in 0..nr {
                                    *cp.add(i * cpad + j) += tile.0[i * nr + j];
                                }
                            }
                        }
                        i0 += mr;
                    }
                }
                r0 += nrows;
            }
        }
    });
    let dwp = SyncPtr(dw);
    parallel_for(cout, |co| {
        // SAFETY: each task owns row `co` of dW.
        unsafe {
            for t in 0..taps {
                let mut v = *wp.get().add(t * cpad + co);
                for sidx in 1..splits {
                    v += *wp.get().add(sidx * part_len + t * cpad + co);
                }
                *dwp.get().add(co * taps + t) = v;
            }
        }
    });
}

/// Convenience: row-major `C[m,n] = A[m,k] * B[k,n]` with optional transposes.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(trans_a: bool, trans_b: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32], accumulate: bool) {
    assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
    let am = if trans_a { Mat::new(a.as_ptr(), 1, m) } else { Mat::rowmajor(a.as_ptr(), k) };
    let bm = if trans_b { Mat::new(b.as_ptr(), 1, k) } else { Mat::rowmajor(b.as_ptr(), n) };
    gemm(m, n, k, ASrc::Mat(am), BSrc::Mat(bm), Mat::rowmajor(c.as_mut_ptr(), n), accumulate, Epilogue::none());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    fn naive(trans_a: bool, trans_b: bool, m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0f64;
                for p in 0..k {
                    let av = if trans_a { a[p * m + i] } else { a[i * k + p] };
                    let bv = if trans_b { b[j * k + p] } else { b[p * n + j] };
                    s += av as f64 * bv as f64;
                }
                c[i * n + j] = s;
            }
        }
        c.into_iter().map(|x| x as f32).collect()
    }

    #[test]
    fn sgemm_matches_naive() {
        let mut rng = Rng::new(1);
        for &(m, n, k) in &[(1, 1, 1), (7, 5, 3), (6, 16, 256), (13, 37, 300), (64, 100, 513), (150, 33, 70), (5, 4100, 9), (19, 21, 5000), (7, 40, 9001)] {
            for ta in [false, true] {
                for tb in [false, true] {
                    let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
                    let b: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
                    let mut c = vec![0.0; m * n];
                    sgemm(ta, tb, m, n, k, &a, &b, &mut c, false);
                    let r = naive(ta, tb, m, n, k, &a, &b);
                    for (x, y) in c.iter().zip(&r) {
                        assert!((x - y).abs() <= 1e-4 * (1.0 + y.abs()) * (k as f32).sqrt(), "{m}x{n}x{k} ta={ta} tb={tb}: {x} vs {y}");
                    }
                    // accumulate
                    sgemm(ta, tb, m, n, k, &a, &b, &mut c, true);
                    for (x, y) in c.iter().zip(&r) {
                        assert!((x - 2.0 * y).abs() <= 2e-4 * (1.0 + y.abs()) * (k as f32).sqrt());
                    }
                }
            }
        }
    }

    #[test]
    fn packed_a_and_epilogue() {
        let mut rng = Rng::new(2);
        let (m, n, k) = (23, 45, 600);
        let a: Vec<f32> = (0..m * k).map(|_| rng.normal()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.normal()).collect();
        let bias: Vec<f32> = (0..m).map(|_| rng.normal()).collect();
        let pa = PackedA::pack(m, k, Mat::rowmajor(a.as_ptr(), k));
        let mut c = vec![0.0; m * n];
        let epi = Epilogue { bias: Some(&bias), bias_per_row: true, act: Act::Relu, residual: None };
        gemm(m, n, k, ASrc::Packed(&pa), BSrc::Mat(Mat::rowmajor(b.as_ptr(), n)), Mat::rowmajor(c.as_mut_ptr(), n), false, epi);
        let r = naive(false, false, m, n, k, &a, &b);
        for i in 0..m {
            for j in 0..n {
                let want = (r[i * n + j] + bias[i]).max(0.0);
                assert!((c[i * n + j] - want).abs() < 1e-3, "{} vs {}", c[i * n + j], want);
            }
        }
    }
}
