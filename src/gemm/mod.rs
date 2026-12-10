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

pub mod kernels;

use crate::memory::Workspace;
use crate::parallel::{num_threads, parallel_for, SyncConstPtr, SyncPtr};
use crate::simd::{isa, Isa};
use kernels::*;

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
    pub id: u8,
}

pub fn kernel() -> Kernel {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2Fma => Kernel { mr: X86_MR, nr: X86_NR, kc: 256, mc: 144, nc: 4096, ukr: ukr_avx2_6x16, id: 1 },
        #[cfg(target_arch = "x86_64")]
        Isa::Avx => Kernel { mr: X86_MR, nr: X86_NR, kc: 256, mc: 96, nc: 4096, ukr: ukr_avx_6x16, id: 2 },
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => Kernel { mr: NEON_MR, nr: NEON_NR, kc: 512, mc: 128, nc: 4092, ukr: ukr_neon_8x12, id: 3 },
        _ => Kernel { mr: SCALAR_MR, nr: SCALAR_NR, kc: 256, mc: 128, nc: 4096, ukr: ukr_scalar, id: 0 },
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
    data: crate::memory::AlignedBuf,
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
        let mut data = crate::memory::AlignedBuf::new_uninit(mpad * k.max(1));
        let dst = SyncPtr(data.as_mut_ptr());
        let panels = mpad / kern.mr;
        let blocks: Vec<usize> = (0..k).step_by(kern.kc).collect();
        parallel_for(blocks.len() * panels, |t| {
            let (bi, p) = (t / panels, t % panels);
            let pc = blocks[bi];
            let kcur = kern.kc.min(k - pc);
            // SAFETY: each task writes a disjoint panel.
            unsafe {
                let d = dst.get().add(pc * mpad + p * kern.mr * kcur);
                pack_a_panel(&a, m, p * kern.mr, pc, kcur, kern.mr, d);
            }
        });
        PackedA { data, m, k, kid: kern.id, mr: kern.mr, kc: kern.kc }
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
unsafe fn pack_a_panel(a: &Mat, m: usize, i0: usize, k0: usize, kc: usize, mr: usize, dst: *mut f32) {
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
            std::ptr::copy_nonoverlapping(src, dst.add(k * mr), rows);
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

/// Pack columns `j0..j0+nr_valid` (zero padded to `nr`) and rows `k0..k0+kc` of B.
unsafe fn pack_b_panel(b: &BSrc, n: usize, j0: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    let cols = nr.min(n.saturating_sub(j0));
    match b {
        BSrc::Mat(bm) => pack_b_mat(bm, j0, cols, k0, kc, nr, dst),
        BSrc::Im2col { ptr, g } => pack_b_im2col(*ptr, g, j0, cols, k0, kc, nr, dst),
        BSrc::Im2colT { ptr, g } => pack_b_im2col_t(*ptr, g, j0, cols, k0, kc, nr, dst),
    }
}

unsafe fn pack_b_mat(b: &Mat, j0: usize, cols: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    let one_group = b.cg == usize::MAX || (j0 % b.cg) + cols <= b.cg;
    if b.cs == 1 && one_group {
        let co = b.col_off(j0);
        for k in 0..kc {
            let src = b.ptr.add((k0 + k) * b.rs + co);
            let d = dst.add(k * nr);
            std::ptr::copy_nonoverlapping(src, d, cols);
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

/// Split output-pixel range `[j0, j0+cnt)` into row segments.
#[inline]
fn segments(g: &ConvGeom, j0: usize, cnt: usize, out: &mut Vec<Seg>) {
    out.clear();
    let opix = g.opix();
    let mut j = j0;
    let end = j0 + cnt;
    while j < end {
        let b = j / opix;
        let r = j % opix;
        let ox = r % g.ow;
        let t = r / g.ow;
        let oy = t % g.oh;
        let oz = t / g.oh;
        let len = (g.ow - ox).min(end - j);
        out.push(Seg {
            start: j - j0,
            len,
            img: b * g.batch_stride,
            iz0: (oz * g.s[0]) as isize - g.p[0] as isize,
            iy0: (oy * g.s[1]) as isize - g.p[1] as isize,
            ix0: (ox * g.s[2]) as isize - g.p[2] as isize,
        });
        j += len;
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

thread_local! {
    static SEGS: std::cell::RefCell<Vec<Seg>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[allow(clippy::too_many_arguments)]
unsafe fn pack_b_im2col(inp: *const f32, g: &ConvGeom, j0: usize, cols: usize, k0: usize, kc: usize, nr: usize, dst: *mut f32) {
    SEGS.with(|segs| {
        let mut segs = segs.borrow_mut();
        segments(g, j0, cols, &mut segs);
        let (kd, kh, kw) = (g.k[0], g.k[1], g.k[2]);
        let plane = g.plane();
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
                    std::ptr::write_bytes(dd, 0, sg.len);
                    continue;
                }
                let ix0 = sg.ix0 + dx;
                let (lo, hi) = valid_range(ix0, g.s[2], g.w, sg.len);
                let row = inp.add(sg.img + chan + (iz as usize * g.h + iy as usize) * g.w);
                for t in 0..lo {
                    *dd.add(t) = 0.0;
                }
                if g.s[2] == 1 {
                    std::ptr::copy_nonoverlapping(row.offset(ix0 + lo as isize), dd.add(lo), hi - lo);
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
    });
}

#[allow(clippy::too_many_arguments)]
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
    SEGS.with(|segs| {
        let mut segs = segs.borrow_mut();
        segments(g, k0, kc, &mut segs);
        for sg in segs.iter() {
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
    });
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
        if let Some(r) = epi.residual {
            let rr = std::slice::from_raw_parts(r.get().add(off0 + i * ldc), cols);
            for (v, x) in row.iter_mut().zip(rr) {
                *v += *x;
            }
        }
        match (epi.bias, epi.bias_per_row) {
            (Some(b), true) => {
                let bv = b[i0 + i];
                for v in row.iter_mut() {
                    *v = epi.act.apply(*v + bv);
                }
            }
            (Some(b), false) => {
                let bs = &b[j0..j0 + cols];
                for (v, bv) in row.iter_mut().zip(bs) {
                    *v = epi.act.apply(*v + *bv);
                }
            }
            (None, _) => {
                for v in row.iter_mut() {
                    *v = epi.act.apply(*v);
                }
            }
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
    if k == 0 {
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
        assert!(p.m == m && p.k == k, "packed A has the wrong shape");
        if p.kid != kern.id || p.mr != mr || p.kc != kern.kc {
            panic!("PackedA was packed for a different kernel");
        }
    }
    let threads = num_threads();
    let nc = kern.nc.min(n.div_ceil(nr) * nr);
    let kc_max = kern.kc.min(k);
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

    for jc in (0..n).step_by(nc) {
        let ncur = nc.min(n - jc);
        let b_panels = ncur.div_ceil(nr);
        for pc in (0..k).step_by(kern.kc) {
            let kcur = kern.kc.min(k - pc);
            let acc = accumulate || pc > 0;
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
                let mut tile = Tile([0.0; MAX_MR * MAX_NR]);
                for q in q_start..q_end {
                    let j0 = jc + q * nr;
                    let cols = nr.min(n - j0);
                    let bp = unsafe { bpk.get().add(q * nr * kcur) } as *const f32;
                    let contiguous_cols = c.cs == 1 && (c.cg == usize::MAX || (j0 % c.cg) + cols <= c.cg);
                    let mut i0 = i_start;
                    while i0 < i_end {
                        let rows = mr.min(m - i0);
                        let ap = unsafe { a_block.get().add((i0 / mr) * mr * kcur) };
                        // SAFETY: tiles are disjoint across tasks; panels are valid.
                        unsafe {
                            if rows == mr && cols == nr && contiguous_cols {
                                let off0 = c.off(i0, j0);
                                let cp = cptr.get().add(off0);
                                (kern.ukr)(kcur, ap, bp, cp, c.rs, acc);
                                if last && !epi.is_noop() {
                                    epilogue_rows(cp, off0, c.rs, i0, j0, rows, cols, &epi);
                                }
                            } else {
                                (kern.ukr)(kcur, ap, bp, tile.0.as_mut_ptr(), nr, false);
                                for i in 0..rows {
                                    for j in 0..cols {
                                        let p = cptr.get().add(c.off(i0 + i, j0 + j));
                                        let v = tile.0[i * nr + j];
                                        *p = if acc { *p + v } else { v };
                                    }
                                }
                                if last && !epi.is_noop() {
                                    epilogue_block(&c, cptr.get(), i0, j0, rows, cols, &epi);
                                }
                            }
                        }
                        i0 += mr;
                    }
                }
            });
        }
    }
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
    use crate::rng::Rng;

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
        for &(m, n, k) in &[(1, 1, 1), (7, 5, 3), (6, 16, 256), (13, 37, 300), (64, 100, 513), (150, 33, 70), (5, 4100, 9)] {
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
