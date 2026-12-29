//! Convolutions: 1-d, 2-d and 3-d, forward and backward, all through one generic path.
//!
//! Layout is channels-first: `[N, C, L]`, `[N, C, H, W]`, `[N, C, D, H, W]`;
//! weights are `[C_out, C_in / groups, k...]`.
//!
//! Strategy:
//! * **forward**: one batched GEMM per group, `Y[Cout, N*P] = W[Cout, K] * im2col(X)[K, N*P]`.
//!   The im2col matrix is generated on the fly inside GEMM packing (never stored), the
//!   whole batch is one wide GEMM (good parallelism even for 7x7 feature maps), and bias,
//!   residual and activation are fused into the GEMM epilogue. 1x1 stride-1 convs skip
//!   im2col entirely and read the input directly.
//! * **depthwise**: a direct, vectorised kernel (GEMM with M=1 is wasteful).
//! * **grad wrt weights**: `dW[Cout, K] = dY[Cout, N*P] * im2col(X)^T`, again with
//!   on-the-fly packing.
//! * **grad wrt input**: for stride 1 this *is* a convolution of `dY` with the flipped,
//!   transposed kernel (so it reuses the fast forward path); otherwise `W^T * dY`
//!   followed by a parallel col2im, chunked to bound memory.

use crate::kernels::gemm::{gemm, Act, ASrc, BSrc, ConvGeom, Epilogue, Mat, PackedA, PhaseGeom};
use crate::tensor::memory::Workspace;
use crate::runtime::parallel::{parallel_for, SyncConstPtr, SyncPtr};
use crate::tensor::Tensor;

/// Convolution hyper-parameters, stored in 3-d form (unused leading dims are 1/0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvParams {
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub groups: usize,
}

impl ConvParams {
    /// Parameters for an `nd`-dimensional conv with the same value on every axis.
    pub fn uniform(nd: usize, stride: usize, padding: usize, dilation: usize, groups: usize) -> ConvParams {
        let mut p = ConvParams { stride: [1; 3], padding: [0; 3], dilation: [1; 3], groups };
        for i in 3 - nd..3 {
            p.stride[i] = stride;
            p.padding[i] = padding;
            p.dilation[i] = dilation;
        }
        p
    }
    pub fn conv2d(stride: usize, padding: usize) -> ConvParams {
        ConvParams::uniform(2, stride, padding, 1, 1)
    }
}

/// Output length of one spatial axis.
pub fn out_len(inp: usize, k: usize, s: usize, p: usize, d: usize) -> usize {
    let eff = d * (k - 1) + 1;
    assert!(inp + 2 * p >= eff, "kernel larger than padded input");
    (inp + 2 * p - eff) / s + 1
}

/// Resolved shapes of a conv call.
#[derive(Clone, Copy, Debug)]
pub struct ConvShape {
    pub n: usize,
    pub cin: usize,
    pub cout: usize,
    pub cin_g: usize,
    pub cout_g: usize,
    pub groups: usize,
    /// Geometry of one group's input view.
    pub g: ConvGeom,
    pub nd: usize,
}

impl ConvShape {
    pub fn new(x: &[usize], w: &[usize], p: &ConvParams) -> ConvShape {
        let nd = x.len() - 2;
        assert!((1..=3).contains(&nd), "conv expects a 3-, 4- or 5-d input, got {:?}", x);
        assert_eq!(w.len(), x.len(), "weight rank must match input rank");
        let (n, cin, cout) = (x[0], x[1], w[0]);
        let groups = p.groups.max(1);
        assert!(cin % groups == 0 && cout % groups == 0, "channels must divide groups");
        let cin_g = cin / groups;
        assert_eq!(w[1], cin_g, "weight has {} input channels per group, expected {}", w[1], cin_g);
        let mut sp = [1usize; 3];
        let mut ks = [1usize; 3];
        for i in 0..nd {
            sp[3 - nd + i] = x[2 + i];
            ks[3 - nd + i] = w[2 + i];
        }
        let o: Vec<usize> = (0..3).map(|i| out_len(sp[i], ks[i], p.stride[i], p.padding[i], p.dilation[i])).collect();
        let plane = sp[0] * sp[1] * sp[2];
        let g = ConvGeom {
            c: cin_g,
            d: sp[0],
            h: sp[1],
            w: sp[2],
            k: ks,
            s: p.stride,
            p: p.padding,
            dl: p.dilation,
            od: o[0],
            oh: o[1],
            ow: o[2],
            batch_stride: cin * plane,
        };
        ConvShape { n, cin, cout, cin_g, cout_g: cout / groups, groups, g, nd }
    }

    pub fn in_plane(&self) -> usize {
        self.g.d * self.g.h * self.g.w
    }
    pub fn out_plane(&self) -> usize {
        self.g.opix()
    }
    pub fn out_dims(&self) -> Vec<usize> {
        let mut d = vec![self.n, self.cout];
        let o = [self.g.od, self.g.oh, self.g.ow];
        d.extend_from_slice(&o[3 - self.nd..]);
        d
    }
    pub fn in_dims(&self) -> Vec<usize> {
        let mut d = vec![self.n, self.cin];
        let s = [self.g.d, self.g.h, self.g.w];
        d.extend_from_slice(&s[3 - self.nd..]);
        d
    }
    /// 1x1, stride 1, no padding: the input is already the GEMM operand.
    pub fn is_pointwise(&self) -> bool {
        self.g.kvol() == 1 && self.g.s == [1, 1, 1] && self.g.p == [0, 0, 0]
    }
    pub fn is_depthwise(&self) -> bool {
        self.groups > 1 && self.cin_g == 1 && self.g.d == 1 && self.g.k[0] == 1
    }
    pub fn flops(&self) -> f64 {
        2.0 * (self.n * self.cout * self.out_plane() * self.cin_g * self.g.kvol()) as f64
    }
}

/// Weights packed for repeated inference calls (one packed matrix per group).
pub struct PackedConvWeights {
    packs: Vec<PackedA>,
    pub cout: usize,
    pub k: usize,
}

impl PackedConvWeights {
    pub fn new(w: &Tensor, groups: usize) -> PackedConvWeights {
        let cout = w.dim(0);
        let k = w.numel() / cout;
        let cout_g = cout / groups;
        let packs = (0..groups)
            .map(|g| PackedA::pack(cout_g, k, Mat::rowmajor(unsafe { w.as_ptr().add(g * cout_g * k) }, k)))
            .collect();
        PackedConvWeights { packs, cout, k }
    }
}

/// Copy `x` into a zero-padded buffer so im2col packing never needs bounds checks.
/// Returns the padded tensor and the geometry for reading it with zero padding.
/// `None` when the conv has no padding.
fn padded_input(x: &Tensor, cs: &ConvShape) -> Option<(Tensor, ConvGeom)> {
    if cs.g.p == [0, 0, 0] {
        return None;
    }
    Some(padded_copy(x, cs, 0))
}

/// Zero-padded copy of `x` followed by `slack` extra zero floats.
fn padded_copy(x: &Tensor, cs: &ConvShape, slack: usize) -> (Tensor, ConvGeom) {
    let g = cs.g;
    let (dp, hp, wp) = (g.d + 2 * g.p[0], g.h + 2 * g.p[1], g.w + 2 * g.p[2]);
    let pplane = dp * hp * wp;
    let mut out = Tensor::empty([cs.n * cs.cin * pplane + slack]);
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    let xd = x.data();
    let ip = cs.in_plane();
    let (p0, p1, p2) = (g.p[0], g.p[1], g.p[2]);
    parallel_for(cs.n * cs.cin, |t| {
        // SAFETY: each task owns one padded plane; every element is written exactly once.
        let dst = unsafe { std::slice::from_raw_parts_mut(op.get().add(t * pplane), pplane) };
        let src = &xd[t * ip..(t + 1) * ip];
        let slab = hp * wp;
        dst[..p0 * slab].fill(0.0);
        dst[(p0 + g.d) * slab..].fill(0.0);
        for z in 0..g.d {
            let zs = &mut dst[(z + p0) * slab..(z + p0 + 1) * slab];
            zs[..p1 * wp].fill(0.0);
            zs[(p1 + g.h) * wp..].fill(0.0);
            for y in 0..g.h {
                let row = &mut zs[(y + p1) * wp..(y + p1 + 1) * wp];
                let s0 = (z * g.h + y) * g.w;
                row[..p2].fill(0.0);
                row[p2..p2 + g.w].copy_from_slice(&src[s0..s0 + g.w]);
                row[p2 + g.w..].fill(0.0);
            }
        }
    });
    let mut pg = g;
    pg.d = dp;
    pg.h = hp;
    pg.w = wp;
    pg.p = [0, 0, 0];
    pg.batch_stride = cs.cin * pplane;
    if slack > 0 {
        out.data_mut()[cs.n * cs.cin * pplane..].fill(0.0);
    }
    (out, pg)
}

/// Copy `x` into the [`PhaseGeom`] layout used by direct convolution, plus `slack` zeros.
fn phase_split(x: &Tensor, cs: &ConvShape, slack: usize) -> (Tensor, PhaseGeom) {
    let g = cs.g;
    let pg = PhaseGeom::new(&g);
    if g.s == [1, 1, 1] {
        return (padded_copy(x, cs, slack).0, pg);
    }
    let total = cs.n * cs.cin * pg.chan;
    let mut out = Tensor::empty([total + slack]);
    out.data_mut()[total..].fill(0.0);
    let op = SyncPtr(out.data_mut().as_mut_ptr());
    let xd = x.data();
    let ip = cs.in_plane();
    parallel_for(cs.n * cs.cin, |t| {
        // SAFETY: each task owns one channel's phase planes.
        let dst = unsafe { std::slice::from_raw_parts_mut(op.get().add(t * pg.chan), pg.chan) };
        split_channel(&xd[t * ip..(t + 1) * ip], dst, &g, &pg);
    });
    (out, pg)
}

/// Write one input channel into its [`PhaseGeom`] layout (`dst.len() == pg.chan`).
fn split_channel(src: &[f32], dst: &mut [f32], g: &ConvGeom, pg: &PhaseGeom) {
    let (s0, s1, s2) = (g.s[0], g.s[1], g.s[2]);
    let mut i = 0;
    for a in 0..s0 {
        for b in 0..s1 {
            for e in 0..s2 {
                for zq in 0..pg.dq {
                    let z = (zq * s0 + a) as isize - g.p[0] as isize;
                    for yq in 0..pg.hq {
                        let y = (yq * s1 + b) as isize - g.p[1] as isize;
                        let row = &mut dst[i..i + pg.wq];
                        i += pg.wq;
                        if z < 0 || z >= g.d as isize || y < 0 || y >= g.h as isize {
                            row.fill(0.0);
                            continue;
                        }
                        let srow = &src[(z as usize * g.h + y as usize) * g.w..][..g.w];
                        if s2 == 1 {
                            let p = g.p[2];
                            row[..p].fill(0.0);
                            row[p..p + g.w].copy_from_slice(srow);
                            row[p + g.w..].fill(0.0);
                            continue;
                        }
                        for (xq, v) in row.iter_mut().enumerate() {
                            let xx = (xq * s2 + e) as isize - g.p[2] as isize;
                            *v = if xx >= 0 && (xx as usize) < g.w { srow[xx as usize] } else { 0.0 };
                        }
                    }
                }
            }
        }
    }
}

/// Whether to run this conv as a direct (packing-free) convolution.
fn use_direct(cs: &ConvShape) -> bool {
    if cs.is_pointwise() {
        return false;
    }
    match std::env::var("VANILLA_CONV_ALGO").as_deref() {
        Ok("direct") => true,
        Ok("im2col") => false,
        // Measured on Zen 2: direct wins for small M (packing dominates im2col there) and loses
        // from M = 128 on, where the packed panel's reuse across row tiles pays for itself.
        // How many wasted lanes direct conv can afford before im2col over the whole batch wins
        // depends on the core: ResNet-20's 8x8 stage (80% useful lanes in flat mode) is faster
        // with im2col on Ivy Bridge AVX (6.3 vs 7.4 ms) but not on Zen 2 AVX2 (1.77 vs 1.59 ms).
        // Strided convs go direct only for short K (e.g. a 7x7 stem on RGB: K = 147); with
        // K = 576 (3x3s2, 64 channels) im2col was ~25% faster.
        _ => {
            let k = cs.cin_g * cs.g.kvol();
            let strided_ok = cs.g.s == [1, 1, 1] || k <= 256;
            cs.cout_g <= 64 && strided_ok && crate::kernels::gemm::direct_conv_efficiency(&cs.g) >= if crate::runtime::simd::isa() == crate::runtime::simd::Isa::Avx2Fma { 0.75 } else { 0.85 }
        }
    }
}

/// Full-featured forward: `act(conv(x, w) + bias + residual)`.
///
/// `packed` may hold pre-packed weights (must correspond to `w`).
pub fn conv_forward_fused(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, residual: Option<&Tensor>, p: &ConvParams, act: Act, packed: Option<&PackedConvWeights>) -> Tensor {
    let cs = ConvShape::new(x.dims(), w.dims(), p);
    let mut y = Tensor::empty(cs.out_dims());
    if let Some(r) = residual {
        assert_eq!(r.dims(), y.dims(), "residual shape mismatch");
    }
    if let Some(b) = bias {
        assert_eq!(b.numel(), cs.cout);
    }
    if cs.is_depthwise() {
        depthwise_forward(x, w, bias, residual, &cs, act, &mut y);
        return y;
    }
    let ip = cs.in_plane();
    let op = cs.out_plane();
    let k = cs.cin_g * cs.g.kvol();
    let yp = y.data_mut().as_mut_ptr();
    if use_direct(&cs) && cs.n >= crate::runtime::parallel::num_threads() && !crate::runtime::parallel::in_worker() {
        // Enough images to go round: each task pads one image into a buffer that stays in
        // cache and convolves it straight away (no padded copy of the batch through memory).
        let pg = PhaseGeom::new(&cs.g);
        let owned: Vec<PackedA>;
        let packs: &[PackedA] = match packed {
            Some(pw) => &pw.packs,
            None => {
                owned = (0..cs.groups).map(|gi| PackedA::pack(cs.cout_g, k, Mat::rowmajor(unsafe { w.as_ptr().add(gi * cs.cout_g * k) }, k))).collect();
                &owned
            }
        };
        let img_len = cs.cin * pg.chan;
        let slack = crate::kernels::gemm::microkernels::MAX_NR;
        let ypp = SyncPtr(yp);
        let xd = x.data();
        let ip = cs.in_plane();
        parallel_for(cs.n, |b| {
            let mut buf = crate::tensor::memory::AlignedBuf::new_uninit(img_len + slack);
            // SAFETY: buf has img_len + slack floats; each task owns image b of the output.
            unsafe {
                let bp = buf.as_mut_ptr();
                std::ptr::write_bytes(bp.add(img_len), 0, slack);
                for c in 0..cs.cin {
                    let dst = std::slice::from_raw_parts_mut(bp.add(c * pg.chan), pg.chan);
                    split_channel(&xd[(b * cs.cin + c) * ip..][..ip], dst, &cs.g, &pg);
                }
                for gi in 0..cs.groups {
                    let o = b * cs.cout * op + gi * cs.cout_g * op;
                    let c = Mat::rowmajor(ypp.get().add(o), op);
                    let bias_slice = bias.map(|bb| &bb.data()[gi * cs.cout_g..(gi + 1) * cs.cout_g]);
                    let res = residual.map(|r| SyncConstPtr(r.as_ptr().add(o)));
                    let epi = Epilogue { bias: bias_slice, bias_per_row: true, residual: res, act };
                    crate::kernels::gemm::conv_direct(cs.cout_g, ASrc::Packed(&packs[gi]), bp.add(gi * cs.cin_g * pg.chan), &cs.g, cs.cin_g, img_len, 1, c, epi);
                }
            }
        });
        return y;
    }
    if use_direct(&cs) {
        let (xp, pg) = phase_split(x, &cs, crate::kernels::gemm::microkernels::MAX_NR);
        for gi in 0..cs.groups {
            let c = Mat::grouped(unsafe { yp.add(gi * cs.cout_g * op) }, op, op, cs.cout * op);
            let bias_slice = bias.map(|b| &b.data()[gi * cs.cout_g..(gi + 1) * cs.cout_g]);
            let res = residual.map(|r| SyncConstPtr(unsafe { r.as_ptr().add(gi * cs.cout_g * op) }));
            let epi = Epilogue { bias: bias_slice, bias_per_row: true, residual: res, act };
            let a = match packed {
                Some(pw) => ASrc::Packed(&pw.packs[gi]),
                None => ASrc::Mat(Mat::rowmajor(unsafe { w.as_ptr().add(gi * cs.cout_g * k) }, k)),
            };
            let xg = unsafe { xp.as_ptr().add(gi * cs.cin_g * pg.chan) };
            crate::kernels::gemm::conv_direct(cs.cout_g, a, xg, &cs.g, cs.cin_g, cs.cin * pg.chan, cs.n, c, epi);
        }
        return y;
    }
    let padded = if cs.is_pointwise() { None } else { padded_input(x, &cs) };
    let (src, sg) = match &padded {
        Some((t, g)) => (t.as_ptr(), *g),
        None => (x.as_ptr(), cs.g),
    };
    let sip = sg.d * sg.h * sg.w;
    for gi in 0..cs.groups {
        let bsrc = if cs.is_pointwise() {
            let xg = unsafe { x.as_ptr().add(gi * cs.cin_g * ip) };
            BSrc::Mat(Mat::grouped(xg, ip, ip, cs.cin * ip))
        } else {
            BSrc::Im2col { ptr: unsafe { src.add(gi * cs.cin_g * sip) }, g: sg }
        };
        let c = Mat::grouped(unsafe { yp.add(gi * cs.cout_g * op) }, op, op, cs.cout * op);
        let bias_slice = bias.map(|b| &b.data()[gi * cs.cout_g..(gi + 1) * cs.cout_g]);
        let res = residual.map(|r| SyncConstPtr(unsafe { r.as_ptr().add(gi * cs.cout_g * op) }));
        let epi = Epilogue { bias: bias_slice, bias_per_row: true, residual: res, act };
        let a = match packed {
            Some(pw) => ASrc::Packed(&pw.packs[gi]),
            None => ASrc::Mat(Mat::rowmajor(unsafe { w.as_ptr().add(gi * cs.cout_g * k) }, k)),
        };
        gemm(cs.cout_g, cs.n * op, k, a, bsrc, c, false, epi);
    }
    y
}

/// Plain convolution forward with optional bias.
pub fn conv_forward(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, p: &ConvParams) -> Tensor {
    if let Some(y) = crate::kernels::cuda_train::conv_forward(x, w, bias, p) {
        return y;
    }
    conv_forward_fused(x, w, bias, None, p, Act::None, None)
}

// ---------------------------------------------------------------------------
// Depthwise (direct)
// ---------------------------------------------------------------------------

crate::multiversion! {
    /// One output plane of a depthwise conv (2-d form; 1-d convs have h = kh = 1).
    #[allow(clippy::too_many_arguments)]
    fn dw_plane(inp: &[f32], wk: &[f32], out: &mut [f32], g: &ConvGeom, bias: f32) {
        let (h, w, kh, kw) = (g.h, g.w, g.k[1], g.k[2]);
        let (sh, sw, ph, pw, dh, dw) = (g.s[1], g.s[2], g.p[1], g.p[2], g.dl[1], g.dl[2]);
        let (oh, ow) = (g.oh, g.ow);
        for oy in 0..oh {
            let orow = &mut out[oy * ow..(oy + 1) * ow];
            for v in orow.iter_mut() {
                *v = bias;
            }
            for ky in 0..kh {
                let iy = (oy * sh + ky * dh) as isize - ph as isize;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                let irow = &inp[iy as usize * w..(iy as usize + 1) * w];
                for kx in 0..kw {
                    let wv = wk[ky * kw + kx];
                    let ix0 = (kx * dw) as isize - pw as isize;
                    // ox valid when 0 <= ox*sw + ix0 < w
                    let lo = if ix0 >= 0 { 0 } else { ((-ix0) as usize).div_ceil(sw) };
                    let lim = w as isize - ix0; // ox*sw < lim
                    if lim <= 0 {
                        continue;
                    }
                    let hi = ((lim as usize - 1) / sw + 1).min(ow);
                    if lo >= hi {
                        continue;
                    }
                    if sw == 1 {
                        let src = &irow[(lo as isize + ix0) as usize..(hi as isize + ix0) as usize];
                        for (o, s) in orow[lo..hi].iter_mut().zip(src) {
                            *o += wv * *s;
                        }
                    } else {
                        for ox in lo..hi {
                            orow[ox] += wv * irow[(ox as isize * sw as isize + ix0) as usize];
                        }
                    }
                }
            }
        }
    }
}

fn depthwise_forward(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, residual: Option<&Tensor>, cs: &ConvShape, act: Act, y: &mut Tensor) {
    let ip = cs.in_plane();
    let op = cs.out_plane();
    let kv = cs.g.kvol();
    let mult = cs.cout_g; // channel multiplier
    let (xd, wd) = (x.data(), w.data());
    let bd = bias.map(|b| b.data());
    let rd = residual.map(|r| r.data());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let g = cs.g;
    parallel_for(cs.n * cs.cout, |t| {
        let (b, co) = (t / cs.cout, t % cs.cout);
        let ci = co / mult;
        let inp = &xd[(b * cs.cin + ci) * ip..][..ip];
        // SAFETY: each task owns one output plane.
        let out = unsafe { std::slice::from_raw_parts_mut(yp.get().add(t * op), op) };
        dw_plane(inp, &wd[co * kv..(co + 1) * kv], out, &g, bd.map(|b| b[co]).unwrap_or(0.0));
        if let Some(r) = rd {
            for (o, v) in out.iter_mut().zip(&r[t * op..(t + 1) * op]) {
                *o += *v;
            }
        }
        if act != Act::None {
            for o in out.iter_mut() {
                *o = act.apply(*o);
            }
        }
    });
}

fn depthwise_backward(x: &Tensor, w: &Tensor, dy: &Tensor, cs: &ConvShape, need_dx: bool, need_dw: bool) -> (Option<Tensor>, Option<Tensor>) {
    let ip = cs.in_plane();
    let op = cs.out_plane();
    let kv = cs.g.kvol();
    let mult = cs.cout_g;
    let g = cs.g;
    let (h, wd_, kh, kw) = (g.h, g.w, g.k[1], g.k[2]);
    let (sh, sw, ph, pw, dh, dwl) = (g.s[1], g.s[2], g.p[1], g.p[2], g.dl[1], g.dl[2]);
    let (oh, ow) = (g.oh, g.ow);
    let (xd, wdat, dyd) = (x.data(), w.data(), dy.data());
    // valid ox range for tap column kx
    let range = move |kx: usize| -> (usize, usize, isize) {
        let ix0 = (kx * dwl) as isize - pw as isize;
        let lo = if ix0 >= 0 { 0 } else { ((-ix0) as usize).div_ceil(sw) };
        let lim = wd_ as isize - ix0;
        let hi = if lim <= 0 { 0 } else { ((lim as usize - 1) / sw + 1).min(ow) };
        (lo, hi.max(lo), ix0)
    };
    let dx = need_dx.then(|| {
        let mut dx = Tensor::zeros(cs.in_dims());
        let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
        parallel_for(cs.n * cs.cin, |t| {
            let (b, ci) = (t / cs.cin, t % cs.cin);
            let dxs = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(t * ip), ip) };
            for m in 0..mult {
                let co = ci * mult + m;
                let dyp = &dyd[(b * cs.cout + co) * op..][..op];
                let wk = &wdat[co * kv..(co + 1) * kv];
                for oy in 0..oh {
                    let dyrow = &dyp[oy * ow..(oy + 1) * ow];
                    for ky in 0..kh {
                        let iy = (oy * sh + ky * dh) as isize - ph as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        let drow = &mut dxs[iy as usize * wd_..(iy as usize + 1) * wd_];
                        for kx in 0..kw {
                            let wv = wk[ky * kw + kx];
                            let (lo, hi, ix0) = range(kx);
                            if sw == 1 {
                                let dst = &mut drow[(lo as isize + ix0) as usize..(hi as isize + ix0) as usize];
                                for (d, s) in dst.iter_mut().zip(&dyrow[lo..hi]) {
                                    *d += wv * *s;
                                }
                            } else {
                                for ox in lo..hi {
                                    drow[(ox as isize * sw as isize + ix0) as usize] += wv * dyrow[ox];
                                }
                            }
                        }
                    }
                }
            }
        });
        dx
    });
    let dw = need_dw.then(|| {
        let mut dw = Tensor::zeros(w.dims());
        let dwp = SyncPtr(dw.data_mut().as_mut_ptr());
        parallel_for(cs.cout, |co| {
            let ci = co / mult;
            let mut acc = vec![0.0f64; kv];
            for b in 0..cs.n {
                let inp = &xd[(b * cs.cin + ci) * ip..][..ip];
                let dyp = &dyd[(b * cs.cout + co) * op..][..op];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let (lo, hi, ix0) = range(kx);
                        let mut s = 0.0f32;
                        for oy in 0..oh {
                            let iy = (oy * sh + ky * dh) as isize - ph as isize;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let irow = &inp[iy as usize * wd_..];
                            let dyrow = &dyp[oy * ow..(oy + 1) * ow];
                            if sw == 1 {
                                let src = &irow[(lo as isize + ix0) as usize..(hi as isize + ix0) as usize];
                                s += dot(&dyrow[lo..hi], src);
                            } else {
                                for ox in lo..hi {
                                    s += dyrow[ox] * irow[(ox as isize * sw as isize + ix0) as usize];
                                }
                            }
                        }
                        acc[ky * kw + kx] += s as f64;
                    }
                }
            }
            let out = unsafe { std::slice::from_raw_parts_mut(dwp.get().add(co * kv), kv) };
            for (o, a) in out.iter_mut().zip(&acc) {
                *o = *a as f32;
            }
        });
        dw
    });
    (dx, dw)
}

crate::multiversion! {
    /// Dot product with 8 independent accumulators (vectorises; more accurate than a single chain).
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut acc = [0.0f32; 16];
        let chunks = n / 16;
        for c in 0..chunks {
            let (x, y) = (&a[c * 16..c * 16 + 16], &b[c * 16..c * 16 + 16]);
            for i in 0..16 {
                acc[i] += x[i] * y[i];
            }
        }
        let mut s = 0.0f32;
        for i in chunks * 16..n {
            s += a[i] * b[i];
        }
        let mut t = 0.0f32;
        for v in acc {
            t += v;
        }
        t + s
    }
}

// ---------------------------------------------------------------------------
// Backward
// ---------------------------------------------------------------------------

/// Gradients of a convolution. Each output is only computed when requested.
pub struct ConvGrads {
    pub dx: Option<Tensor>,
    pub dw: Option<Tensor>,
    pub db: Option<Tensor>,
}

pub fn conv_backward(x: &Tensor, w: &Tensor, dy: &Tensor, p: &ConvParams, need_dx: bool, need_dw: bool, need_db: bool) -> ConvGrads {
    if let Some(g) = crate::kernels::cuda_train::conv_backward(x, w, dy, p, need_dx, need_dw, need_db) {
        return g;
    }
    let cs = ConvShape::new(x.dims(), w.dims(), p);
    assert_eq!(dy.dims(), &cs.out_dims()[..], "dy shape mismatch");
    let db = need_db.then(|| crate::kernels::reduce::channel_sum(dy));
    if cs.is_depthwise() {
        let (dx, dw) = depthwise_backward(x, w, dy, &cs, need_dx, need_dw);
        return ConvGrads { dx, dw, db };
    }
    let op = cs.out_plane();
    let k = cs.cin_g * cs.g.kvol();

    // ---- dW = dY * im2col(X)^T ----
    let dw = need_dw.then(|| {
        let mut dw = Tensor::empty(w.dims());
        let dwp = dw.data_mut().as_mut_ptr();
        let padded = padded_input(x, &cs);
        let (src, sg) = match &padded {
            Some((t, g)) => (t.as_ptr(), *g),
            None => (x.as_ptr(), cs.g),
        };
        let sip = sg.d * sg.h * sg.w;
        let direct = match std::env::var("VANILLA_DW_ALGO").as_deref() {
            Ok("direct") => true,
            Ok("gemm") => false,
            // Small outputs: per-thread partials are cheap and im2col packing would dominate.
            // Not on AMX: its A operand must be a contiguous column, so the direct kernel has
            // to gather it, which measured ~2x slower than packing (M2).
            _ => k * cs.cout_g <= 128 * 1024 && crate::runtime::simd::isa() != crate::runtime::simd::Isa::Amx,
        };
        for gi in 0..cs.groups {
            let a = Mat::grouped(unsafe { dy.as_ptr().add(gi * cs.cout_g * op) }, op, op, cs.cout * op);
            if direct {
                let xg = unsafe { src.add(gi * cs.cin_g * sip) };
                crate::kernels::gemm::conv_weight_grad_direct(cs.cout_g, a, xg, &sg, cs.cin_g, cs.n, unsafe { dwp.add(gi * cs.cout_g * k) });
                continue;
            }
            let b = BSrc::Im2colT { ptr: unsafe { src.add(gi * cs.cin_g * sip) }, g: sg };
            let c = Mat::rowmajor(unsafe { dwp.add(gi * cs.cout_g * k) }, k);
            gemm(cs.cout_g, k, cs.n * op, ASrc::Mat(a), b, c, false, Epilogue::none());
        }
        dw
    });

    // ---- dX ----
    let dx = need_dx.then(|| {
        let stride1 = cs.g.s == [1, 1, 1];
        let pad_ok = (0..3).all(|i| cs.g.dl[i] * (cs.g.k[i] - 1) >= cs.g.p[i]);
        if stride1 && pad_ok {
            // Transposed conv == conv with flipped, transposed weights.
            let wt = flip_transpose_weights(w, cs.groups);
            let mut tp = ConvParams { stride: [1; 3], padding: [0; 3], dilation: cs.g.dl, groups: cs.groups };
            for i in 0..3 {
                tp.padding[i] = cs.g.dl[i] * (cs.g.k[i] - 1) - cs.g.p[i];
            }
            let dx = conv_forward(dy, &wt, None, &tp);
            debug_assert_eq!(dx.dims(), &cs.in_dims()[..]);
            dx
        } else {
            col2im_backward(w, dy, &cs, k)
        }
    });
    ConvGrads { dx, dw, db }
}

/// A 2-d transposed convolution, uncropped: `x: [n, c, h, w]`, `w: [c, cout, kh, kw]` (as a conv weight, `c`
/// outputs and `cout` inputs), out `[n, cout, (h - 1) * s + d * (kh - 1) + 1, ...]`: the input gradient of the conv
/// with weight `w` at `dy = x` (padding 0, groups 1). `wflip` is `flip_transpose_weights(w, 1)`, used at stride 1
/// (a plain conv then); other strides run `W^T * x` and col2im.
/// `epi`: bias and activation applied on the way out, only by the kernel == stride path (where every output is one
/// GEMM result); returns whether it was applied.
pub fn conv_transpose_full(x: &Tensor, w: &Tensor, stride: [usize; 2], dilation: [usize; 2], wflip: Option<&Tensor>, epi: Option<(&[f32], crate::kernels::gemm::Act)>) -> (Tensor, bool) {
    assert!(x.ndim() == 4 && w.ndim() == 4 && x.dim(1) == w.dim(0), "conv_transpose: x {:?}, w {:?}", x.dims(), w.dims());
    let (n, h, wd) = (x.dim(0), x.dim(2), x.dim(3));
    let (cout, kh, kw) = (w.dim(1), w.dim(2), w.dim(3));
    let full = [n, cout, (h - 1) * stride[0] + dilation[0] * (kh - 1) + 1, (wd - 1) * stride[1] + dilation[1] * (kw - 1) + 1];
    let p = ConvParams { stride: [1, stride[0], stride[1]], padding: [0; 3], dilation: [1, dilation[0], dilation[1]], groups: 1 };
    if stride == [1, 1] {
        let own;
        let wt = match wflip {
            Some(t) => t,
            None => {
                own = flip_transpose_weights(w, 1);
                &own
            }
        };
        let tp = ConvParams { stride: [1; 3], padding: [0, dilation[0] * (kh - 1), dilation[1] * (kw - 1)], dilation: p.dilation, groups: 1 };
        let y = conv_forward(x, wt, None, &tp);
        debug_assert_eq!(y.dims(), &full[..]);
        return (y, false);
    }
    let cs = ConvShape::new(&full, w.dims(), &p);
    let k = cs.cin_g * cs.g.kvol();
    if [kh, kw] == stride && dilation == [1, 1] {
        return (transpose_tiles(w, x, &cs, k, epi), epi.is_some());
    }
    (col2im_backward(w, x, &cs, k), false)
}

/// Transposed conv with kernel == stride (no overlap): `col = W^T * x`, then each output pixel is one column entry,
/// scattered (no zeroing, no adds) with `act(v + bias)` when `epi` is given. The same values as col2im's `0 + v`.
fn transpose_tiles(w: &Tensor, x: &Tensor, cs: &ConvShape, k: usize, epi: Option<(&[f32], crate::kernels::gemm::Act)>) -> Tensor {
    let (ip, op, g) = (cs.in_plane(), cs.out_plane(), cs.g);
    let (kh, kw, s) = (g.k[1], g.k[2], [g.s[1], g.s[2]]);
    let mut out = Tensor::empty(cs.in_dims());
    let per_img = k * op;
    let chunk = ((4 << 20) / per_img.max(1)).clamp(1, cs.n);
    let mut ws = Workspace::new(per_img * chunk);
    let colp = SyncPtr(ws.ptr());
    let outp = SyncPtr(out.data_mut().as_mut_ptr());
    for b0 in (0..cs.n).step_by(chunk) {
        let nb = chunk.min(cs.n - b0);
        let a = Mat::new(w.as_ptr(), 1, k);
        let bsrc = Mat::grouped(unsafe { x.as_ptr().add(b0 * cs.cout * op) }, op, op, cs.cout * op);
        gemm(k, nb * op, cs.cout_g, ASrc::Mat(a), BSrc::Mat(bsrc), Mat::rowmajor(colp.get(), nb * op), false, Epilogue::none());
        parallel_for(nb * cs.cin, |t| {
            let (bi, ci) = (t / cs.cin, t % cs.cin);
            let (bias, act) = epi.map_or((0.0, crate::kernels::gemm::Act::None), |(b, a)| (b[ci], a));
            // SAFETY: plane (image, channel) of `out`, written by this task only; every pixel once
            let plane = unsafe { std::slice::from_raw_parts_mut(outp.get().add(((b0 + bi) * cs.cin + ci) * ip), ip) };
            for ky in 0..kh {
                for kx in 0..kw {
                    let row = unsafe { std::slice::from_raw_parts(colp.get().add((ci * kh * kw + ky * kw + kx) * nb * op + bi * op), op) };
                    for oy in 0..g.oh {
                        let dst = (oy * s[0] + ky) * g.w + kx;
                        for (ox, &v) in row[oy * g.ow..(oy + 1) * g.ow].iter().enumerate() {
                            plane[dst + ox * s[1]] = if epi.is_some() { act.apply(v + bias) } else { v };
                        }
                    }
                }
            }
        });
    }
    out
}

/// `W[Cout, Cin_g, k...] -> W'[Cin, Cout_g, k...]` with every kernel spatially flipped.
pub fn flip_transpose_weights(w: &Tensor, groups: usize) -> Tensor {
    let cout = w.dim(0);
    let cin_g = w.dim(1);
    let kv: usize = w.dims()[2..].iter().product();
    let cout_g = cout / groups;
    let mut dims = w.dims().to_vec();
    dims[0] = cin_g * groups;
    dims[1] = cout_g;
    let mut out = Tensor::empty(dims);
    let src = w.data();
    let dst = out.data_mut();
    for g in 0..groups {
        for col in 0..cout_g {
            for ci in 0..cin_g {
                let s = &src[((g * cout_g + col) * cin_g + ci) * kv..][..kv];
                let d = &mut dst[((g * cin_g + ci) * cout_g + col) * kv..][..kv];
                for t in 0..kv {
                    d[t] = s[kv - 1 - t];
                }
            }
        }
    }
    out
}

fn col2im_backward(w: &Tensor, dy: &Tensor, cs: &ConvShape, k: usize) -> Tensor {
    let ip = cs.in_plane();
    let op = cs.out_plane();
    let g = cs.g;
    let mut dx = Tensor::zeros(cs.in_dims());
    // Bound the column buffer to ~16 MB.
    let per_img = k * op;
    let chunk = ((4 << 20) / per_img.max(1)).clamp(1, cs.n);
    let mut ws = Workspace::new(per_img * chunk);
    let colp = SyncPtr(ws.ptr());
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    let kv = g.kvol();
    let (kd, kh, kw) = (g.k[0], g.k[1], g.k[2]);
    for gi in 0..cs.groups {
        for b0 in (0..cs.n).step_by(chunk) {
            let nb = chunk.min(cs.n - b0);
            // col[K, nb*op] = W_g^T * dY_g
            let a = Mat::new(unsafe { w.as_ptr().add(gi * cs.cout_g * k) }, 1, k);
            let bsrc = Mat::grouped(unsafe { dy.as_ptr().add((b0 * cs.cout + gi * cs.cout_g) * op) }, op, op, cs.cout * op);
            gemm(k, nb * op, cs.cout_g, ASrc::Mat(a), BSrc::Mat(bsrc), Mat::rowmajor(colp.get(), nb * op), false, Epilogue::none());
            // col2im: each task owns one (image, channel) plane of dx.
            parallel_for(nb * cs.cin_g, |t| {
                let (bi, cl) = (t / cs.cin_g, t % cs.cin_g);
                let ci = gi * cs.cin_g + cl;
                let plane = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(((b0 + bi) * cs.cin + ci) * ip), ip) };
                for tap in 0..kv {
                    let x = tap % kw;
                    let y = (tap / kw) % kh;
                    let z = tap / (kw * kh);
                    let _ = kd;
                    let row = unsafe { std::slice::from_raw_parts(colp.get().add((cl * kv + tap) * nb * op + bi * op), op) };
                    for oz in 0..g.od {
                        let iz = (oz * g.s[0] + z * g.dl[0]) as isize - g.p[0] as isize;
                        if iz < 0 || iz >= g.d as isize {
                            continue;
                        }
                        for oy in 0..g.oh {
                            let iy = (oy * g.s[1] + y * g.dl[1]) as isize - g.p[1] as isize;
                            if iy < 0 || iy >= g.h as isize {
                                continue;
                            }
                            let ix0 = (x * g.dl[2]) as isize - g.p[2] as isize;
                            let base = (iz as usize * g.h + iy as usize) * g.w;
                            let src = &row[(oz * g.oh + oy) * g.ow..][..g.ow];
                            let sw = g.s[2] as isize;
                            for (ox, v) in src.iter().enumerate() {
                                let ix = ox as isize * sw + ix0;
                                if ix >= 0 && ix < g.w as isize {
                                    plane[base + ix as usize] += *v;
                                }
                            }
                        }
                    }
                }
            });
        }
    }
    dx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    /// Direct f64 reference convolution (generic 3-d form).
    fn naive(x: &Tensor, w: &Tensor, b: Option<&Tensor>, p: &ConvParams) -> Tensor {
        let cs = ConvShape::new(x.dims(), w.dims(), p);
        let g = cs.g;
        let mut y = Tensor::zeros(cs.out_dims());
        let (xd, wd) = (x.data(), w.data());
        let ip = cs.in_plane();
        let op = cs.out_plane();
        let yd = y.data_mut();
        for n in 0..cs.n {
            for co in 0..cs.cout {
                let gi = co / cs.cout_g;
                for oz in 0..g.od {
                    for oy in 0..g.oh {
                        for ox in 0..g.ow {
                            let mut s = b.map(|b| b.data()[co] as f64).unwrap_or(0.0);
                            for cl in 0..cs.cin_g {
                                let ci = gi * cs.cin_g + cl;
                                for kz in 0..g.k[0] {
                                    for ky in 0..g.k[1] {
                                        for kx in 0..g.k[2] {
                                            let iz = (oz * g.s[0] + kz * g.dl[0]) as isize - g.p[0] as isize;
                                            let iy = (oy * g.s[1] + ky * g.dl[1]) as isize - g.p[1] as isize;
                                            let ix = (ox * g.s[2] + kx * g.dl[2]) as isize - g.p[2] as isize;
                                            if iz < 0 || iy < 0 || ix < 0 || iz >= g.d as isize || iy >= g.h as isize || ix >= g.w as isize {
                                                continue;
                                            }
                                            let xv = xd[(n * cs.cin + ci) * ip + (iz as usize * g.h + iy as usize) * g.w + ix as usize];
                                            let wv = wd[((co * cs.cin_g + cl) * g.k[0] + kz) * g.k[1] * g.k[2] + ky * g.k[2] + kx];
                                            s += xv as f64 * wv as f64;
                                        }
                                    }
                                }
                            }
                            yd[(n * cs.cout + co) * op + (oz * g.oh + oy) * g.ow + ox] = s as f32;
                        }
                    }
                }
            }
        }
        y
    }

    /// Gradients by the adjoint identity: <dy, conv(x,w)> is bilinear, so
    /// dx = d/dx <dy, conv(x,w)> computed with the naive conv and unit vectors is slow;
    /// instead check <dx, v> == <dy, conv(v, w)> and <dw, u> == <dy, conv(x, u)> for random v, u.
    fn inner(a: &Tensor, b: &Tensor) -> f64 {
        a.data().iter().zip(b.data()).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    fn check(xd: &[usize], wd: &[usize], p: ConvParams, seed: u64) {
        let mut rng = Rng::new(seed);
        let x = Tensor::randn(xd, &mut rng);
        let w = Tensor::randn(wd, &mut rng);
        let b = Tensor::randn([wd[0]], &mut rng);
        let y = conv_forward(&x, &w, Some(&b), &p);
        let r = naive(&x, &w, Some(&b), &p);
        let scale = (wd[1..].iter().product::<usize>() as f32).sqrt();
        assert!(y.allclose(&r, 1e-4, 1e-4 * scale), "forward mismatch x={xd:?} w={wd:?} p={p:?} diff={}", y.max_abs_diff(&r));

        let dy = Tensor::randn(y.dims(), &mut rng);
        let gr = conv_backward(&x, &w, &dy, &p, true, true, true);
        let v = Tensor::randn(xd, &mut rng);
        let u = Tensor::randn(wd, &mut rng);
        let lhs = inner(gr.dx.as_ref().unwrap(), &v);
        let rhs = inner(&dy, &naive(&v, &w, None, &p));
        assert!((lhs - rhs).abs() <= 1e-3 * (1.0 + rhs.abs()), "dx mismatch {lhs} vs {rhs} x={xd:?} w={wd:?} p={p:?}");
        let lhs = inner(gr.dw.as_ref().unwrap(), &u);
        let rhs = inner(&dy, &naive(&x, &u, None, &p));
        assert!((lhs - rhs).abs() <= 1e-3 * (1.0 + rhs.abs()), "dw mismatch {lhs} vs {rhs} x={xd:?} w={wd:?} p={p:?}");
        let db = gr.db.unwrap();
        for co in 0..wd[0] {
            let mut s = 0.0f64;
            let plane = dy.numel() / (xd[0] * wd[0]);
            for n in 0..xd[0] {
                for i in 0..plane {
                    s += dy.data()[(n * wd[0] + co) * plane + i] as f64;
                }
            }
            assert!((db.data()[co] as f64 - s).abs() < 1e-3);
        }
    }

    #[test]
    fn conv2d_variants() {
        check(&[2, 3, 9, 10], &[4, 3, 3, 3], ConvParams::conv2d(1, 1), 1);
        check(&[2, 3, 9, 10], &[5, 3, 3, 3], ConvParams::conv2d(2, 1), 2);
        check(&[1, 8, 7, 7], &[16, 8, 1, 1], ConvParams::conv2d(1, 0), 3);
        check(&[3, 8, 7, 7], &[6, 8, 1, 1], ConvParams::conv2d(2, 0), 4);
        check(&[1, 3, 23, 19], &[8, 3, 7, 7], ConvParams::conv2d(2, 3), 5);
        check(&[2, 4, 11, 11], &[6, 2, 3, 3], ConvParams::uniform(2, 1, 1, 1, 2), 6); // grouped
        check(&[2, 6, 12, 12], &[6, 1, 3, 3], ConvParams::uniform(2, 1, 1, 1, 6), 7); // depthwise
        check(&[2, 6, 12, 12], &[12, 1, 3, 3], ConvParams::uniform(2, 2, 1, 1, 6), 8); // depthwise x2, s2
        check(&[1, 4, 13, 13], &[4, 4, 3, 3], ConvParams::uniform(2, 1, 2, 2, 1), 9); // dilated
        check(&[1, 4, 5, 5], &[4, 4, 3, 3], ConvParams::conv2d(1, 0), 10); // valid
        check(&[1, 2, 6, 6], &[3, 2, 2, 2], ConvParams::conv2d(2, 0), 11);
        check(&[2, 16, 5, 6], &[32, 16, 3, 3], ConvParams::conv2d(1, 1), 12);
        check(&[1, 3, 17, 16], &[5, 3, 4, 4], ConvParams::conv2d(3, 2), 13); // stride 3, even kernel
    }

    #[test]
    fn conv1d_and_3d() {
        check(&[2, 3, 50], &[4, 3, 5], ConvParams::uniform(1, 1, 2, 1, 1), 21);
        check(&[2, 3, 50], &[4, 3, 3], ConvParams::uniform(1, 2, 1, 1, 1), 22);
        check(&[2, 4, 30], &[4, 1, 3], ConvParams::uniform(1, 1, 1, 1, 4), 23);
        check(&[1, 2, 6, 7, 8], &[3, 2, 3, 3, 3], ConvParams::uniform(3, 1, 1, 1, 1), 24);
        check(&[2, 2, 7, 7, 7], &[4, 2, 3, 3, 3], ConvParams::uniform(3, 2, 1, 1, 1), 25);
    }

    #[test]
    fn fused_epilogue() {
        let mut rng = Rng::new(9);
        let x = Tensor::randn([2, 5, 8, 8], &mut rng);
        let w = Tensor::randn([7, 5, 3, 3], &mut rng);
        let b = Tensor::randn([7], &mut rng);
        let p = ConvParams::conv2d(1, 1);
        let base = naive(&x, &w, Some(&b), &p);
        let res = Tensor::randn(base.dims(), &mut rng);
        let pw = PackedConvWeights::new(&w, 1);
        let y = conv_forward_fused(&x, &w, Some(&b), Some(&res), &p, Act::Relu, Some(&pw));
        let want: Vec<f32> = base.data().iter().zip(res.data()).map(|(a, r)| (a + r).max(0.0)).collect();
        assert!(y.allclose(&Tensor::from_vec(want, base.dims()), 1e-4, 1e-3));
    }
}

#[cfg(test)]
mod shape_regressions {
    use super::*;
    use crate::tensor::rng::Rng;

    fn dw_naive(x: &Tensor, dy: &Tensor, wd: &[usize], p: &ConvParams) -> Vec<f64> {
        let cs = ConvShape::new(x.dims(), wd, p);
        let g = cs.g;
        let mut out = vec![0.0f64; wd.iter().product()];
        let (xd, gd) = (x.data(), dy.data());
        for n in 0..cs.n {
            for co in 0..cs.cout {
                for ci in 0..cs.cin_g {
                    for ky in 0..g.k[1] {
                        for kx in 0..g.k[2] {
                            let mut s = 0.0f64;
                            for oy in 0..g.oh {
                                for ox in 0..g.ow {
                                    let iy = (oy * g.s[1] + ky) as isize - g.p[1] as isize;
                                    let ix = (ox * g.s[2] + kx) as isize - g.p[2] as isize;
                                    if iy < 0 || ix < 0 || iy >= g.h as isize || ix >= g.w as isize {
                                        continue;
                                    }
                                    s += gd[((n * cs.cout + co) * g.oh + oy) * g.ow + ox] as f64 * xd[((n * cs.cin + ci) * g.h + iy as usize) * g.w + ix as usize] as f64;
                                }
                            }
                            out[((co * cs.cin_g + ci) * g.k[1] + ky) * g.k[2] + kx] += s;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn dw_resnet20_layer3_shape() {
        let mut rng = Rng::new(77);
        for &(n, c, hw) in &[(8usize, 64usize, 8usize), (16, 64, 8), (8, 32, 16), (8, 16, 32)] {
            let x = Tensor::randn([n, c, hw, hw], &mut rng);
            let w = Tensor::randn([c, c, 3, 3], &mut rng);
            let p = ConvParams::conv2d(1, 1);
            let dy = Tensor::randn([n, c, hw, hw], &mut rng);
            let gr = conv_backward(&x, &w, &dy, &p, false, true, false);
            let r = dw_naive(&x, &dy, w.dims(), &p);
            let scale = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let err = gr.dw.unwrap().data().iter().zip(&r).fold(0.0f64, |m, (a, b)| m.max((*a as f64 - b).abs())) / scale;
            assert!(err < 1e-5, "n={n} c={c} hw={hw}: rel err {err:.2e}");
        }
    }
}
