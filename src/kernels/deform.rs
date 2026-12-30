//! Deformable convolution (v1 and v2, as torchvision's `deform_conv2d` and ONNX's `DeformConv`): every kernel tap
//! of every output pixel samples the input bilinearly at its grid position plus a learned offset, optionally scaled
//! by a learned mask, and the samples are multiplied with the weights.
//!
//! `x: [n, c, h, w]`, `w: [cout, c / groups, kh, kw]`, `offset: [n, 2 * og * kh * kw, oh, ow]` holding (dy, dx) per
//! offset group and tap, `mask: [n, og * kh * kw, oh, ow]`. Channel `ch` uses offset group `ch / (c / og)`. Samples
//! outside the map read zero (each of the four neighbours separately, as torchvision).
//!
//! Memory: the sampled columns are built for a chunk of output pixels at a time (at most [`CHUNK_FLOATS`] floats),
//! multiplied, and reused for the next chunk; backward recomputes them instead of keeping them. Peak extra memory is
//! one chunk, not the `kh * kw` copies of the input an expanded map would hold.

use crate::kernels::gemm::sgemm;
use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::tensor::Tensor;

/// Columns per chunk are chosen so a chunk's sampled columns stay under this many floats (16 MB).
pub const CHUNK_FLOATS: usize = 4 << 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformParams {
    pub stride: [usize; 2],
    pub pad: [usize; 2],
    pub dilation: [usize; 2],
    pub groups: usize,
    pub offset_groups: usize,
}

impl Default for DeformParams {
    fn default() -> Self {
        DeformParams { stride: [1, 1], pad: [0, 0], dilation: [1, 1], groups: 1, offset_groups: 1 }
    }
}

/// Shapes of one deformable conv, checked.
#[derive(Clone, Copy, Debug)]
struct Geo {
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    cout: usize,
    kh: usize,
    kw: usize,
    oh: usize,
    ow: usize,
    p: DeformParams,
}

impl Geo {
    fn new(x: &Tensor, w: &Tensor, offset: &Tensor, mask: Option<&Tensor>, p: &DeformParams) -> Result<Geo, String> {
        if x.ndim() != 4 || w.ndim() != 4 || offset.ndim() != 4 {
            return Err(format!("deformable conv needs 4-d x, w, offset: {:?} {:?} {:?}", x.dims(), w.dims(), offset.dims()));
        }
        let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let (cout, cg, kh, kw) = (w.dim(0), w.dim(1), w.dim(2), w.dim(3));
        let (g, og) = (p.groups, p.offset_groups);
        if g == 0 || og == 0 || c % g != 0 || cout % g != 0 || c % og != 0 || cg * g != c {
            return Err(format!("deformable conv: {c} channels, weight {:?}, groups {g}, offset groups {og}", w.dims()));
        }
        if p.stride.contains(&0) || p.dilation.contains(&0) {
            return Err("deformable conv: zero stride or dilation".into());
        }
        let span = |i: usize, pd: usize, d: usize, k: usize| (i + 2 * pd).checked_sub(d * (k - 1) + 1).map(|v| v + 1);
        let (oh, ow) = match (span(h, p.pad[0], p.dilation[0], kh), span(wd, p.pad[1], p.dilation[1], kw)) {
            (Some(a), Some(b)) => ((a - 1) / p.stride[0] + 1, (b - 1) / p.stride[1] + 1),
            _ => return Err(format!("deformable conv: kernel {kh}x{kw} larger than the padded {h}x{wd} input")),
        };
        if offset.dims() != [n, 2 * og * kh * kw, oh, ow] {
            return Err(format!("deformable conv: offset {:?}, expected {:?}", offset.dims(), [n, 2 * og * kh * kw, oh, ow]));
        }
        if let Some(m) = mask {
            if m.dims() != [n, og * kh * kw, oh, ow] {
                return Err(format!("deformable conv: mask {:?}, expected {:?}", m.dims(), [n, og * kh * kw, oh, ow]));
            }
        }
        Ok(Geo { n, c, h, w: wd, cout, kh, kw, oh, ow, p: *p })
    }

    fn nk(&self) -> usize {
        self.kh * self.kw
    }
    fn ohw(&self) -> usize {
        self.oh * self.ow
    }
    /// output pixels per chunk
    fn chunk(&self) -> usize {
        // at least 16 pixels a chunk, at most the whole output (which may be smaller than 16)
        (CHUNK_FLOATS / (self.c * self.nk()).max(1)).max(16).min(self.ohw().max(1))
    }
}

/// One tap's bilinear sample: four neighbour indices (`usize::MAX`: outside) with their weights, and the weights'
/// derivatives along y and x; `m` the mask value (1 without a mask).
#[derive(Clone, Copy)]
struct Tap {
    idx: [usize; 4],
    wt: [f32; 4],
    dy: [f32; 4],
    dx: [f32; 4],
    m: f32,
}

/// The sample at grid position (`by`, `bx`) (integers) plus offset (`oy`, `ox`). The fraction is taken from the
/// offset alone (`o - floor(o)` is exact), not from the rounded sum: on a 130-pixel map `base + o` in float32 loses up
/// to 8e-6 of a pixel, which was 16x the error of the GEMM after it (vs float64).
#[inline(always)]
fn tap(by: i64, bx: i64, oy: f32, ox: f32, h: usize, w: usize, m: f32) -> Tap {
    let (fly, flx) = (oy.floor(), ox.floor());
    let (fy, fx) = (oy - fly, ox - flx);
    let (y0, x0) = (by + fly as i64, bx + flx as i64);
    let at = |yy: i64, xx: i64| if yy >= 0 && xx >= 0 && (yy as usize) < h && (xx as usize) < w { yy as usize * w + xx as usize } else { usize::MAX };
    // samples outside (-1, h) x (-1, w) are zero with zero gradient, as torchvision
    let (y, x) = (by as f64 + oy as f64, bx as f64 + ox as f64);
    let inside = y > -1.0 && x > -1.0 && y < h as f64 && x < w as f64;
    let idx = if inside { [at(y0, x0), at(y0, x0 + 1), at(y0 + 1, x0), at(y0 + 1, x0 + 1)] } else { [usize::MAX; 4] };
    Tap {
        idx,
        wt: [(1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx],
        dy: [-(1.0 - fx), -fx, 1.0 - fx, fx],
        dx: [-(1.0 - fy), 1.0 - fy, -fy, fy],
        m,
    }
}

impl Tap {
    #[inline(always)]
    fn sample(&self, plane: &[f32]) -> f32 {
        let mut s = 0.0;
        for q in 0..4 {
            if self.idx[q] != usize::MAX {
                s += self.wt[q] * plane[self.idx[q]];
            }
        }
        s
    }
}

/// The taps of image `i`, output pixels `p0 .. p0 + pn`: `[og][nk][pn]`.
fn taps(g: &Geo, off: &[f32], mask: Option<&[f32]>, i: usize, p0: usize, pn: usize) -> Vec<Tap> {
    let (nk, ohw, og) = (g.nk(), g.ohw(), g.p.offset_groups);
    let mut t = vec![Tap { idx: [usize::MAX; 4], wt: [0.0; 4], dy: [0.0; 4], dx: [0.0; 4], m: 0.0 }; og * nk * pn];
    let tp = SyncPtr(t.as_mut_ptr());
    parallel_for(og * nk, |gk| {
        let (gi, k) = (gk / nk, gk % nk);
        let (ky, kx) = (k / g.kw, k % g.kw);
        let ob = ((i * og + gi) * 2 * nk + 2 * k) * ohw;
        let mb = ((i * og + gi) * nk + k) * ohw;
        for q in 0..pn {
            let pix = p0 + q;
            let (oy, ox) = (pix / g.ow, pix % g.ow);
            let by = (oy * g.p.stride[0] + ky * g.p.dilation[0]) as i64 - g.p.pad[0] as i64;
            let bx = (ox * g.p.stride[1] + kx * g.p.dilation[1]) as i64 - g.p.pad[1] as i64;
            let m = mask.map_or(1.0, |m| m[mb + pix]);
            // SAFETY: each (group, tap) task writes its own row of pn taps.
            unsafe { *tp.get().add(gk * pn + q) = tap(by, bx, off[ob + pix], off[ob + ohw + pix], g.h, g.w, m) };
        }
    });
    t
}

/// The masked samples of image `i`, pixels `p0 .. p0 + pn`: `col [c * nk][pn]`.
fn columns(g: &Geo, xd: &[f32], t: &[Tap], i: usize, pn: usize, col: &mut [f32]) {
    let (nk, hw, cpo) = (g.nk(), g.h * g.w, g.c / g.p.offset_groups);
    let cp = SyncPtr(col.as_mut_ptr());
    parallel_for(g.c, |ch| {
        let plane = &xd[(i * g.c + ch) * hw..(i * g.c + ch + 1) * hw];
        let gi = ch / cpo;
        for k in 0..nk {
            let row = &t[(gi * nk + k) * pn..(gi * nk + k + 1) * pn];
            // SAFETY: each channel task writes its own nk rows.
            let out = unsafe { std::slice::from_raw_parts_mut(cp.get().add((ch * nk + k) * pn), pn) };
            for (o, tp) in out.iter_mut().zip(row) {
                *o = tp.m * tp.sample(plane);
            }
        }
    });
}

/// `y = conv(deform_sample(x, offset, mask), w) + bias`.
pub fn deform_conv_forward(x: &Tensor, w: &Tensor, offset: &Tensor, mask: Option<&Tensor>, bias: Option<&Tensor>, p: &DeformParams) -> Result<Tensor, String> {
    forward_chunked(x, w, offset, mask, bias, p, None)
}

fn forward_chunked(x: &Tensor, w: &Tensor, offset: &Tensor, mask: Option<&Tensor>, bias: Option<&Tensor>, p: &DeformParams, chunk: Option<usize>) -> Result<Tensor, String> {
    let g = Geo::new(x, w, offset, mask, p)?;
    if let Some(b) = bias {
        if b.numel() != g.cout {
            return Err(format!("deformable conv: bias of {} for {} outputs", b.numel(), g.cout));
        }
    }
    let (nk, ohw, groups) = (g.nk(), g.ohw(), g.p.groups);
    let (cg, og_out) = (g.c / groups, g.cout / groups);
    let kg = cg * nk;
    let mut y = Tensor::zeros([g.n, g.cout, g.oh, g.ow]);
    let chunk = chunk.unwrap_or_else(|| g.chunk());
    let mut col = vec![0.0f32; g.c * nk * chunk];
    let mut tmp = vec![0.0f32; og_out * chunk];
    let (xd, od, md, wd) = (x.data(), offset.data(), mask.map(|m| m.data()), w.data());
    let yd = y.data_mut();
    for i in 0..g.n {
        for p0 in (0..ohw).step_by(chunk) {
            let pn = chunk.min(ohw - p0);
            let t = taps(&g, od, md, i, p0, pn);
            columns(&g, xd, &t, i, pn, &mut col[..g.c * nk * pn]);
            for gi in 0..groups {
                sgemm(false, false, og_out, pn, kg, &wd[gi * og_out * kg..(gi + 1) * og_out * kg], &col[gi * kg * pn..(gi + 1) * kg * pn], &mut tmp[..og_out * pn], false);
                for o in 0..og_out {
                    let oc = gi * og_out + o;
                    let b = bias.map_or(0.0, |b| b.data()[oc]);
                    let dst = &mut yd[(i * g.cout + oc) * ohw + p0..(i * g.cout + oc) * ohw + p0 + pn];
                    for (d, &s) in dst.iter_mut().zip(&tmp[o * pn..(o + 1) * pn]) {
                        *d = s + b;
                    }
                }
            }
        }
    }
    Ok(y)
}

/// Gradients of [`deform_conv_forward`]; each only when asked for.
#[derive(Default)]
pub struct DeformGrads {
    pub dx: Option<Tensor>,
    pub dw: Option<Tensor>,
    pub doffset: Option<Tensor>,
    pub dmask: Option<Tensor>,
    pub db: Option<Tensor>,
}

/// `need`: x, w, offset, mask, bias.
pub fn deform_conv_backward(x: &Tensor, w: &Tensor, offset: &Tensor, mask: Option<&Tensor>, dy: &Tensor, p: &DeformParams, need: [bool; 5]) -> Result<DeformGrads, String> {
    let g = Geo::new(x, w, offset, mask, p)?;
    if dy.dims() != [g.n, g.cout, g.oh, g.ow] {
        return Err(format!("deformable conv backward: dy {:?}, expected {:?}", dy.dims(), [g.n, g.cout, g.oh, g.ow]));
    }
    let need_mask = need[3] && mask.is_some();
    let (nk, ohw, groups, og, hw) = (g.nk(), g.ohw(), g.p.groups, g.p.offset_groups, g.h * g.w);
    let (cg, og_out, cpo) = (g.c / groups, g.cout / groups, g.c / og);
    let kg = cg * nk;
    let chunk = g.chunk();
    let (xd, od, md, wd, gd) = (x.data(), offset.data(), mask.map(|m| m.data()), w.data(), dy.data());
    let mut dx = need[0].then(|| Tensor::zeros(x.dims()));
    let mut dw = need[1].then(|| Tensor::zeros(w.dims()));
    let mut doff = need[2].then(|| Tensor::zeros(offset.dims()));
    let mut dmask = need_mask.then(|| Tensor::zeros(mask.unwrap().dims()));
    let db = need[4].then(|| {
        let mut b = Tensor::zeros([g.cout]);
        let bd = b.data_mut();
        for i in 0..g.n {
            for (o, v) in bd.iter_mut().enumerate() {
                *v += gd[(i * g.cout + o) * ohw..(i * g.cout + o + 1) * ohw].iter().map(|&a| a as f64).sum::<f64>() as f32;
            }
        }
        b
    });
    let want_dcol = need[0] || need[2] || need_mask;
    let mut col = vec![0.0f32; if need[1] { g.c * nk * chunk } else { 0 }];
    let mut dcol = vec![0.0f32; if want_dcol { g.c * nk * chunk } else { 0 }];
    let mut gy = vec![0.0f32; og_out * chunk];
    for i in 0..g.n {
        for p0 in (0..ohw).step_by(chunk) {
            let pn = chunk.min(ohw - p0);
            let t = taps(&g, od, md, i, p0, pn);
            if need[1] {
                columns(&g, xd, &t, i, pn, &mut col[..g.c * nk * pn]);
            }
            for gi in 0..groups {
                for o in 0..og_out {
                    let oc = gi * og_out + o;
                    gy[o * pn..(o + 1) * pn].copy_from_slice(&gd[(i * g.cout + oc) * ohw + p0..(i * g.cout + oc) * ohw + p0 + pn]);
                }
                if let Some(dw) = dw.as_mut() {
                    // dW_g += dy_g [og_out, pn] x col_g^T [pn, kg]
                    sgemm(false, true, og_out, kg, pn, &gy[..og_out * pn], &col[gi * kg * pn..(gi + 1) * kg * pn], &mut dw.data_mut()[gi * og_out * kg..(gi + 1) * og_out * kg], true);
                }
                if want_dcol {
                    // dcol_g = W_g^T [kg, og_out] x dy_g [og_out, pn]
                    sgemm(true, false, kg, pn, og_out, &wd[gi * og_out * kg..(gi + 1) * og_out * kg], &gy[..og_out * pn], &mut dcol[gi * kg * pn..(gi + 1) * kg * pn], false);
                }
            }
            if !want_dcol {
                continue;
            }
            let dcol = &dcol[..g.c * nk * pn];
            // offsets and mask: one task per (offset group, tap) owns its entries, summing over the group's channels
            if doff.is_some() || dmask.is_some() {
                let op = doff.as_mut().map(|t| SyncPtr(t.data_mut().as_mut_ptr()));
                let mp = dmask.as_mut().map(|t| SyncPtr(t.data_mut().as_mut_ptr()));
                parallel_for(og * nk, |gk| {
                    let (gi, k) = (gk / nk, gk % nk);
                    let ob = ((i * og + gi) * 2 * nk + 2 * k) * ohw;
                    let mb = ((i * og + gi) * nk + k) * ohw;
                    for q in 0..pn {
                        let tp = &t[gk * pn + q];
                        let (mut sy, mut sx, mut sm) = (0f64, 0f64, 0f64);
                        for ch in gi * cpo..(gi + 1) * cpo {
                            let dc = dcol[(ch * nk + k) * pn + q];
                            if dc == 0.0 {
                                continue;
                            }
                            let plane = &xd[(i * g.c + ch) * hw..(i * g.c + ch + 1) * hw];
                            let (mut vy, mut vx, mut v) = (0.0f32, 0.0f32, 0.0f32);
                            for c4 in 0..4 {
                                if tp.idx[c4] != usize::MAX {
                                    let xv = plane[tp.idx[c4]];
                                    vy += tp.dy[c4] * xv;
                                    vx += tp.dx[c4] * xv;
                                    v += tp.wt[c4] * xv;
                                }
                            }
                            sy += (dc * vy) as f64;
                            sx += (dc * vx) as f64;
                            sm += (dc * v) as f64;
                        }
                        // SAFETY: each (group, tap) task writes its own offset and mask entries.
                        unsafe {
                            if let Some(op) = &op {
                                *op.get().add(ob + p0 + q) = (sy * tp.m as f64) as f32;
                                *op.get().add(ob + ohw + p0 + q) = (sx * tp.m as f64) as f32;
                            }
                            if let Some(mp) = &mp {
                                *mp.get().add(mb + p0 + q) = sm as f32;
                            }
                        }
                    }
                });
            }
            // input: one task per channel scatters into its own plane
            if let Some(dx) = dx.as_mut() {
                let xp = SyncPtr(dx.data_mut().as_mut_ptr());
                parallel_for(g.c, |ch| {
                    let gi = ch / cpo;
                    // SAFETY: each channel task writes its own plane of image i.
                    let plane = unsafe { std::slice::from_raw_parts_mut(xp.get().add((i * g.c + ch) * hw), hw) };
                    for k in 0..nk {
                        let row = &t[(gi * nk + k) * pn..(gi * nk + k + 1) * pn];
                        let dr = &dcol[(ch * nk + k) * pn..(ch * nk + k + 1) * pn];
                        for (tp, &dc) in row.iter().zip(dr) {
                            let s = dc * tp.m;
                            for c4 in 0..4 {
                                if tp.idx[c4] != usize::MAX {
                                    plane[tp.idx[c4]] += s * tp.wt[c4];
                                }
                            }
                        }
                    }
                });
            }
        }
    }
    Ok(DeformGrads { dx, dw, doffset: doff, dmask, db })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    /// float64 forward from the definition
    fn forward_f64(x: &Tensor, w: &Tensor, off: &Tensor, mask: Option<&Tensor>, b: Option<&Tensor>, p: &DeformParams) -> Vec<f64> {
        let g = Geo::new(x, w, off, mask, p).unwrap();
        let (nk, ohw, og) = (g.nk(), g.ohw(), p.offset_groups);
        let (cg, og_out, cpo) = (g.c / p.groups, g.cout / p.groups, g.c / og);
        let (xd, od, wd) = (x.data(), off.data(), w.data());
        let samp = |i: usize, ch: usize, y: f64, xx: f64| -> f64 {
            if y <= -1.0 || xx <= -1.0 || y >= g.h as f64 || xx >= g.w as f64 {
                return 0.0;
            }
            let (y0, x0) = (y.floor(), xx.floor());
            let (fy, fx) = (y - y0, xx - x0);
            let at = |a: f64, b: f64| if a >= 0.0 && b >= 0.0 && (a as usize) < g.h && (b as usize) < g.w { xd[((i * g.c + ch) * g.h + a as usize) * g.w + b as usize] as f64 } else { 0.0 };
            (1.0 - fy) * (1.0 - fx) * at(y0, x0) + (1.0 - fy) * fx * at(y0, x0 + 1.0) + fy * (1.0 - fx) * at(y0 + 1.0, x0) + fy * fx * at(y0 + 1.0, x0 + 1.0)
        };
        let mut y = vec![0f64; g.n * g.cout * ohw];
        for i in 0..g.n {
            for oc in 0..g.cout {
                let gi = oc / og_out;
                for pix in 0..ohw {
                    let (oy, ox) = (pix / g.ow, pix % g.ow);
                    let mut s = b.map_or(0.0, |b| b.data()[oc] as f64);
                    for cl in 0..cg {
                        let ch = gi * cg + cl;
                        let go = ch / cpo;
                        for k in 0..nk {
                            let (ky, kx) = (k / g.kw, k % g.kw);
                            let ob = ((i * og + go) * 2 * nk + 2 * k) * ohw + pix;
                            let yy = (oy * p.stride[0] + ky * p.dilation[0]) as f64 - p.pad[0] as f64 + od[ob] as f64;
                            let xx = (ox * p.stride[1] + kx * p.dilation[1]) as f64 - p.pad[1] as f64 + od[ob + ohw] as f64;
                            let m = mask.map_or(1.0, |m| m.data()[((i * og + go) * nk + k) * ohw + pix] as f64);
                            s += wd[(oc * cg + cl) * nk + k] as f64 * m * samp(i, ch, yy, xx);
                        }
                    }
                    y[(i * g.cout + oc) * ohw + pix] = s;
                }
            }
        }
        y
    }

    struct Case {
        n: usize,
        c: usize,
        cout: usize,
        h: usize,
        w: usize,
        k: [usize; 2],
        p: DeformParams,
        mask: bool,
    }

    fn cases() -> Vec<Case> {
        let dp = |s: usize, pd: usize, d: usize, g: usize, og: usize| DeformParams { stride: [s, s], pad: [pd, pd], dilation: [d, d], groups: g, offset_groups: og };
        vec![
            Case { n: 1, c: 3, cout: 4, h: 7, w: 6, k: [3, 3], p: dp(1, 1, 1, 1, 1), mask: false },
            Case { n: 2, c: 4, cout: 6, h: 9, w: 8, k: [3, 3], p: dp(2, 1, 1, 2, 2), mask: true },
            Case { n: 1, c: 6, cout: 4, h: 8, w: 9, k: [3, 2], p: dp(1, 0, 2, 1, 3), mask: true },
            Case { n: 2, c: 8, cout: 8, h: 6, w: 6, k: [1, 1], p: dp(1, 0, 1, 4, 1), mask: false },
            Case { n: 1, c: 16, cout: 32, h: 12, w: 11, k: [3, 3], p: dp(1, 1, 1, 1, 1), mask: true },
        ]
    }

    fn inputs(cs: &Case, r: &mut Rng) -> (Tensor, Tensor, Tensor, Option<Tensor>, Tensor) {
        let (oh, ow) = {
            let g = |i: usize, pd: usize, d: usize, k: usize, s: usize| (i + 2 * pd - d * (k - 1) - 1) / s + 1;
            (g(cs.h, cs.p.pad[0], cs.p.dilation[0], cs.k[0], cs.p.stride[0]), g(cs.w, cs.p.pad[1], cs.p.dilation[1], cs.k[1], cs.p.stride[1]))
        };
        let nk = cs.k[0] * cs.k[1];
        let og = cs.p.offset_groups;
        let x = Tensor::randn([cs.n, cs.c, cs.h, cs.w], r);
        let w = Tensor::randn([cs.cout, cs.c / cs.p.groups, cs.k[0], cs.k[1]], r);
        // offsets up to +-2.5 pixels: many samples fall between pixels and some outside the map
        let off = Tensor::from_vec(Tensor::randn([cs.n * 2 * og * nk * oh * ow], r).data().iter().map(|v| v * 1.3).collect(), [cs.n, 2 * og * nk, oh, ow]);
        let mask = cs.mask.then(|| Tensor::from_vec(Tensor::randn([cs.n * og * nk * oh * ow], r).data().iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect(), [cs.n, og * nk, oh, ow]));
        let b = Tensor::randn([cs.cout], r);
        (x, w, off, mask, b)
    }

    #[test]
    fn forward_matches_float64() {
        let mut r = Rng::new(31);
        for (ci, cs) in cases().iter().enumerate() {
            let (x, w, off, mask, b) = inputs(cs, &mut r);
            let got = deform_conv_forward(&x, &w, &off, mask.as_ref(), Some(&b), &cs.p).unwrap();
            let want = forward_f64(&x, &w, &off, mask.as_ref(), Some(&b), &cs.p);
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            let e = got.data().iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max) / scale;
            assert!(e < 2e-6, "case {ci}: max error {e:.2e}");
        }
    }

    /// Every gradient against central differences of the float64 forward (offsets kept away from pixel edges, where
    /// bilinear sampling has kinks).
    #[test]
    fn backward_matches_float64_differences() {
        let mut r = Rng::new(32);
        for (ci, cs) in cases().iter().enumerate() {
            let (x, w, off0, mask, b) = inputs(cs, &mut r);
            // keep offsets' fractional parts in [0.2, 0.8]: the numeric derivative steps no edge
            let off = Tensor::from_vec(off0.data().iter().map(|v| v.floor() + 0.2 + 0.6 * (v - v.floor())).collect(), off0.dims());
            let dy = Tensor::randn([cs.n, cs.cout, off.dim(2), off.dim(3)], &mut r);
            let gr = deform_conv_backward(&x, &w, &off, mask.as_ref(), &dy, &cs.p, [true, true, true, true, true]).unwrap();
            let loss = |x: &Tensor, w: &Tensor, off: &Tensor, mask: Option<&Tensor>, b: &Tensor| forward_f64(x, w, off, mask, Some(b), &cs.p).iter().zip(dy.data()).map(|(a, &g)| a * g as f64).sum::<f64>();
            let check = |name: &str, t: &Tensor, grad: &Tensor, f: &dyn Fn(&Tensor) -> f64| {
                let h = 1e-3f64;
                let idx: Vec<usize> = (0..t.numel()).step_by((t.numel() / 12).max(1)).collect();
                for &k in &idx {
                    let mut tp = t.clone();
                    tp.data_mut()[k] = (t.data()[k] as f64 + h) as f32;
                    let mut tm = t.clone();
                    tm.data_mut()[k] = (t.data()[k] as f64 - h) as f32;
                    let num = (f(&tp) - f(&tm)) / ((tp.data()[k] as f64) - (tm.data()[k] as f64));
                    let an = grad.data()[k] as f64;
                    assert!((num - an).abs() <= 2e-3 * (1.0 + num.abs()), "case {ci} d{name}[{k}]: analytic {an:.6} numeric {num:.6}");
                }
            };
            check("x", &x, gr.dx.as_ref().unwrap(), &|t| loss(t, &w, &off, mask.as_ref(), &b));
            check("w", &w, gr.dw.as_ref().unwrap(), &|t| loss(&x, t, &off, mask.as_ref(), &b));
            check("offset", &off, gr.doffset.as_ref().unwrap(), &|t| loss(&x, &w, t, mask.as_ref(), &b));
            if let Some(m) = &mask {
                check("mask", m, gr.dmask.as_ref().unwrap(), &|t| loss(&x, &w, &off, Some(t), &b));
            }
            check("b", &b, gr.db.as_ref().unwrap(), &|t| loss(&x, &w, &off, mask.as_ref(), t));
        }
    }

    /// Chunking does not change the result: chunks of 37 pixels give the bits of one chunk.
    #[test]
    fn chunks_are_exact() {
        let mut r = Rng::new(33);
        let cs = Case { n: 2, c: 24, cout: 16, h: 23, w: 19, k: [3, 3], p: DeformParams { pad: [1, 1], offset_groups: 2, groups: 2, ..Default::default() }, mask: true };
        let (x, w, off, mask, b) = inputs(&cs, &mut r);
        let one = forward_chunked(&x, &w, &off, mask.as_ref(), Some(&b), &cs.p, Some(23 * 19)).unwrap();
        let many = forward_chunked(&x, &w, &off, mask.as_ref(), Some(&b), &cs.p, Some(37)).unwrap();
        assert_eq!(one.data(), many.data());
    }

    /// A deep layer (2304 terms per output, several chunks): with zero offsets it is a plain conv, and its error vs
    /// float64 is within 1.5x the CPU conv's on the same layer.
    #[test]
    fn deep_layer_accuracy() {
        let mut r = Rng::new(34);
        let cs = Case { n: 1, c: 256, cout: 8, h: 130, w: 130, k: [3, 3], p: DeformParams { pad: [1, 1], ..Default::default() }, mask: false };
        let (x, w, off, _, b) = inputs(&cs, &mut r);
        let g = Geo::new(&x, &w, &off, None, &cs.p).unwrap();
        assert!(g.chunk() < g.ohw(), "the test layer should take several chunks");
        let zero = Tensor::zeros(off.dims());
        let got = deform_conv_forward(&x, &w, &zero, None, Some(&b), &cs.p).unwrap();
        let want = forward_f64(&x, &w, &zero, None, Some(&b), &cs.p);
        let plain = crate::kernels::conv::conv_forward(&x, &w, Some(&b), &crate::kernels::conv::ConvParams::uniform(2, 1, 1, 1, 1));
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let err = |t: &Tensor| t.data().iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max) / scale;
        let (e, ep) = (err(&got), err(&plain));
        eprintln!("deep layer: deformable {e:.2e}, plain conv {ep:.2e}");
        assert!(e <= ep.max(1e-6) * 1.5, "deformable {e:.2e} vs plain conv {ep:.2e}");
        // and with offsets, against float64 at the same tolerance
        let got = deform_conv_forward(&x, &w, &off, None, Some(&b), &cs.p).unwrap();
        let want = forward_f64(&x, &w, &off, None, Some(&b), &cs.p);
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let e2 = got.data().iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max) / scale;
        eprintln!("deep layer with offsets: {e2:.2e}");
        assert!(e2 <= ep.max(1e-6) * 1.5, "deformable with offsets {e2:.2e} vs plain conv {ep:.2e}");
    }
}
