//! GPU versions of the kernels training uses, for tensors on [`Device::Cuda`] (managed memory).
//!
//! Each returns `None` for a case it does not cover; the CPU kernel then runs on the same memory (slower, but
//! correct), so every model trains on the GPU whatever its ops. Results are on the GPU.
//!
//! Accuracy: the convolutions use the two-level sums of the inference kernels (a fresh partial every 64 terms), the
//! weight gradient adds a third level over batch splits, and reductions over a batch (batch-norm statistics, bias
//! gradients, pooling) accumulate in f64. The elementwise and optimizer arithmetic rounds exactly as the CPU's.

use crate::kernels::activation::Activation;
use crate::kernels::conv::{ConvGrads, ConvParams};
use crate::kernels::cuda::{batched_matmul, batched_matmul_sums, kern, launch_n, IgemmConv};
use crate::kernels::norm::NormStats;
use crate::kernels::pool::PoolParams;
use crate::runtime::cuda::{Arg, Gpu};
use crate::tensor::device::Device;
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

fn ck<T>(r: crate::runtime::cuda::Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("CUDA: {}", e.0))
}

fn u(v: usize) -> Arg {
    Arg::U32(v as u32)
}

fn p(t: &Tensor) -> Arg {
    Arg::Ptr(t.dev_ptr())
}

fn opt(t: Option<&Tensor>) -> Arg {
    Arg::Ptr(t.map_or(0, |t| t.dev_ptr()))
}

/// The tensor on the GPU (a copy if it is on the host).
pub fn dev(t: &Tensor) -> Tensor {
    if t.is_cuda() {
        t.clone()
    } else {
        t.to(Device::Cuda)
    }
}

fn run(name: &'static str, n: usize, args: &[Arg]) {
    ck(launch_n(ck(kern(name)), n, args))
}

/// Does this call go to the GPU? (Any input on it, and a GPU present.)
fn on_gpu(ts: &[&Tensor]) -> bool {
    ts.iter().any(|t| t.is_cuda()) && Gpu::get().is_ok()
}

// ---------------------------------------------------------------------------------------------------------------------
// convolution
// ---------------------------------------------------------------------------------------------------------------------

type Geo = (usize, usize, [usize; 2], [usize; 2], [usize; 2], [usize; 2]);

/// The conv kernels for a geometry, kept across steps (offset tables, tile choices).
fn geometry(g: Geo) -> Arc<IgemmConv> {
    static G: Mutex<Option<HashMap<Geo, Arc<IgemmConv>>>> = Mutex::new(None);
    let mut m = G.lock().unwrap();
    let m = m.get_or_insert_with(HashMap::new);
    m.entry(g).or_insert_with(|| Arc::new(ck(IgemmConv::geometry(g.0, g.1, g.2, g.3, g.4, g.5)))).clone()
}

/// `[rows, cols]` -> `[cols, rows]`
fn transpose(x: &Tensor, rows: usize, cols: usize) -> Tensor {
    let y = Tensor::empty_cuda([cols, rows]);
    let k = ck(kern("vk_transpose"));
    ck(k.launch([cols.div_ceil(32) as u32, rows.div_ceil(32) as u32, 1], [32, 8, 1], 0, &[p(x), p(&y), u(rows), u(cols)]));
    y
}

fn conv2d_ok(x: &Tensor, w: &Tensor, prm: &ConvParams) -> bool {
    x.ndim() == 4 && w.ndim() == 4 && prm.groups == 1 && x.dim(1) == w.dim(1)
}

fn out_hw(h: usize, k: usize, s: usize, pd: usize, d: usize) -> usize {
    (h + 2 * pd - d * (k - 1) - 1) / s + 1
}

/// Whether 3x3 stride-1 convs in training use Winograd F(4x4, 3x3): about 1.6x faster, with an error (a few 1e-6 of the
/// largest output) below what cuDNN's training convolutions show (1e-5); off, the two-level direct sums (about 2e-7).
static FAST_TRAIN_CONV: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_fast_train_conv(on: bool) {
    FAST_TRAIN_CONV.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The Winograd tile (4: F(4x4, 3x3), 2: F(2x2, 3x3)) for a 3x3 stride-1 conv in training, from the shape alone:
/// groups 1, dilation 1, padding at most 2, enough channels, and at least 32 tiles. F(2x2) (about 4e-7 relative error,
/// as direct convs) unless the image is large: F(4x4) (up to about 1e-5, as cuDNN's training convs) only from 12x12
/// outputs, where it is markedly faster (at 8x8 the two take the same time on a GTX 1050).
fn wino_tile(c: usize, m: usize, n: usize, oh: usize, ow: usize, pd: [usize; 2]) -> Option<usize> {
    if !FAST_TRAIN_CONV.load(std::sync::atomic::Ordering::Relaxed) || c < 32 || m < 32 || pd[0] > 2 || pd[1] > 2 {
        return None;
    }
    let big = oh.min(ow) >= 12;
    [4, 2].into_iter().filter(|&f| f == 2 || big).find(|&f| n * oh.div_ceil(f) * ow.div_ceil(f) >= 32)
}

/// The kernels of one Winograd tile size: filter, input, output, dy and filter-gradient transforms.
fn wk(f: usize) -> [&'static str; 5] {
    if f == 4 {
        ["vk_wino4_filter", "vk_wino4_in", "vk_wino4_out", "vk_wino4_dy", "vk_wino4_dfilter"]
    } else {
        ["vk_wino2_filter", "vk_wino2_in", "vk_wino2_out", "vk_wino2_dy", "vk_wino2_dfilter"]
    }
}

/// `y [n, m, oh, ow]` = conv3x3(x [n, c, h, w]) by Winograd F(f x f, 3x3), filters from `w`: `[m][c][3][3]`, or with `flip`
/// the forward weights `[c][m][3][3]` of the conv whose dx this is (rotated 180 degrees).
fn wino(f: usize, x: &Tensor, w: &Tensor, flip: bool, m: usize, bias: Option<&Tensor>, pd: [usize; 2]) -> Tensor {
    let k = wk(f);
    let nx = (f + 2) * (f + 2);
    let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
    let (oh, ow) = (h + 2 * pd[0] - 2, wd + 2 * pd[1] - 2);
    let (th, tw) = (oh.div_ceil(f), ow.div_ceil(f));
    let t = n * th * tw;
    let uu = Tensor::empty_cuda([nx, c, m]);
    let ft = if f == 4 { "vk_wino4_filter_t" } else { "vk_wino2_filter_t" };
    ck(ck(kern(ft)).launch([m.div_ceil(32) as u32, c.div_ceil(8) as u32, 1], [256, 1, 1], 0, &[p(w), p(&uu), u(m), u(c), Arg::U32(flip as u32)]));
    let _ = k[0];
    let v = Tensor::empty_cuda([nx, c, t]);
    run(k[1], c * t, &[p(x), p(&v), u(c), u(h), u(wd), u(th), u(tw), u(t), u(pd[0]), u(pd[1]), u(c * t)]);
    let mb = Tensor::empty_cuda([nx, m, t]);
    // few tiles: the transposed product (the tiles on the GEMM's M side, where narrow tiles exist); the same sums
    let tr = t < m;
    // one-level sums over the channels: Winograd is only taken in fast mode, whose bar is cuDNN's training error
    if tr {
        ck(batched_matmul_sums(v.dev_ptr(), uu.dev_ptr(), mb.dev_ptr(), nx, t, m, c, true));
    } else {
        ck(batched_matmul_sums(uu.dev_ptr(), v.dev_ptr(), mb.dev_ptr(), nx, m, t, c, true));
    }
    let y = Tensor::empty_cuda([n, m, oh, ow]);
    run(k[2], m * t, &[p(&mb), opt(bias), p(&y), u(m), u(t), u(th), u(tw), u(oh), u(ow), u(m * t), Arg::U32(tr as u32)]);
    y
}

pub fn conv_forward(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, prm: &ConvParams) -> Option<Tensor> {
    if !on_gpu(&[x, w]) || !conv2d_ok(x, w, prm) {
        return None;
    }
    let (x, w) = (dev(x), dev(w));
    let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
    let (m, kh, kw) = (w.dim(0), w.dim(2), w.dim(3));
    let (s, pd, d) = ([prm.stride[1], prm.stride[2]], [prm.padding[1], prm.padding[2]], [prm.dilation[1], prm.dilation[2]]);
    if h + 2 * pd[0] < d[0] * (kh - 1) + 1 || wd + 2 * pd[1] < d[1] * (kw - 1) + 1 {
        return None;
    }
    let (oh, ow) = (out_hw(h, kh, s[0], pd[0], d[0]), out_hw(wd, kw, s[1], pd[1], d[1]));
    if let Some(f) = ([kh, kw] == [3, 3] && s == [1, 1] && d == [1, 1]).then(|| wino_tile(c, m, n, oh, ow, pd)).flatten() {
        let b = bias.map(dev);
        return Some(wino(f, &x, &w, false, m, b.as_ref(), pd));
    }
    let wt = transpose(&w, m, c * kh * kw);
    let b = bias.map(dev).unwrap_or_else(|| Tensor::zeros_cuda([m]));
    let y = Tensor::empty_cuda([n, m, oh, ow]);
    let geo = geometry((c, m, [kh, kw], s, pd, d));
    ck(geo.run_with((wt.dev_ptr(), b.dev_ptr()), x.dev_ptr(), [n, c, h, wd], None, y.dev_ptr()));
    Some(y)
}

/// `dw[m][k]` over the batch: the two-level sums, then the batch splits added in order (splits from the shape only).
fn conv_dw(x: &Tensor, dy: &Tensor, w_dims: &[usize], prm: &ConvParams) -> Tensor {
    let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
    let (m, kh, kw) = (w_dims[0], w_dims[2], w_dims[3]);
    let (oh, ow) = (dy.dim(2), dy.dim(3));
    let (kk, pp) = (c * kh * kw, n * oh * ow);
    let blocks = kk.div_ceil(64) * m.div_ceil(64);
    let mut splits = 1;
    while blocks * splits < 40 && pp / (splits * 2) >= 512 && splits < 64 {
        splits *= 2;
    }
    let pc = pp.div_ceil(splits).div_ceil(64) * 64;
    let splits = pp.div_ceil(pc);
    let dw = Tensor::empty_cuda(w_dims.to_vec());
    let out = if splits > 1 { Tensor::empty_cuda([splits * m * kk]) } else { dw.clone() };
    let args = [
        p(x), p(dy), p(&out), u(m), u(kk), u(pp), u(c), u(h), u(wd), u(oh * ow), u(ow), u(kh), u(kw),
        u(prm.stride[1]), u(prm.stride[2]), u(prm.padding[1]), u(prm.padding[2]), u(prm.dilation[1]), u(prm.dilation[2]), u(pc),
        u(splits), u(0), u(0),
    ];
    const TILES: [(&str, usize, usize); 4] = [("vk_dw_128x128", 128, 128), ("vk_dw_64x128", 64, 128), ("vk_dw_128x64", 128, 64), ("vk_dw_64x64", 64, 64)];
    let go = |t: usize| {
        let (name, bm, bn) = TILES[t];
        ck(kern(name)).launch([kk.div_ceil(bn) as u32, m.div_ceil(bm) as u32, splits as u32], [256, 1, 1], 0, &args)
    };
    // every tile gives the same bits (one thread sums each output, in order): time them once per shape
    static BEST: Mutex<Option<HashMap<(usize, usize, usize, usize), usize>>> = Mutex::new(None);
    let key = (m, kk, pp, splits);
    let known = BEST.lock().unwrap().get_or_insert_with(HashMap::new).get(&key).copied();
    let tile = known.unwrap_or_else(|| {
        let gpu = ck(Gpu::get());
        let mut best = (f32::INFINITY, 0);
        for t in 0..TILES.len() {
            ck(go(t));
            let ms = (0..3).map(|_| ck(gpu.time_ms(|| go(t)))).fold(f32::INFINITY, f32::min);
            if ms < best.0 {
                best = (ms, t);
            }
        }
        BEST.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, best.1);
        best.1
    });
    ck(go(tile));
    if splits > 1 {
        run("vk_sum_splits", m * kk, &[p(&out), p(&dw), u(m * kk), u(splits)]);
    }
    dw
}

/// `dw` of a 3x3 stride-1 conv by Winograd (tile f): V = B^T d B of the input tiles, D = A dY A^T of the output tiles, the
/// (f+2)^2 sums over tiles dU[xi][m][c] = sum_t D[xi][m][t] V[xi][c][t] (as the dW of 1x1 convs: two-level, batch splits from
/// the shape), then dW = G^T dU G.
fn wino_dw(f: usize, x: &Tensor, dy: &Tensor, m: usize, pd: [usize; 2]) -> Tensor {
    let kn = wk(f);
    let nx = (f + 2) * (f + 2);
    let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
    let (oh, ow) = (dy.dim(2), dy.dim(3));
    let (th, tw) = (oh.div_ceil(f), ow.div_ceil(f));
    let t = n * th * tw;
    let dt = if f == 4 { "vk_wino4_dfilter_t" } else { "vk_wino2_dfilter_t" };
    if c % 4 == 0 && m % 4 == 0 {
        // tile-major transforms, then dU[xi] = D^T[xi]^T . V^T[xi] as plain GEMMs (two-level sums), split over the
        // tiles into S even parts (zero rows pad Tp = S * K'; K' a multiple of 64, so the fold points stay at
        // multiples of 64 of each part) until there are about 80 blocks of 64 x 64; the parts summed in order.
        let g = nx * m.div_ceil(64) * c.div_ceil(64);
        let s = 80usize.div_ceil(g).clamp(1, (t / 256).max(1));
        let kp = t.div_ceil(s).div_ceil(64) * 64;
        let tp = s * kp;
        let (it, dyt) = if f == 4 { ("vk_wino4_in_t", "vk_wino4_dy_t") } else { ("vk_wino2_in_t", "vk_wino2_dy_t") };
        let v = Tensor::empty_cuda([nx, tp, c]);
        run(it, c * tp, &[p(x), p(&v), u(c), u(h), u(wd), u(th), u(tw), u(t), u(tp), u(pd[0]), u(pd[1]), u(c * tp)]);
        let dd = Tensor::empty_cuda([nx, tp, m]);
        run(dyt, m * tp, &[p(dy), p(&dd), u(m), u(oh), u(ow), u(th), u(tw), u(t), u(tp), u(m * tp)]);
        let du = Tensor::empty_cuda([nx, m, c]);
        let out = if s > 1 { Tensor::empty_cuda([nx * s, m, c]) } else { du.clone() };
        ck(batched_matmul_sums(dd.dev_ptr(), v.dev_ptr(), out.dev_ptr(), nx * s, m, c, kp, false));
        if s > 1 {
            run("vk_sum_splits_b", nx * m * c, &[p(&out), p(&du), u(m * c), u(s), u(nx * m * c)]);
        }
        let dw = Tensor::empty_cuda([m, c, 3, 3]);
        ck(ck(kern(dt)).launch([m.div_ceil(8) as u32, c.div_ceil(32) as u32, 1], [256, 1, 1], 0, &[p(&du), p(&dw), u(m), u(c)]));
        return dw;
    }
    let v = Tensor::empty_cuda([nx, c, t]);
    run(kn[1], c * t, &[p(x), p(&v), u(c), u(h), u(wd), u(th), u(tw), u(t), u(pd[0]), u(pd[1]), u(c * t)]);
    let dd = Tensor::empty_cuda([nx, m, t]);
    run(kn[3], m * t, &[p(dy), p(&dd), u(m), u(oh), u(ow), u(th), u(tw), u(t), u(m * t)]);
    let blocks = c.div_ceil(64) * m.div_ceil(64) * nx;
    let mut splits = 1;
    while blocks * splits < 40 && t / (splits * 2) >= 512 && splits < 64 {
        splits *= 2;
    }
    let pc = t.div_ceil(splits).div_ceil(64) * 64;
    let splits = t.div_ceil(pc);
    let du = Tensor::empty_cuda([nx, m, c]);
    let out = if splits > 1 { Tensor::empty_cuda([nx * splits * m * c]) } else { du.clone() };
    // as the dW of a 1x1 conv over one "image" of t pixels: x = V[xi] [c][t], dy = D[xi] [m][t]
    let args = [
        p(&v), p(&dd), p(&out), u(m), u(c), u(t), u(c), u(1), u(t), u(t), u(t), u(1), u(1), u(1), u(1), u(0), u(0), u(1), u(1), u(pc), u(splits), u(c * t), u(m * t),
    ];
    const TILES: [(&str, usize, usize); 4] = [("vk_dw_128x128", 128, 128), ("vk_dw_64x128", 64, 128), ("vk_dw_128x64", 128, 64), ("vk_dw_64x64", 64, 64)];
    let go = |k: usize| {
        let (name, bm, bn) = TILES[k];
        ck(kern(name)).launch([c.div_ceil(bn) as u32, m.div_ceil(bm) as u32, (nx * splits) as u32], [256, 1, 1], 0, &args)
    };
    let tile = tuned(("wdw", m, c, t * 8 + f, splits), TILES.len(), &go);
    ck(go(tile));
    if splits > 1 {
        run("vk_sum_splits_b", nx * m * c, &[p(&out), p(&du), u(m * c), u(splits), u(nx * m * c)]);
    }
    let dw = Tensor::empty_cuda([m, c, 3, 3]);
    ck(ck(kern(dt)).launch([m.div_ceil(8) as u32, c.div_ceil(32) as u32, 1], [256, 1, 1], 0, &[p(&du), p(&dw), u(m), u(c)]));
    let _ = kn[4];
    dw
}

/// The fastest of `n` variants that give the same bits, timed once per key.
fn tuned(key: (&'static str, usize, usize, usize, usize), n: usize, go: &dyn Fn(usize) -> crate::runtime::cuda::Result<()>) -> usize {
    static BEST: Mutex<Option<HashMap<(&'static str, usize, usize, usize, usize), usize>>> = Mutex::new(None);
    if let Some(&t) = BEST.lock().unwrap().get_or_insert_with(HashMap::new).get(&key) {
        return t;
    }
    let gpu = ck(Gpu::get());
    let mut best = (f32::INFINITY, 0);
    for t in 0..n {
        ck(go(t));
        let ms = (0..3).map(|_| ck(gpu.time_ms(|| go(t)))).fold(f32::INFINITY, f32::min);
        if ms < best.0 {
            best = (ms, t);
        }
    }
    BEST.lock().unwrap().get_or_insert_with(HashMap::new).insert(key, best.1);
    best.1
}

/// `dx` as a stride-1 conv of `dy` (spread out first when the conv is strided) with the flipped, transposed weights.
fn conv_dx(x_dims: &[usize], w: &Tensor, dy: &Tensor, prm: &ConvParams) -> Option<Tensor> {
    let (n, c, h, wd) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3]);
    let (m, kh, kw) = (w.dim(0), w.dim(2), w.dim(3));
    let (oh, ow) = (dy.dim(2), dy.dim(3));
    let (s, pd, d) = ([prm.stride[1], prm.stride[2]], [prm.padding[1], prm.padding[2]], [prm.dilation[1], prm.dilation[2]]);
    let ext = [d[0] * (kh - 1), d[1] * (kw - 1)];
    if pd[0] > ext[0] || pd[1] > ext[1] {
        return None;
    }
    let off = [ext[0] - pd[0], ext[1] - pd[1]];
    if let Some(f) = ([kh, kw] == [3, 3] && s == [1, 1] && d == [1, 1]).then(|| wino_tile(m, c, n, h, wd, off)).flatten() {
        return Some(wino(f, dy, w, true, c, None, off));
    }
    let wt = Tensor::empty_cuda([m * kh * kw, c]);
    run("vk_wflip", wt.numel(), &[p(w), p(&wt), u(m), u(c), u(kh), u(kw), u(wt.numel())]);
    let zero = Tensor::zeros_cuda([c]);
    let dx = Tensor::empty_cuda([n, c, h, wd]);
    if s == [1, 1] {
        let geo = geometry((m, c, [kh, kw], [1, 1], off, d));
        ck(geo.run_with((wt.dev_ptr(), zero.dev_ptr()), dy.dev_ptr(), [n, m, oh, ow], None, dx.dev_ptr()));
        return Some(dx);
    }
    if d != [1, 1] {
        // dilated and strided: dy spread out, then a stride-1 conv
        let (zh, zw) = (h + ext[0], wd + ext[1]);
        let z = Tensor::zeros_cuda([n, m, zh, zw]);
        run("vk_spread", dy.numel(), &[p(dy), p(&z), u(dy.numel()), u(oh), u(ow), u(zh), u(zw), u(s[0]), u(s[1]), u(off[0]), u(off[1])]);
        let geo = geometry((m, c, [kh, kw], [1, 1], [0, 0], d));
        ck(geo.run_with((wt.dev_ptr(), zero.dev_ptr()), z.dev_ptr(), [n, m, zh, zw], None, dx.dev_ptr()));
        return Some(dx);
    }
    drop(wt);
    // Strided: each output phase (iy % sh, ix % sw) is a stride-1 conv of dy with that phase's taps (no zeros multiplied).
    // dx[s u + a] = sum over j of w[r + s j] dy[u + q - j], r = (a + p) % s, q = (a + p - r) / s.
    let phase = |a: usize, s: usize, k: usize, pd: usize, h: usize, oh: usize| {
        let r = (a + pd) % s;
        let jn = if r < k { (k - r).div_ceil(s) } else { 0 };
        let q = (a + pd - r) / s;
        let uu = (h - a).div_ceil(s); // outputs of this phase
        // conv padding pc: output o reads dy[o + t - pc] and is u = o + (jn - 1 - q) - pc. pc >= jn - 1 - q so u = 0 has an
        // output; outputs oh + 2 pc - jn + 1 must reach u = uu - 1, which needs pc >= uu - oh + q.
        let base = jn as isize - 1 - q as isize;
        let pc = base.max(0).max(uu as isize - oh as isize + q as isize) as usize;
        let off = base - pc as isize;
        (r, jn, pc, off, uu)
    };
    let dx = if (0..s[0]).any(|a| phase(a, s[0], kh, pd[0], h, oh).1 == 0) || (0..s[1]).any(|b| phase(b, s[1], kw, pd[1], wd, ow).1 == 0) {
        Tensor::zeros_cuda([n, c, h, wd])
    } else {
        dx
    };
    for a in 0..s[0].min(h) {
        let (ry, jy, py, offy, uy) = phase(a, s[0], kh, pd[0], h, oh);
        for b in 0..s[1].min(wd) {
            let (rx, jx, px, offx, ux) = phase(b, s[1], kw, pd[1], wd, ow);
            if jy == 0 || jx == 0 || oh + 2 * py < jy || ow + 2 * px < jx {
                continue;
            }
            let wt = Tensor::empty_cuda([m * jy * jx, c]);
            run("vk_wsub", wt.numel(), &[p(w), p(&wt), u(m), u(c), u(kh), u(kw), u(ry), u(rx), u(s[0]), u(s[1]), u(jy), u(jx), u(wt.numel())]);
            let (sy, sx) = (oh + 2 * py - jy + 1, ow + 2 * px - jx + 1);
            let sub_out = Tensor::empty_cuda([n, c, sy, sx]);
            let geo = geometry((m, c, [jy, jx], [1, 1], [py, px], [1, 1]));
            ck(geo.run_with((wt.dev_ptr(), zero.dev_ptr()), dy.dev_ptr(), [n, m, oh, ow], None, sub_out.dev_ptr()));
            run(
                "vk_scatter_phase",
                sub_out.numel(),
                &[p(&sub_out), p(&dx), u(sub_out.numel()), u(sy), u(sx), u(h), u(wd), u(a), u(b), u(s[0]), u(s[1]), Arg::U32(offy as i32 as u32), Arg::U32(offx as i32 as u32), u(uy), u(ux)],
            );
        }
    }
    Some(dx)
}

pub fn conv_backward(x: &Tensor, w: &Tensor, dy: &Tensor, prm: &ConvParams, need_dx: bool, need_dw: bool, need_db: bool) -> Option<ConvGrads> {
    if !on_gpu(&[x, w, dy]) || !conv2d_ok(x, w, prm) || dy.ndim() != 4 {
        return None;
    }
    let (x, w, dy) = (dev(x), dev(w), dev(dy));
    let dx = if need_dx { Some(conv_dx(x.dims(), &w, &dy, prm)?) } else { None };
    let (c, m, kh, kw) = (w.dim(1), w.dim(0), w.dim(2), w.dim(3));
    let (s, pd, d) = ([prm.stride[1], prm.stride[2]], [prm.padding[1], prm.padding[2]], [prm.dilation[1], prm.dilation[2]]);
    let wino = ([kh, kw] == [3, 3] && s == [1, 1] && d == [1, 1]).then(|| wino_tile(c, m, x.dim(0), dy.dim(2), dy.dim(3), pd)).flatten();
    let dw = need_dw.then(|| match wino {
        Some(f) => wino_dw(f, &x, &dy, m, pd),
        None => conv_dw(&x, &dy, w.dims(), prm),
    });
    let db = need_db.then(|| chan_sum(&dy));
    Some(ConvGrads { dx, dw, db })
}

/// Per-channel sums of `[n, c, ...]` (f64).
pub fn chan_sum(x: &Tensor) -> Tensor {
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let y = Tensor::empty_cuda([c]);
    ck(ck(kern("vk_chan_sum")).launch([c as u32, 1, 1], [256, 1, 1], 0, &[p(x), p(&y), u(n), u(c), u(plane)]));
    y
}

// ---------------------------------------------------------------------------------------------------------------------
// batch norm
// ---------------------------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn batch_norm_train(x: &Tensor, gamma: Option<&Tensor>, beta: Option<&Tensor>, eps: f32, momentum: f32, running: Option<(&mut Tensor, &mut Tensor)>, relu: bool) -> Option<(Tensor, NormStats)> {
    if !on_gpu(&[x]) || x.ndim() < 2 {
        return None;
    }
    let x = dev(x);
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let (g, b) = (gamma.map(dev), beta.map(dev));
    let (mean, inv) = (Tensor::empty_cuda([c]), Tensor::empty_cuda([c]));
    let (rm, rv) = match running {
        Some((rm, rv)) => {
            if !rm.is_cuda() {
                *rm = rm.to(Device::Cuda);
            }
            if !rv.is_cuda() {
                *rv = rv.to(Device::Cuda);
            }
            (Arg::Ptr(rm.dev_ptr_mut()), Arg::Ptr(rv.dev_ptr_mut()))
        }
        None => (Arg::Ptr(0), Arg::Ptr(0)),
    };
    let cnt = n * plane;
    let (len, chunks) = bn_chunks(c, cnt);
    let ws = Tensor::empty_cuda([4 * c * chunks]); // (f64, f64) per chunk
    let y = Tensor::empty_cuda(x.shape());
    let vec = Arg::U32((plane % 4 == 0 && aligned(&[&x, &y])) as u32);
    let warps = (c * chunks) as u32;
    let grid = [warps.div_ceil(8), 1, 1];
    ck(ck(kern("vk_bn_wpart")).launch(grid, [256, 1, 1], 0, &[p(&x), p(&ws), u(c), u(plane), u(cnt), u(len), u(chunks), vec]));
    ck(ck(kern("vk_bn_wapply")).launch(
        grid,
        [256, 1, 1],
        0,
        &[p(&x), p(&y), p(&ws), u(c), u(plane), u(cnt), u(len), u(chunks), vec, opt(g.as_ref()), opt(b.as_ref()), Arg::F32(eps), Arg::F32(momentum), rm, rv, p(&mean), p(&inv), Arg::U32(relu as u32)],
    ));
    Some((y, NormStats { mean, invstd: inv }))
}

/// Batch-norm chunks, a warp each: up to 2048 values (64 a lane), fewer while that leaves under 640 warps to keep the GPU
/// busy; a multiple of 128 (whole float4 groups for every lane). From the shape only: (values per chunk, chunks).
fn bn_chunks(c: usize, cnt: usize) -> (usize, usize) {
    let mut len = 2048;
    while len > 128 && c * cnt.div_ceil(len) < 640 {
        len /= 2;
    }
    (len, cnt.div_ceil(len).max(1))
}

/// Every buffer starts on a 16-byte boundary (float4 access).
fn aligned(ts: &[&Tensor]) -> bool {
    ts.iter().all(|t| t.dev_ptr() % 16 == 0)
}

/// `relu?(x * scale[c] + shift[c])` (eval-mode batch norm).
pub fn channel_affine(x: &Tensor, scale: &[f32], shift: &[f32], relu: bool) -> Option<Tensor> {
    if !on_gpu(&[x]) || x.ndim() < 2 {
        return None;
    }
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let (sc, sh) = (dev(&Tensor::from_slice(scale, [c])), dev(&Tensor::from_slice(shift, [c])));
    let y = Tensor::empty_cuda(x.shape());
    run("vk_affine", x.numel(), &[p(x), p(&y), p(&sc), p(&sh), u(x.numel()), u(c), u(plane), Arg::U32(relu as u32)]);
    Some(y)
}

pub fn batch_norm_backward(x: &Tensor, dy: &Tensor, gamma: Option<&Tensor>, stats: &NormStats, relu_out: Option<&Tensor>, need_dx: bool) -> Option<(Option<Tensor>, Tensor, Tensor)> {
    if !on_gpu(&[x, dy]) || x.ndim() < 2 {
        return None;
    }
    let (x, dy) = (dev(x), dev(dy));
    let (mean, inv) = (dev(&stats.mean), dev(&stats.invstd));
    let ro = relu_out.map(dev);
    let g = gamma.map(dev);
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let (dg, db) = (Tensor::empty_cuda([c]), Tensor::empty_cuda([c]));
    let cnt = n * plane;
    let (len, chunks) = bn_chunks(c, cnt);
    let ws = Tensor::empty_cuda([4 * c * chunks]); // (f64, f64) per chunk
    let dx = need_dx.then(|| Tensor::empty_cuda(x.shape()));
    let mut all = vec![&x, &dy];
    all.extend(ro.as_ref());
    all.extend(dx.as_ref());
    let vec = Arg::U32((plane % 4 == 0 && aligned(&all)) as u32);
    let warps = (c * chunks) as u32;
    let grid = [warps.div_ceil(8), 1, 1];
    ck(ck(kern("vk_bn_wbpart")).launch(grid, [256, 1, 1], 0, &[p(&x), p(&dy), opt(ro.as_ref()), p(&mean), p(&ws), u(c), u(plane), u(cnt), u(len), u(chunks), vec]));
    ck(ck(kern("vk_bn_wbapply")).launch(
        grid,
        [256, 1, 1],
        0,
        &[p(&x), p(&dy), opt(ro.as_ref()), p(&mean), p(&inv), opt(g.as_ref()), p(&ws), u(c), u(plane), u(cnt), u(len), u(chunks), vec, p(&dg), p(&db), opt(dx.as_ref())],
    ));
    Some((dx, dg, db))
}

// ---------------------------------------------------------------------------------------------------------------------
// activations, pooling, linear, elementwise
// ---------------------------------------------------------------------------------------------------------------------

pub fn activation(x: &Tensor, a: Activation) -> Option<Tensor> {
    if !on_gpu(&[x]) {
        return None;
    }
    let (code, al) = match a {
        Activation::Relu => (1, 0.0),
        Activation::Relu6 => (2, 0.0),
        Activation::LeakyRelu(s) => (3, s),
        Activation::Sigmoid => (5, 0.0),
        Activation::Tanh => (6, 0.0),
        Activation::Gelu => (7, 0.0),
        Activation::Silu => (9, 0.0),
    };
    let y = Tensor::empty_cuda(x.shape());
    run("vk_unary", x.numel(), &[p(x), p(&y), u(x.numel()), Arg::U32(code), Arg::F32(al), Arg::F32(0.0)]);
    Some(y)
}

pub fn activation_backward(a: Activation, saved: &Tensor, dy: &Tensor) -> Option<Tensor> {
    if !on_gpu(&[saved, dy]) {
        return None;
    }
    let (s, g) = (dev(saved), dev(dy));
    let (code, al) = match a {
        Activation::Relu => (0, 0.0),
        Activation::Relu6 => (1, 0.0),
        Activation::LeakyRelu(s) => (2, s),
        Activation::Sigmoid => (3, 0.0),
        Activation::Tanh => (4, 0.0),
        Activation::Gelu => (5, 0.0),
        Activation::Silu => (6, 0.0),
    };
    let dx = Tensor::empty_cuda(g.shape());
    run("vk_act_bwd", g.numel(), &[p(&s), p(&g), p(&dx), u(g.numel()), Arg::U32(code), Arg::F32(al)]);
    Some(dx)
}

/// 2-d max pooling: the output and the argmax of each output in its plane (on the GPU, as u32 bits).
pub fn max_pool(x: &Tensor, prm: &PoolParams) -> Option<(Tensor, Tensor)> {
    if !on_gpu(&[x]) || x.ndim() != 4 {
        return None;
    }
    let od = crate::kernels::pool::pool_out_dims(x.dims(), prm);
    let (h, w, oh, ow) = (x.dim(2), x.dim(3), od[2], od[3]);
    let y = Tensor::empty_cuda(od.clone());
    let idx = Tensor::empty_cuda(od);
    run(
        "vk_maxpool_fw",
        y.numel(),
        &[p(x), p(&y), p(&idx), u(y.numel()), u(h), u(w), u(oh), u(ow), u(prm.kernel[1]), u(prm.kernel[2]), u(prm.stride[1]), u(prm.stride[2]), u(prm.padding[1]), u(prm.padding[2])],
    );
    Some((y, idx))
}

pub fn max_pool_backward(x_dims: &[usize], idx: &Tensor, dy: &Tensor, prm: &PoolParams) -> Tensor {
    let dy = dev(dy);
    let dx = Tensor::empty_cuda(x_dims.to_vec());
    let (h, w, oh, ow) = (x_dims[2], x_dims[3], dy.dim(2), dy.dim(3));
    let name = match (prm.kernel[1], prm.kernel[2], prm.stride[1], prm.stride[2]) {
        (3, 3, 2, 2) => "vk_maxpool_bw_k3s2",
        (2, 2, 2, 2) => "vk_maxpool_bw_k2s2",
        _ => "vk_maxpool_bw",
    };
    run(
        name,
        dx.numel(),
        &[p(&dy), p(idx), p(&dx), u(dx.numel()), u(h), u(w), u(oh), u(ow), u(prm.kernel[1]), u(prm.kernel[2]), u(prm.stride[1]), u(prm.stride[2]), u(prm.padding[1]), u(prm.padding[2])],
    );
    dx
}

pub fn global_avg_pool(x: &Tensor) -> Option<Tensor> {
    if !on_gpu(&[x]) || x.ndim() < 3 {
        return None;
    }
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let mut d = vec![n, c];
    d.extend(std::iter::repeat(1).take(x.ndim() - 2));
    let y = Tensor::empty_cuda(d);
    let planes = n * c;
    ck(ck(kern("vk_gap_fw")).launch([(planes * 32).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &[p(x), p(&y), u(planes), u(plane)]));
    Some(y)
}

pub fn global_avg_pool_backward(x_dims: &[usize], dy: &Tensor) -> Option<Tensor> {
    if !on_gpu(&[dy]) {
        return None;
    }
    let nc = x_dims[0] * x_dims[1];
    let dx = Tensor::empty_cuda(x_dims.to_vec());
    let plane = dx.numel() / nc.max(1);
    run("vk_gap_bw", dx.numel(), &[p(dy), p(&dx), u(dx.numel()), u(plane), Arg::F32(1.0 / plane as f32)]);
    Some(dx)
}

/// `y [M, N] = a [M, K] . b [K, N]`, given `at` = `a` transposed (`[K, M]`).
fn mm(at: &Tensor, b: &Tensor, m: usize, n: usize, k: usize) -> Tensor {
    let y = Tensor::empty_cuda([m, n]);
    ck(batched_matmul(at.dev_ptr(), b.dev_ptr(), y.dev_ptr(), 1, m, n, k));
    y
}

pub fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Option<Tensor> {
    if !on_gpu(&[x, w]) {
        return None;
    }
    let (x, w) = (dev(x), dev(w));
    let (outf, inf) = (w.dim(0), w.dim(1));
    let rows = x.numel() / inf;
    // y = x . w^T: at = x^T [in, rows], b = w^T [in, out]
    let y = mm(&transpose(&x, rows, inf), &transpose(&w, outf, inf), rows, outf, inf);
    if let Some(b) = b {
        let b = dev(b);
        run("vk_add_rows", y.numel(), &[p(&y), p(&b), u(y.numel()), u(outf)]);
    }
    let mut od = x.dims().to_vec();
    *od.last_mut().unwrap() = outf;
    Some(y.reshape(&od))
}

#[allow(clippy::type_complexity)]
pub fn linear_backward(x: &Tensor, w: &Tensor, dy: &Tensor, need_dx: bool, need_dw: bool, need_db: bool) -> Option<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    if !on_gpu(&[x, w, dy]) {
        return None;
    }
    let (x, w, dy) = (dev(x), dev(w), dev(dy));
    let (outf, inf) = (w.dim(0), w.dim(1));
    let rows = x.numel() / inf;
    // dx [rows, in] = dy [rows, out] . w [out, in]
    let dx = need_dx.then(|| mm(&transpose(&dy, rows, outf), &w, rows, inf, outf).reshape(x.dims()));
    // dw [out, in] = dy^T [out, rows] . x [rows, in]
    let dw = need_dw.then(|| mm(&dy, &x, outf, inf, rows));
    let db = need_db.then(|| {
        let db = Tensor::empty_cuda([outf]);
        run("vk_col_sum", outf, &[p(&dy), p(&db), u(rows), u(outf)]);
        db
    });
    Some((dx, dw, db))
}

/// Same-shape `a op b` (0 add, 1 sub, 2 mul, 3 div).
pub fn binary_same(op: u32, a: &Tensor, b: &Tensor) -> Option<Tensor> {
    if !on_gpu(&[a, b]) || a.dims() != b.dims() {
        return None;
    }
    let (a, b) = (dev(a), dev(b));
    let y = Tensor::empty_cuda(a.shape());
    run("vk_binary_same", a.numel(), &[p(&a), p(&b), p(&y), Arg::U32(op), u(a.numel())]);
    Some(y)
}

/// `a + b` into `a`'s buffer (copied first on the GPU if shared).
pub fn add_into(mut a: Tensor, b: &Tensor) -> Result<Tensor, Tensor> {
    if !on_gpu(&[&a, b]) || a.dims() != b.dims() {
        return Err(a);
    }
    if !a.is_cuda() {
        a = a.to(Device::Cuda);
    }
    let b = dev(b);
    let n = a.numel();
    let ap = a.dev_ptr_mut();
    run("vk_add_inplace", n, &[Arg::Ptr(ap), p(&b), u(n)]);
    Ok(a)
}

pub fn scale(x: &Tensor, s: f32) -> Option<Tensor> {
    if !on_gpu(&[x]) {
        return None;
    }
    let y = Tensor::empty_cuda(x.shape());
    run("vk_scale", x.numel(), &[p(x), p(&y), u(x.numel()), Arg::F32(s)]);
    Some(y)
}

// ---------------------------------------------------------------------------------------------------------------------
// optimizers
// ---------------------------------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub fn sgd(param: &mut Tensor, g: &Tensor, buf: Option<&mut Tensor>, lr: f32, momentum: f32, wd: f32, nesterov: bool, first: bool) {
    let g = dev(g);
    let n = param.numel();
    let pp = param.dev_ptr_mut();
    let bp = buf.map_or(0, |b| b.dev_ptr_mut());
    run("vk_sgd", n, &[Arg::Ptr(pp), p(&g), Arg::Ptr(bp), u(n), Arg::F32(lr), Arg::F32(momentum), Arg::F32(wd), Arg::U32(nesterov as u32), Arg::U32(first as u32)]);
}

#[allow(clippy::too_many_arguments)]
pub fn adam(param: &mut Tensor, g: &Tensor, m: &mut Tensor, v: &mut Tensor, b1: f32, b2: f32, step_size: f32, bc2_sqrt: f32, eps: f32, wd: f32, decoupled: f32) {
    let g = dev(g);
    let n = param.numel();
    let (pp, mp, vp) = (param.dev_ptr_mut(), m.dev_ptr_mut(), v.dev_ptr_mut());
    run(
        "vk_adam",
        n,
        &[Arg::Ptr(pp), p(&g), Arg::Ptr(mp), Arg::Ptr(vp), u(n), Arg::F32(b1), Arg::F32(b2), Arg::F32(step_size), Arg::F32(bc2_sqrt), Arg::F32(eps), Arg::F32(wd), Arg::F32(decoupled)],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    fn gpu() -> bool {
        Gpu::get().is_ok()
    }

    fn rel(a: &Tensor, b: &Tensor) -> f32 {
        assert_eq!(a.dims(), b.dims());
        let s = b.data().iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
        a.data().iter().zip(b.data()).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / s
    }

    fn pick(r: &mut Rng, xs: &[usize]) -> usize {
        xs[r.below(xs.len())]
    }

    fn err64(a: &Tensor, r: &[f64]) -> f64 {
        let s = r.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-30);
        a.data().iter().zip(r).fold(0f64, |m, (x, y)| m.max((*x as f64 - y).abs())) / s
    }

    /// Batch-norm input gradient in float64 (batch statistics, eps 1e-5).
    /// Running mean and variance after one update from (0, 1) with momentum `mo`, in float64 (unbiased variance).
    fn running_f64(x: &Tensor, mo: f64) -> (Vec<f64>, Vec<f64>) {
        let (n, c, hw) = (x.dim(0), x.dim(1), x.dim(2) * x.dim(3));
        let d = x.data();
        let (mut ms, mut vs) = (vec![], vec![]);
        for ci in 0..c {
            let v: Vec<f64> = (0..n).flat_map(|ni| d[(ni * c + ci) * hw..][..hw].iter().map(|&v| v as f64)).collect();
            let m = v.len() as f64;
            let mean = v.iter().sum::<f64>() / m;
            let var = v.iter().map(|&a| (a - mean) * (a - mean)).sum::<f64>() / m;
            ms.push(mo * mean);
            vs.push((1.0 - mo) + mo * var * if m > 1.0 { m / (m - 1.0) } else { 1.0 });
        }
        (ms, vs)
    }

    /// max |a - f| / max |f|
    fn err_vs(a: &Tensor, f: &[f64]) -> f64 {
        let d = a.data();
        let s = f.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
        d.iter().zip(f).map(|(&a, &f)| (a as f64 - f).abs()).fold(0.0, f64::max) / s
    }

    fn bn_dx_f64(x: &Tensor, dy: &Tensor, g: &Tensor, relu_out: Option<&Tensor>) -> Vec<f64> {
        let (n, c) = (x.dim(0), x.dim(1));
        let plane = x.numel() / (n * c);
        let m = (n * plane) as f64;
        let (xd, gd) = (x.data(), dy.data());
        let mut out = vec![0f64; x.numel()];
        for ch in 0..c {
            let idx: Vec<usize> = (0..n).flat_map(|b| ((b * c + ch) * plane..(b * c + ch + 1) * plane).collect::<Vec<_>>()).collect();
            let mu = idx.iter().map(|&i| xd[i] as f64).sum::<f64>() / m;
            let var = idx.iter().map(|&i| (xd[i] as f64 - mu).powi(2)).sum::<f64>() / m;
            let inv = 1.0 / (var + 1e-5).sqrt();
            let gm = |i: usize| if relu_out.is_some_and(|r| !(r.data()[i] > 0.0)) { 0.0 } else { gd[i] as f64 };
            let mdy = idx.iter().map(|&i| gm(i)).sum::<f64>() / m;
            let mdyx = idx.iter().map(|&i| gm(i) * (xd[i] as f64 - mu) * inv).sum::<f64>() / m;
            for &i in &idx {
                out[i] = g.data()[ch] as f64 * inv * (gm(i) - mdy - (xd[i] as f64 - mu) * inv * mdyx);
            }
        }
        out
    }

    /// Conv forward and every gradient, GPU against CPU, over random shapes (strides, padding, dilation, 1x1 to 7x7).
    #[test]
    fn conv_grads_match_cpu() {
        if !gpu() {
            return;
        }
        let mut r = Rng::new(5);
        let mut ran = 0;
        for case in 0..300 {
            // square kernels 1..7 (even ones too), and now and then a non-square one
            let k = pick(&mut r, &[1, 2, 3, 3, 4, 5, 6, 7]);
            let k2 = if r.below(5) == 0 { pick(&mut r, &[1, 2, 3, 5]) } else { k };
            let s = pick(&mut r, &[1, 1, 2]);
            let d = if k == 3 && k2 == 3 { pick(&mut r, &[1, 1, 2]) } else { 1 };
            let pd = pick(&mut r, &[0, k / 2, k.saturating_sub(1)]) * d;
            let pd2 = pick(&mut r, &[0, k2 / 2]) * d;
            let (n, c, m) = (pick(&mut r, &[1, 2, 4]), pick(&mut r, &[1, 3, 16, 64, 130]), pick(&mut r, &[4, 16, 64, 96]));
            let (h, w) = (pick(&mut r, &[5, 8, 14, 23]), pick(&mut r, &[6, 8, 17]));
            if h + 2 * pd < d * (k - 1) + 1 || w + 2 * pd2 < d * (k2 - 1) + 1 {
                continue;
            }
            let mut prm = ConvParams::uniform(2, s, pd, d, 1);
            prm.padding[2] = pd2;
            let x = Tensor::randn([n, c, h, w], &mut r);
            let wt = Tensor::randn([m, c, k, k2], &mut r);
            let with_bias = r.below(3) != 0;
            let b = Tensor::randn([m], &mut r);
            let (bc, bg) = (with_bias.then_some(&b), with_bias.then(|| dev(&b)));
            let want = crate::kernels::conv::conv_forward(&x, &wt, bc, &prm);
            let got = crate::kernels::conv::conv_forward(&dev(&x), &dev(&wt), bg.as_ref(), &prm);
            assert!(got.is_cuda());
            let what = format!("case {case}: n{n} {c}->{m} k{k}x{k2} s{s} p{pd},{pd2} d{d} {h}x{w} bias={with_bias}");
            assert!(rel(&got, &want) < 2e-5, "{what}: forward {:.2e}", rel(&got, &want));
            let dy = Tensor::randn(want.dims().to_vec(), &mut r);
            let gw = crate::kernels::conv::conv_backward(&x, &wt, &dy, &prm, true, true, true);
            let gg = crate::kernels::conv::conv_backward(&dev(&x), &dev(&wt), &dev(&dy), &prm, true, true, true);
            for (name, a, b) in [("dx", &gg.dx, &gw.dx), ("dw", &gg.dw, &gw.dw), ("db", &gg.db, &gw.db)] {
                let (a, b) = (a.as_ref().unwrap(), b.as_ref().unwrap());
                assert!(a.is_cuda(), "{what}: {name} not on the GPU");
                assert!(rel(a, b) < 3e-5, "{what}: {name} {:.2e}", rel(a, b));
            }
            ran += 1;
        }
        assert!(ran > 200, "only {ran} cases ran");
    }

    /// Batch norm (train and its backward, with and without a fused relu), pooling, linear, activations, against the CPU.
    #[test]
    fn layer_grads_match_cpu() {
        if !gpu() {
            return;
        }
        let mut r = Rng::new(8);
        for &(n, c, h, w) in &[(2usize, 3usize, 5usize, 7usize), (8, 64, 14, 14), (2, 16, 1, 1), (4, 32, 9, 9), (8, 4, 128, 128), (3, 5, 6, 10)] {
            let x = Tensor::randn([n, c, h, w], &mut r);
            let (g, b) = (Tensor::rand_uniform([c], 0.5, 1.5, &mut r), Tensor::randn([c], &mut r));
            for relu in [false, true] {
                let (mut rm, mut rv) = (Tensor::zeros([c]), Tensor::ones([c]));
                let (mut rm2, mut rv2) = (Tensor::zeros([c]), Tensor::ones([c]));
                let (y, st) = crate::kernels::norm::batch_norm_train(&x, Some(&g), Some(&b), 1e-5, 0.1, Some((&mut rm, &mut rv)), relu);
                let (y2, st2) = crate::kernels::norm::batch_norm_train(&dev(&x), Some(&dev(&g)), Some(&dev(&b)), 1e-5, 0.1, Some((&mut rm2, &mut rv2)), relu);
                assert!(y2.is_cuda() && rm2.is_cuda());
                assert!(rel(&y2, &y) < 2e-6, "bn fwd {n}x{c}x{h}x{w} {:.2e}", rel(&y2, &y));
                // running statistics against float64 (means near 0: the CPU's f32 sums are no reference): the GPU is
                // as close as the CPU, or within 1e-6 of the f64 values' scale
                let (fm, fv) = running_f64(&x, 0.1);
                for (cpu, gpu, f) in [(&rm, &rm2, &fm), (&rv, &rv2, &fv)] {
                    let (ec, eg) = (err_vs(cpu, f), err_vs(gpu, f));
                    assert!(eg <= ec.max(1e-6) * 1.5, "running stats {n}x{c}x{h}x{w}: gpu {eg:.2e} cpu {ec:.2e}");
                }
                let dy = Tensor::randn(x.dims().to_vec(), &mut r);
                let ro = relu.then(|| y.clone());
                let ro2 = relu.then(|| y2.clone());
                let (dx, dg, db) = crate::kernels::norm::batch_norm_backward(&x, &dy, Some(&g), &st, ro.as_ref(), true);
                let (dx2, dg2, db2) = crate::kernels::norm::batch_norm_backward(&dev(&x), &dev(&dy), Some(&dev(&g)), &st2, ro2.as_ref(), true);
                // dx has cancellation: judge both against float64 (from the CPU's saved statistics' definition)
                let refdx = bn_dx_f64(&x, &dy, &g, ro.as_ref());
                let (ec, eg) = (err64(&dx.unwrap(), &refdx), err64(&dx2.unwrap(), &refdx));
                assert!(eg <= ec.max(1e-6) * 1.5, "bn dx {n}x{c}x{h}x{w} relu={relu}: gpu {eg:.2e} cpu {ec:.2e}");
                assert!(rel(&dg2, &dg) < 1e-5 && rel(&db2, &db) < 1e-5, "bn dgamma {:.2e} dbeta {:.2e}", rel(&dg2, &dg), rel(&db2, &db));
            }
            for a in [Activation::Relu, Activation::Relu6, Activation::LeakyRelu(0.1), Activation::Sigmoid, Activation::Tanh, Activation::Gelu, Activation::Silu] {
                let y = crate::kernels::activation::activation(&x, a);
                let y2 = crate::kernels::activation::activation(&dev(&x), a);
                assert!(rel(&y2, &y) < 1e-6, "{a:?} fwd {:.2e}", rel(&y2, &y));
                let dy = Tensor::randn(x.dims().to_vec(), &mut r);
                let s = if a.backward_uses_output() { &y } else { &x };
                let d1 = crate::kernels::activation::activation_backward(a, s, &dy);
                let d2 = crate::kernels::activation::activation_backward(a, &dev(s), &dev(&dy));
                assert!(rel(&d2, &d1) < 1e-6, "{a:?} bwd {:.2e}", rel(&d2, &d1));
            }
            if h >= 3 {
                for prm in [PoolParams::uniform(2, 3, 2, 1), PoolParams::uniform(2, 2, 2, 0), PoolParams::uniform(2, 3, 1, 1)] {
                    let (y, idx) = crate::kernels::pool::max_pool_forward(&x, &prm, true);
                    let (y2, idx2) = max_pool(&dev(&x), &prm).unwrap();
                    assert_eq!(y2.data(), y.data());
                    let dy = Tensor::randn(y.dims().to_vec(), &mut r);
                    let d1 = crate::kernels::pool::max_pool_backward(x.dims(), idx.as_ref().unwrap(), &dy);
                    let d2 = max_pool_backward(x.dims(), &idx2, &dev(&dy), &prm);
                    assert_eq!(d2.data(), d1.data(), "max pool backward");
                }
            }
            let gp = crate::kernels::pool::global_avg_pool(&x);
            assert!(rel(&crate::kernels::pool::global_avg_pool(&dev(&x)), &gp) < 1e-6);
            let dg = Tensor::randn(gp.dims().to_vec(), &mut r);
            assert_eq!(crate::kernels::pool::global_avg_pool_backward(x.dims(), &dev(&dg)).data(), crate::kernels::pool::global_avg_pool_backward(x.dims(), &dg).data());
        }
        for &(rows, inf, outf) in &[(1usize, 7usize, 3usize), (8, 512, 10), (33, 100, 70), (64, 256, 256)] {
            let x = Tensor::randn([rows, inf], &mut r);
            let w = Tensor::randn([outf, inf], &mut r);
            let b = Tensor::randn([outf], &mut r);
            let y = crate::kernels::linalg::linear(&x, &w, Some(&b), crate::kernels::gemm::Act::None);
            let y2 = crate::kernels::linalg::linear(&dev(&x), &dev(&w), Some(&dev(&b)), crate::kernels::gemm::Act::None);
            assert!(y2.is_cuda() && rel(&y2, &y) < 2e-5, "linear {:.2e}", rel(&y2, &y));
            let dy = Tensor::randn([rows, outf], &mut r);
            let (a, bb, cc) = crate::kernels::linalg::linear_backward(&x, &w, &dy, true, true, true);
            let (a2, bb2, cc2) = crate::kernels::linalg::linear_backward(&dev(&x), &dev(&w), &dev(&dy), true, true, true);
            assert!(rel(&a2.unwrap(), &a.unwrap()) < 2e-5 && rel(&bb2.unwrap(), &bb.unwrap()) < 2e-5 && rel(&cc2.unwrap(), &cc.unwrap()) < 1e-6);
        }
    }

    /// The optimizers on the GPU give the CPU's values bit for bit.
    #[test]
    fn optimizers_match_cpu_exactly() {
        if !gpu() {
            return;
        }
        use crate::autograd::Var;
        use crate::nn::optim::{Adam, Optimizer, Sgd};
        let mut r = Rng::new(3);
        let init = Tensor::randn([1000], &mut r);
        let grads: Vec<Tensor> = (0..5).map(|_| Tensor::randn([1000], &mut r)).collect();
        for kind in 0..4 {
            let run = |cuda: bool| {
                let p = Var::param(if cuda { dev(&init) } else { init.clone() });
                let mut o: Box<dyn Optimizer> = match kind {
                    0 => Box::new(Sgd::new(vec![p.clone()], 0.1, 0.0, 1e-4, false)),
                    1 => Box::new(Sgd::new(vec![p.clone()], 0.1, 0.9, 1e-4, true)),
                    2 => Box::new(Adam::new(vec![p.clone()], 1e-3)),
                    _ => Box::new(Adam::adamw(vec![p.clone()], 1e-3, 0.01)),
                };
                for g in &grads {
                    p.set_grad(if cuda { dev(g) } else { g.clone() });
                    o.step();
                }
                assert_eq!(p.value().is_cuda(), cuda);
                p.value().to(Device::Cpu)
            };
            assert_eq!(run(true).data(), run(false).data(), "optimizer {kind}");
        }
    }
}
