//! Metal kernels (Apple GPU): the library compiled from `metal/ops.metal` once, its pipelines, a buffer pool, and the
//! argument structs shared with the shaders (`#[repr(C)]`, field for field as in the source).

use crate::runtime::metal::{Arg, Batch, Buf, Gpu, Library, Pipeline, Result};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const SRC: &str = include_str!("metal/ops.metal");

pub struct Ops {
    _lib: Library,
    pub unary: Pipeline,
    pub affine: Pipeline,
    pub binary_same: Pipeline,
    pub binary4: Pipeline,
    pub concat_part: Pipeline,
    pub pad: Pipeline,
    pub maxpool: Pipeline,
    pub avgpool: Pipeline,
    pub plane_mean: Pipeline,
    pub upsample: Pipeline,
    pub slice: Pipeline,
    pub permute6: Pipeline,
    pub softmax_rows: Pipeline,
    pub conv_igemm: Pipeline,
    pub wino_in: Pipeline,
    pub wino_out: Pipeline,
    pub gemm_b: Pipeline,
    pub linear_small: Pipeline,
    pub conv_direct: Pipeline,
}

/// The kernels, compiled on first use.
pub fn ops() -> Result<&'static Ops> {
    static O: OnceLock<std::result::Result<Ops, String>> = OnceLock::new();
    O.get_or_init(|| {
        let f = || -> Result<Ops> {
            let lib = Gpu::get()?.library(SRC)?;
            let p = |n: &str| lib.pipeline(n);
            Ok(Ops {
                unary: p("unary")?,
                affine: p("affine")?,
                binary_same: p("binary_same")?,
                binary4: p("binary4")?,
                concat_part: p("concat_part")?,
                pad: p("pad")?,
                maxpool: p("maxpool")?,
                avgpool: p("avgpool")?,
                plane_mean: p("plane_mean")?,
                upsample: p("upsample")?,
                slice: p("slice")?,
                permute6: p("permute6")?,
                softmax_rows: p("softmax_rows")?,
                conv_igemm: p("conv_igemm")?,
                wino_in: p("wino_in")?,
                wino_out: p("wino_out")?,
                gemm_b: p("gemm_b")?,
                linear_small: p("linear_small")?,
                conv_direct: p("conv_direct")?,
                _lib: lib,
            })
        };
        f().map_err(|e| e.0)
    })
    .as_ref()
    .map_err(|e| crate::runtime::metal::MetalError(e.clone()))
}

/// `struct Act2` of the shaders: two activations, applied in order.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Act2 {
    pub c1: u32,
    pub a1: f32,
    pub b1: f32,
    pub c2: u32,
    pub a2: f32,
    pub b2: f32,
}

/// `struct Conv` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ConvP {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub cout: u32,
    pub oh: u32,
    pub ow: u32,
    pub kh: u32,
    pub kw: u32,
    pub sy: u32,
    pub sx: u32,
    pub py: u32,
    pub px: u32,
    pub dy: u32,
    pub dx: u32,
    pub groups: u32,
    pub k: u32,
    pub npix: u32,
    pub has_res: u32,
    pub a: Act2,
}

/// `struct Pool` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PoolP {
    pub n: u32,
    pub h: u32,
    pub w: u32,
    pub oh: u32,
    pub ow: u32,
    pub kh: u32,
    pub kw: u32,
    pub sy: u32,
    pub sx: u32,
    pub py: u32,
    pub px: u32,
    pub count_pad: u32,
}

/// `struct Bin4` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Bin4 {
    pub op: u32,
    pub n: u32,
    pub d1: u32,
    pub d2: u32,
    pub d3: u32,
    pub sa: [u32; 4],
    pub sb: [u32; 4],
}

/// `struct Perm` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PermP {
    pub n: u32,
    pub d: [u32; 6],
    pub s: [u32; 6],
}

pub fn bytes<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: plain #[repr(C)] structs of u32 / f32
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

// ---------------------------------------------------------------------------------------------------------------------
// Buffer pool: buffers are kept by size and reused (allocating a Metal buffer per value per run costs more than many
// small kernels). Reuse inside one command buffer is safe: Metal's hazard tracking orders the dispatches that touch the
// same buffer.
// ---------------------------------------------------------------------------------------------------------------------

fn pool() -> &'static Mutex<HashMap<usize, Vec<Buf>>> {
    static P: OnceLock<Mutex<HashMap<usize, Vec<Buf>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A pooled buffer: back to the pool when dropped.
pub struct PBuf(Option<Buf>);

impl PBuf {
    pub fn buf(&self) -> &Buf {
        self.0.as_ref().unwrap()
    }
}

impl Drop for PBuf {
    fn drop(&mut self) {
        if let Some(b) = self.0.take() {
            pool().lock().unwrap().entry(b.n).or_default().push(b);
        }
    }
}

/// A buffer of `n` floats, from the pool when one of that size is free.
pub fn take(n: usize) -> Result<PBuf> {
    if let Some(b) = pool().lock().unwrap().get_mut(&n).and_then(|v| v.pop()) {
        return Ok(PBuf(Some(b)));
    }
    Ok(PBuf(Some(Gpu::get()?.alloc(n)?)))
}

/// Free the pooled buffers.
pub fn empty_cache() {
    pool().lock().unwrap().clear();
}

/// One thread per item.
pub fn run_n(b: &mut Batch, p: &Pipeline, n: usize, args: &[Arg]) {
    if n > 0 {
        b.dispatch_n(p, n, args);
    }
}

/// One SIMD group (32 threads) per item, 8 per threadgroup.
pub fn run_simd(b: &mut Batch, p: &Pipeline, items: usize, args: &[Arg]) {
    if items > 0 {
        b.dispatch(p, [items.div_ceil(8), 1, 1], [256, 1, 1], args);
    }
}

/// The dense conv (implicit GEMM, 32 x 64 tiles of 128 threads).
pub fn conv_igemm(b: &mut Batch, x: &Buf, w: &Buf, bias: &Buf, res: Option<&Buf>, y: &Buf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    let r = res.unwrap_or(y);
    b.dispatch(&o.conv_igemm, [(p.npix as usize).div_ceil(64), (p.cout as usize).div_ceil(32), 1], [128, 1, 1], &[Arg::Buf(x, 0), Arg::Buf(w, 0), Arg::Buf(bias, 0), Arg::Buf(r, 0), Arg::Buf(y, 0), Arg::Bytes(bytes(p))]);
    Ok(())
}

/// `struct Wino` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct WinoP {
    pub n: u32,
    pub c: u32,
    pub h: u32,
    pub w: u32,
    pub oh: u32,
    pub ow: u32,
    pub th: u32,
    pub tw: u32,
    pub t: u32,
    pub pad: u32,
    pub cout: u32,
}

/// `struct Gemm` of the shaders.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct GemmP {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}

/// Does the Winograd F(2x2, 3x3) path take this conv? 3x3, stride 1, no dilation, one group, the same padding (0 or
/// 1) on both axes, and channels enough for its GEMMs.
pub fn wino_fits(p: &ConvP) -> bool {
    p.kh == 3 && p.kw == 3 && p.sy == 1 && p.sx == 1 && p.dy == 1 && p.dx == 1 && p.groups == 1 && p.py == p.px && p.py <= 1 && p.c >= 16 && p.cout >= 16
}

/// Is Winograd faster than the GEMM here? Measured on an Apple M2 (ResNet-18 layers, batch 1 and 8): with 128+ input
/// channels it wins from 50k tiles x channels (1.4-1.7x; below, 0.7-1x); with fewer channels its 16 short GEMMs (K =
/// cin) lose to the transforms' memory traffic past ~1k tiles (64ch 56x56: 1.67x at batch 1, 0.87x at batch 8). A fixed
/// rule, not timing at run time, so a model's results do not depend on the machine's load.
pub fn wino_uses(p: &ConvP) -> bool {
    let t = p.n as usize * (p.oh as usize).div_ceil(2) * (p.ow as usize).div_ceil(2);
    wino_fits(p) && if p.c >= 128 { t * p.c as usize >= 50_000 } else { (256..=1024).contains(&t) }
}

/// U[e] = (G g G^T)[e] of every filter, `[16][cout][cin]`, computed in float64 and rounded once.
pub fn wino_filters(w: &[f32], cout: usize, cin: usize) -> Vec<f32> {
    let g = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0f64]];
    let mut u = vec![0f32; 16 * cout * cin];
    for o in 0..cout {
        for ci in 0..cin {
            let f = &w[(o * cin + ci) * 9..(o * cin + ci) * 9 + 9];
            for a in 0..4 {
                for b in 0..4 {
                    let mut s = 0f64;
                    for i in 0..3 {
                        for j in 0..3 {
                            s += g[a][i] * f[i * 3 + j] as f64 * g[b][j];
                        }
                    }
                    u[((a * 4 + b) * cout + o) * cin + ci] = s as f32;
                }
            }
        }
    }
    u
}

/// The 3x3 stride-1 conv by Winograd F(2x2, 3x3): `u` from [`wino_filters`].
pub fn conv_wino(b: &mut Batch, x: &Buf, u: &Buf, bias: &Buf, res: Option<&Buf>, y: &Buf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    let r = res.unwrap_or(y);
    let (th, tw) = ((p.oh as usize).div_ceil(2), (p.ow as usize).div_ceil(2));
    let t = p.n as usize * th * tw;
    let q = WinoP { n: p.n, c: p.c, h: p.h, w: p.w, oh: p.oh, ow: p.ow, th: th as u32, tw: tw as u32, t: t as u32, pad: p.py, cout: p.cout };
    // scratch from the pool: handed back when this returns, reused by later dispatches of the same serial encoder
    let v = take(16 * p.c as usize * t)?;
    let m = take(16 * p.cout as usize * t)?;
    run_n(b, &o.wino_in, p.c as usize * t, &[Arg::Buf(x, 0), Arg::Buf(v.buf(), 0), Arg::Bytes(bytes(&q))]);
    let g = GemmP { m: p.cout, n: t as u32, k: p.c };
    b.dispatch(&o.gemm_b, [t.div_ceil(64), (p.cout as usize).div_ceil(32), 16], [128, 1, 1], &[Arg::Buf(u, 0), Arg::Buf(v.buf(), 0), Arg::Buf(m.buf(), 0), Arg::Bytes(bytes(&g))]);
    run_n(b, &o.wino_out, p.cout as usize * t, &[Arg::Buf(m.buf(), 0), Arg::Buf(bias, 0), Arg::Buf(r, 0), Arg::Buf(y, 0), Arg::Bytes(bytes(&q)), Arg::Bytes(bytes(p))]);
    Ok(())
}

/// A linear layer of up to 8 rows (`p.n` rows, `p.c` in, `p.cout` out; no residual): one SIMD group per output.
pub fn linear_small(b: &mut Batch, x: &Buf, w: &Buf, bias: &Buf, y: &Buf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    assert!(p.n <= 8 && p.has_res == 0);
    b.dispatch(&o.linear_small, [(p.cout as usize).div_ceil(8), 1, 1], [256, 1, 1], &[Arg::Buf(x, 0), Arg::Buf(w, 0), Arg::Buf(bias, 0), Arg::Buf(y, 0), Arg::Bytes(bytes(p))]);
    Ok(())
}

/// The direct conv (grouped, depthwise): one output per thread.
pub fn conv_direct(b: &mut Batch, x: &Buf, w: &Buf, bias: &Buf, res: Option<&Buf>, y: &Buf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    let r = res.unwrap_or(y);
    let n = (p.n * p.cout * p.oh * p.ow) as usize;
    run_n(b, &o.conv_direct, n, &[Arg::Buf(x, 0), Arg::Buf(w, 0), Arg::Buf(bias, 0), Arg::Buf(r, 0), Arg::Buf(y, 0), Arg::Bytes(bytes(p))]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Winograd F(2x2, 3x3) against float64, by the CPU Winograd test's rule: max error over the output scale within
    /// 1.5x the CPU plain conv path's (floor 1e-6). Sizes odd and even, padding 0 and 1, cin 16-256. The RMS errors of
    /// Winograd and of the GPU GEMM (two-level sum, the more accurate) are printed for the record.
    #[test]
    fn wino_matches_float64() {
        if !Gpu::available() {
            eprintln!("no Metal device: skipped");
            return;
        }
        let g = Gpu::get().unwrap();
        let mut rng = crate::tensor::rng::Rng::new(7);
        for &(n, c, cout, h, w, pad) in &[(1, 16, 16, 9, 7, 1), (2, 64, 48, 17, 20, 0), (3, 130, 70, 13, 13, 1), (1, 256, 64, 8, 8, 1)] {
            let (oh, ow) = (h + 2 * pad - 2, w + 2 * pad - 2);
            let xh: Vec<f32> = crate::tensor::Tensor::randn([n * c * h * w], &mut rng).data().to_vec();
            let wh: Vec<f32> = crate::tensor::Tensor::randn([cout * c * 9], &mut rng).data().iter().map(|v| v / (c as f32 * 9.0).sqrt()).collect();
            let bh: Vec<f32> = crate::tensor::Tensor::randn([cout], &mut rng).data().to_vec();
            let mut want = vec![0f64; n * cout * oh * ow];
            for im in 0..n {
                for o in 0..cout {
                    for yy in 0..oh {
                        for xx in 0..ow {
                            let mut a = bh[o] as f64;
                            for ci in 0..c {
                                for ky in 0..3 {
                                    for kx in 0..3 {
                                        let (iy, ix) = (yy as isize + ky as isize - pad as isize, xx as isize + kx as isize - pad as isize);
                                        if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < w {
                                            a += xh[((im * c + ci) * h + iy as usize) * w + ix as usize] as f64 * wh[((o * c + ci) * 3 + ky) * 3 + kx] as f64;
                                        }
                                    }
                                }
                            }
                            want[((im * cout + o) * oh + yy) * ow + xx] = a;
                        }
                    }
                }
            }
            let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
            let emax = |got: &[f32]| got.iter().zip(&want).map(|(&g, &f)| (g as f64 - f).abs()).fold(0.0, f64::max) / scale;
            let plain = crate::kernels::conv::conv_forward(&crate::tensor::Tensor::from_vec(xh.clone(), [n, c, h, w]), &crate::tensor::Tensor::from_vec(wh.clone(), [cout, c, 3, 3]), Some(&crate::tensor::Tensor::from_vec(bh.clone(), [cout])), &crate::kernels::conv::ConvParams::uniform(2, 1, pad, 1, 1));
            let ep = emax(plain.data());
            let err = |got: &[f32]| (got.iter().zip(&want).map(|(&a, &f)| (a as f64 - f).powi(2)).sum::<f64>() / want.len() as f64).sqrt() / rms;
            let x = g.upload(&xh).unwrap();
            let wt = g.upload(&wh).unwrap();
            let bias = g.upload(&bh).unwrap();
            let u = g.upload(&wino_filters(&wh, cout, c)).unwrap();
            let p = ConvP { n: n as u32, c: c as u32, h: h as u32, w: w as u32, cout: cout as u32, oh: oh as u32, ow: ow as u32, kh: 3, kw: 3, sy: 1, sx: 1, py: pad as u32, px: pad as u32, dy: 1, dx: 1, groups: 1, k: (c * 9) as u32, npix: (n * oh * ow) as u32, ..Default::default() };
            assert!(wino_fits(&p));
            let yw = g.alloc(want.len()).unwrap();
            let yd = g.alloc(want.len()).unwrap();
            let mut b = g.batch();
            conv_wino(&mut b, &x, &u, &bias, None, &yw, &p).unwrap();
            conv_igemm(&mut b, &x, &wt, &bias, None, &yd, &p).unwrap();
            b.run().unwrap();
            let (ew, ed, em) = (err(yw.as_slice()), err(yd.as_slice()), emax(yw.as_slice()));
            eprintln!("n{n} {c}->{cout} {h}x{w} p{pad}: winograd max {em:.2e} (cpu plain {ep:.2e}); rms winograd {ew:.2e}, gpu gemm {ed:.2e}");
            assert!(em <= ep.max(1e-6) * 1.5, "n{n} {c}->{cout} {h}x{w} p{pad}: winograd {em:.2e} vs cpu plain {ep:.2e}");
        }
    }
}

#[cfg(test)]
mod probe {
    use super::*;

    /// Timing probe for the conv kernel: `VN_METAL_PROBE=1 cargo test --release --lib metal_probe -- --nocapture
    /// --ignored`. Variants of the source (string edits) on one ResNet-18 layer.
    #[test]
    #[ignore]
    fn metal_probe() {
        for (pc, phw, pn) in [(64, 56, 1), (64, 56, 8), (128, 28, 1), (128, 28, 8), (256, 14, 1), (256, 14, 8), (512, 7, 1), (512, 7, 8)] {
            eprintln!("layer c{pc} {phw}x{phw} b{pn}");
            probe_layer(pc, phw, pn);
        }
    }

    fn probe_layer(c: usize, hw: usize, n: usize) {
        let g = Gpu::get().unwrap();
        let (h, w, cout) = (hw, hw, c);
        let mut rng = crate::tensor::rng::Rng::new(1);
        let xh: Vec<f32> = crate::tensor::Tensor::randn([n * c * h * w], &mut rng).data().iter().map(|v| v.abs()).collect();
        let wh: Vec<f32> = crate::tensor::Tensor::randn([cout * c * 9], &mut rng).data().iter().map(|v| v / (c as f32 * 9.0).sqrt()).collect();
        let x = g.upload(&xh).unwrap();
        let wt = g.upload(&wh).unwrap();
        let b = g.upload(&vec![0.0; cout]).unwrap();
        // float64 reference of image 0
        let mut want = vec![0f64; cout * h * w];
        for o in 0..cout {
            for yy in 0..h {
                for xx in 0..w {
                    let mut a = 0f64;
                    for ci in 0..c {
                        for ky in 0..3 {
                            for kx in 0..3 {
                                let (iy, ix) = (yy as isize + ky as isize - 1, xx as isize + kx as isize - 1);
                                if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < w {
                                    a += xh[(ci * h + iy as usize) * w + ix as usize] as f64 * wh[((o * c + ci) * 3 + ky) * 3 + kx] as f64;
                                }
                            }
                        }
                    }
                    want[(o * h + yy) * w + xx] = a;
                }
            }
        }
        let rms_w = (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
        // the CPU's own error on the same layer (plain path), for scale
        let cpu = crate::kernels::conv::conv_forward(&crate::tensor::Tensor::from_vec(xh[..c * h * w].to_vec(), [1, c, h, w]), &crate::tensor::Tensor::from_vec(wh.clone(), [cout, c, 3, 3]), None, &crate::kernels::conv::ConvParams::uniform(2, 1, 1, 1, 1));
        let err = |got: &[f32]| (got.iter().zip(&want).map(|(&a, &f)| (a as f64 - f).powi(2)).sum::<f64>() / want.len() as f64).sqrt() / rms_w;
        eprintln!("cpu plain path rms err {:.3e}", err(cpu.data()));
        let y = g.alloc(n * cout * h * w).unwrap();
        let p = ConvP { n: n as u32, c: c as u32, h: h as u32, w: w as u32, cout: cout as u32, oh: h as u32, ow: w as u32, kh: 3, kw: 3, sy: 1, sx: 1, py: 1, px: 1, dy: 1, dx: 1, groups: 1, k: (c * 9) as u32, npix: (n * h * w) as u32, ..Default::default() };
        let variants: Vec<(&str, Vec<(&str, &str)>)> = vec![("conv_igemm", vec![])];
        let two: Vec<(&str, Vec<(&str, &str)>)> = vec![];
        let ub = g.upload(&wino_filters(&wh, cout, c)).unwrap();
        let mut best = f64::MAX;
        for _ in 0..20 {
            y.write(&vec![f32::NAN; n * cout * h * w]);
            let mut bt = g.batch();
            conv_wino(&mut bt, &x, &ub, &b, None, &y, &p).unwrap();
            best = best.min(bt.run_timed().unwrap());
        }
        eprintln!("{:12}: {best:.3} ms ({:.0} GFLOP/s direct-equivalent), rms err {:.3e}", "winograd", 2.0 * (cout * c * 9 * h * w * n) as f64 / best / 1e6, err(&y.as_slice()[..cout * h * w]));
        for (name, edits) in variants.into_iter().chain(two) {
            let mut src = SRC.to_string();
            for (a, bb) in &edits {
                assert!(src.contains(a), "{name}: edit not found");
                src = src.replace(a, bb);
            }
            let lib = g.library(&src).unwrap();
            let pl = lib.pipeline(name).unwrap();
            let mut best = f64::MAX;
            for _ in 0..20 {
                y.write(&vec![f32::NAN; n * cout * h * w]);
                let mut bt = g.batch();
                bt.dispatch(&pl, [(p.npix as usize).div_ceil(64), (p.cout as usize).div_ceil(32), 1], [128, 1, 1], &[Arg::Buf(&x, 0), Arg::Buf(&wt, 0), Arg::Buf(&b, 0), Arg::Buf(&y, 0), Arg::Buf(&y, 0), Arg::Bytes(bytes(&p))]);
                best = best.min(bt.run_timed().unwrap());
            }
            let gf = 2.0 * (cout * c * 9 * h * w * n) as f64 / best / 1e6;
            let e = err(&y.as_slice()[..cout * h * w]);
            eprintln!("{name:12}: {best:.3} ms ({gf:.0} GFLOP/s), max threads {} simd {}, rms err {e:.3e}", pl.max_threads, pl.simd);
        }
    }
}

#[cfg(test)]
mod calib {
    use super::*;

    #[test]
    #[ignore]
    fn metal_calibrate() {
        let g = Gpu::get().unwrap();
        let src = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void fma_chain(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float a0 = i, a1 = i + 1, a2 = i + 2, a3 = i + 3, a4 = i + 4, a5 = i + 5, a6 = i + 6, a7 = i + 7;
    for (int k = 0; k < 1024; k++) {
        a0 = fma(a0, 0.999f, 0.001f); a1 = fma(a1, 0.999f, 0.001f); a2 = fma(a2, 0.999f, 0.001f); a3 = fma(a3, 0.999f, 0.001f);
        a4 = fma(a4, 0.999f, 0.001f); a5 = fma(a5, 0.999f, 0.001f); a6 = fma(a6, 0.999f, 0.001f); a7 = fma(a7, 0.999f, 0.001f);
    }
    y[i] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
kernel void mma_chain(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 a = make_filled_simdgroup_matrix<float, 8, 8>(0.01f);
    simdgroup_float8x8 b = make_filled_simdgroup_matrix<float, 8, 8>(0.02f);
    simdgroup_float8x8 c[8];
    for (int j = 0; j < 8; j++) c[j] = make_filled_simdgroup_matrix<float, 8, 8>(float(i));
    for (int k = 0; k < 256; k++) {
        _Pragma("unroll") for (int j = 0; j < 8; j++) simdgroup_multiply_accumulate(c[j], a, b, c[j]);
    }
    float s = 0;
    for (int j = 0; j < 8; j++) s += c[j].thread_elements()[0];
    y[i] = s;
}
"#;
        let lib = g.library(src).unwrap();
        let y = g.alloc(1 << 22).unwrap();
        for (name, threads, flops_per) in [("fma_chain", 1usize << 20, 2.0 * 8.0 * 1024.0), ("mma_chain", 1 << 18, 2.0 * 512.0 * 8.0 * 256.0 / 32.0)] {
            let p = lib.pipeline(name).unwrap();
            let mut best = f64::MAX;
            for _ in 0..10 {
                let mut b = g.batch();
                b.dispatch(&p, [threads / 256, 1, 1], [256, 1, 1], &[Arg::Buf(&y, 0)]);
                best = best.min(b.run_timed().unwrap());
            }
            eprintln!("{name}: {best:.3} ms, {:.0} GFLOP/s", flops_per * threads as f64 / best / 1e6);
        }
    }
}
