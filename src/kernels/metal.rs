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

/// The direct conv (grouped, depthwise): one output per thread.
pub fn conv_direct(b: &mut Batch, x: &Buf, w: &Buf, bias: &Buf, res: Option<&Buf>, y: &Buf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    let r = res.unwrap_or(y);
    let n = (p.n * p.cout * p.oh * p.ow) as usize;
    run_n(b, &o.conv_direct, n, &[Arg::Buf(x, 0), Arg::Buf(w, 0), Arg::Buf(bias, 0), Arg::Buf(r, 0), Arg::Buf(y, 0), Arg::Bytes(bytes(p))]);
    Ok(())
}

#[cfg(test)]
mod probe {
    use super::*;

    /// Timing probe for the conv kernel: `VN_METAL_PROBE=1 cargo test --release --lib metal_probe -- --nocapture
    /// --ignored`. Variants of the source (string edits) on one ResNet-18 layer.
    #[test]
    #[ignore]
    fn metal_probe() {
        let g = Gpu::get().unwrap();
        let n: usize = std::env::var("PROBE_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let (c, h, w, cout) = (256usize, 14usize, 14usize, 256usize);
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
        for (name, edits) in variants.into_iter().chain(two) {
            let mut src = SRC.to_string();
            for (a, bb) in &edits {
                assert!(src.contains(a), "{name}: edit not found");
                src = src.replace(a, bb);
            }
            let lib = g.library(&src).unwrap();
            let two = true;
            let pl = lib.pipeline("conv_igemm").unwrap();
            let mut best = f64::MAX;
            for _ in 0..20 {
                let mut bt = g.batch();
                bt.dispatch(&pl, [(p.npix as usize).div_ceil(64), (p.cout as usize).div_ceil(if two { 32 } else { 64 }), 1], [128, 1, 1], &[Arg::Buf(&x, 0), Arg::Buf(&wt, 0), Arg::Buf(&b, 0), Arg::Buf(&y, 0), Arg::Buf(&y, 0), Arg::Bytes(bytes(&p))]);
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
