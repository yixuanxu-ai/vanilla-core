//! OpenCL kernels (AMD Radeon / Vega and other OpenCL GPUs): the program compiled from `opencl/ops.cl` once, its
//! kernels, a buffer pool, and the argument structs passed by value (`#[repr(C)]`, field for field as in the source).

use crate::runtime::opencl::{Arg, Cl, ClBuf, Kernel, Program, Result};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const SRC: &str = include_str!("opencl/ops.cl");

pub struct Ops {
    _prog: Program,
    pub unary: Kernel,
    pub affine: Kernel,
    pub binary_same: Kernel,
    pub binary4: Kernel,
    pub concat_part: Kernel,
    pub pad: Kernel,
    pub maxpool: Kernel,
    pub avgpool: Kernel,
    pub plane_mean: Kernel,
    pub upsample: Kernel,
    pub slice: Kernel,
    pub permute6: Kernel,
    pub softmax_rows: Kernel,
    pub conv_gemm: Kernel,
    pub conv_direct: Kernel,
    pub conv_ksum: Kernel,
}

/// The kernels, compiled on first use.
pub fn ops() -> Result<&'static Ops> {
    static O: OnceLock<std::result::Result<Ops, String>> = OnceLock::new();
    O.get_or_init(|| {
        let f = || -> Result<Ops> {
            // no fast-math options: IEEE division, no contraction beyond the fma the source writes
            let prog = Cl::get()?.program(SRC, "-cl-std=CL1.2")?;
            let k = |n: &str| prog.kernel(n);
            Ok(Ops {
                unary: k("unary")?,
                affine: k("affine")?,
                binary_same: k("binary_same")?,
                binary4: k("binary4")?,
                concat_part: k("concat_part")?,
                pad: k("pad")?,
                maxpool: k("maxpool")?,
                avgpool: k("avgpool")?,
                plane_mean: k("plane_mean")?,
                upsample: k("upsample_nn")?,
                slice: k("slice")?,
                permute6: k("permute6")?,
                softmax_rows: k("softmax_rows")?,
                conv_gemm: k("conv_gemm")?,
                conv_direct: k("conv_direct")?,
                conv_ksum: k("conv_ksum")?,
                _prog: prog,
            })
        };
        f().map_err(|e| e.0)
    })
    .as_ref()
    .map_err(|e| crate::runtime::opencl::ClError(e.clone()))
}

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

// Buffer pool by size: freed values' buffers are reused by later steps and runs. Safe on one in-order queue: a reused
// buffer's next writer is enqueued after its last reader.
fn pool() -> &'static Mutex<HashMap<usize, Vec<ClBuf>>> {
    static P: OnceLock<Mutex<HashMap<usize, Vec<ClBuf>>>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(HashMap::new()))
}

pub struct PBuf(Option<ClBuf>);

impl PBuf {
    pub fn buf(&self) -> &ClBuf {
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

pub fn take(n: usize) -> Result<PBuf> {
    if let Some(b) = pool().lock().unwrap().get_mut(&n).and_then(|v| v.pop()) {
        return Ok(PBuf(Some(b)));
    }
    Ok(PBuf(Some(Cl::get()?.alloc(n)?)))
}

pub fn empty_cache() {
    pool().lock().unwrap().clear();
}

/// One work item per element, groups of 64.
pub fn run_n(k: &Kernel, n: usize, args: &[Arg]) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    k.launch([n, 1, 1], [64, 1, 1], args)
}

/// One 64-item group per row / plane.
pub fn run_groups(k: &Kernel, groups: usize, args: &[Arg]) -> Result<()> {
    if groups == 0 {
        return Ok(());
    }
    k.launch([groups * 64, 1, 1], [64, 1, 1], args)
}

/// A dense conv's (or linear's) GPU-side weights: K-major `[k][cout]`, and the k -> offset tables by input size.
pub struct GemmW {
    pub wk: ClBuf,
    kts: Mutex<KTables>,
}

/// k -> offset tables by input (h, w).
type KTables = Vec<((usize, usize), ClBuf)>;

impl GemmW {
    /// From `[cout, k]` row-major weights.
    pub fn new(w: &[f32], cout: usize) -> Result<GemmW> {
        let k = w.len() / cout;
        let mut t = vec![0.0f32; w.len()];
        for o in 0..cout {
            for q in 0..k {
                t[q * cout + o] = w[o * k + q];
            }
        }
        Ok(GemmW { wk: Cl::get()?.upload(&t)?, kts: Mutex::new(Vec::new()) })
    }

    fn kt(&self, p: &ConvP) -> Result<std::sync::MutexGuard<'_, KTables>> {
        let key = (p.h as usize, p.w as usize);
        let mut g = self.kts.lock().unwrap();
        if !g.iter().any(|(k, _)| *k == key) {
            let t = k_table(p.c as usize, key.0, key.1, p.kh as usize, p.kw as usize, p.dy as usize, p.dx as usize);
            let f: Vec<f32> = t.iter().flat_map(|e| [f32::from_bits(e[0] as u32), f32::from_bits(e[1] as u32)]).collect();
            g.push((key, Cl::get()?.upload(&f)?));
        }
        Ok(g)
    }
}

/// How many chunks of K: enough work groups for the GPU (four per compute unit), chunks a multiple of 64 and at
/// least 128 long. Returns (chunks, chunk length).
pub fn k_split(groups: usize, k: usize, cus: usize) -> (usize, usize) {
    let want = (4 * cus).div_ceil(groups.max(1)).min(k / 128).max(1);
    let chunk = k.div_ceil(want).div_ceil(64) * 64;
    (k.div_ceil(chunk), chunk)
}

/// The dense conv (implicit GEMM), the K-split sum after it when the layer has few tiles.
pub fn conv_gemm(x: &ClBuf, w: &GemmW, bias: &ClBuf, res: Option<&ClBuf>, y: &ClBuf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    let cl = Cl::get()?;
    let r = res.unwrap_or(y);
    let (gx, gy) = ((p.npix as usize).div_ceil(64), (p.cout as usize).div_ceil(64));
    let (ks, chunk) = k_split(gx * gy, p.k as usize, cl.compute_units as usize);
    let total = (p.n * p.cout * p.oh * p.ow) as usize;
    let kts = w.kt(p)?;
    let kt = &kts.iter().find(|(k, _)| *k == (p.h as usize, p.w as usize)).unwrap().1;
    let part = if ks > 1 { Some(take(ks * total)?) } else { None };
    let pb = part.as_ref().map_or(y, |b| b.buf());
    o.conv_gemm.launch([gx * 16, gy * 16, ks], [16, 16, 1], &[Arg::Buf(x), Arg::Buf(&w.wk), Arg::Buf(bias), Arg::Buf(r), Arg::Buf(y), Arg::Bytes(bytes(p)), Arg::Buf(kt), Arg::Buf(pb), Arg::U32(chunk as u32)])?;
    if ks > 1 {
        run_n(&o.conv_ksum, total, &[Arg::Buf(pb), Arg::Buf(bias), Arg::Buf(r), Arg::Buf(y), Arg::Bytes(bytes(p)), Arg::U32(ks as u32)])?;
    }
    Ok(())
}

pub fn conv_direct(x: &ClBuf, w: &ClBuf, bias: &ClBuf, res: Option<&ClBuf>, y: &ClBuf, p: &ConvP) -> Result<()> {
    let o = ops()?;
    let r = res.unwrap_or(y);
    run_n(&o.conv_direct, (p.n * p.cout * p.oh * p.ow) as usize, &[Arg::Buf(x), Arg::Buf(w), Arg::Buf(bias), Arg::Buf(r), Arg::Buf(y), Arg::Bytes(bytes(p))])
}

/// The k -> input offset table of a conv's implicit GEMM: per k (channel * kh * kw + tap), the offset of its input
/// element from the pixel's (channel plane + ky * dy * w + kx * dx) and its tap offset (ky * dy << 16 | kx * dx).
pub fn k_table(c: usize, h: usize, w: usize, kh: usize, kw: usize, dy: usize, dx: usize) -> Vec<[i32; 2]> {
    let mut t = Vec::with_capacity(c * kh * kw);
    for ci in 0..c {
        for ky in 0..kh {
            for kx in 0..kw {
                t.push([(ci * h * w + ky * dy * w + kx * dx) as i32, ((ky * dy) << 16 | (kx * dx)) as i32]);
            }
        }
    }
    t
}

#[cfg(test)]
mod probe {
    use super::*;

    fn conv_f64(x: &[f32], wt: &[f32], c: usize, h: usize, w: usize, cout: usize, k: usize, pad: usize) -> Vec<f64> {
        let mut y = vec![0f64; cout * h * w];
        for o in 0..cout {
            for oy in 0..h {
                for ox in 0..w {
                    let mut s = 0f64;
                    for ci in 0..c {
                        for ky in 0..k {
                            for kx in 0..k {
                                let (iy, ix) = (oy as isize + ky as isize - pad as isize, ox as isize + kx as isize - pad as isize);
                                if iy >= 0 && ix >= 0 && (iy as usize) < h && (ix as usize) < w {
                                    s += x[(ci * h + iy as usize) * w + ix as usize] as f64 * wt[((o * c + ci) * k + ky) * k + kx] as f64;
                                }
                            }
                        }
                    }
                    y[(o * h + oy) * w + ox] = s;
                }
            }
        }
        y
    }

    /// The dense conv on a few layers: time and error vs float64 (`cargo test --release --lib cl_probe -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn cl_probe() {
        let cl = match Cl::get() {
            Ok(c) => c,
            Err(_) => return,
        };
        let mut rng = 1u64;
        let mut r = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for (c, cout, hw, k, n) in [(64, 64, 56, 3, 1), (128, 128, 28, 3, 1), (256, 256, 14, 3, 1), (512, 512, 7, 3, 1), (256, 256, 14, 3, 8), (512, 2048, 7, 1, 1)] {
            let pad = k / 2;
            let x: Vec<f32> = (0..n * c * hw * hw).map(|_| r()).collect();
            let wt: Vec<f32> = (0..cout * c * k * k).map(|_| r() * 0.1).collect();
            let want = conv_f64(&x, &wt, c, hw, hw, cout, k, pad);
            let xb = cl.upload(&x).unwrap();
            let gw = GemmW::new(&wt, cout).unwrap();
            let bb = cl.upload(&vec![0.0; cout]).unwrap();
            let yb = cl.alloc(n * cout * hw * hw).unwrap();
            let p = ConvP { n: n as u32, c: c as u32, h: hw as u32, w: hw as u32, cout: cout as u32, oh: hw as u32, ow: hw as u32, kh: k as u32, kw: k as u32, sy: 1, sx: 1, py: pad as u32, px: pad as u32, dy: 1, dx: 1, groups: 1, k: (c * k * k) as u32, npix: (n * hw * hw) as u32, has_res: 0, a: Act2::default() };
            let flops = 2.0 * (n * cout * hw * hw * c * k * k) as f64;
            let run = || {
                let t = std::time::Instant::now();
                conv_gemm(&xb, &gw, &bb, None, &yb, &p).unwrap();
                cl.finish().unwrap();
                t.elapsed().as_secs_f64() * 1e3
            };
            run();
            let mut v: Vec<f64> = (0..9).map(|_| run()).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let y = yb.to_vec().unwrap();
            let (mut se, mut sw) = (0f64, 0f64);
            for (a, b) in y.iter().zip(&want) {
                se += (*a as f64 - b).powi(2);
                sw += b * b;
            }
            let (gx, gy) = ((p.npix as usize).div_ceil(64), cout.div_ceil(64));
            println!("{c}->{cout} {hw}x{hw} k{k} b{n}: {:.3} ms {:.0} GFLOP/s (wall, launch included) split {:?} err {:.2e}", v[4], flops / v[4] / 1e6, k_split(gx * gy, p.k as usize, cl.compute_units as usize), (se / sw).sqrt());
        }
    }
}

#[cfg(test)]
mod calib {
    use super::*;

    /// Peak FMA rate, local-memory and global-memory bandwidth (`cargo test --release --lib cl_calibrate -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn cl_calibrate() {
        let cl = match Cl::get() {
            Ok(c) => c,
            Err(_) => return,
        };
        let src = r#"
__kernel void fma_peak(__global float* y, float a, float b) {
    float x0 = get_global_id(0), x1 = x0 + 1, x2 = x0 + 2, x3 = x0 + 3, x4 = x0 + 4, x5 = x0 + 5, x6 = x0 + 6, x7 = x0 + 7;
    for (int i = 0; i < 1024; i++) {
        x0 = fma(x0, a, b); x1 = fma(x1, a, b); x2 = fma(x2, a, b); x3 = fma(x3, a, b);
        x4 = fma(x4, a, b); x5 = fma(x5, a, b); x6 = fma(x6, a, b); x7 = fma(x7, a, b);
    }
    y[get_global_id(0)] = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
}
__kernel void lds_bw(__global float* y) {
    __local float4 sh[256];
    uint l = get_local_id(0);
    sh[l] = (float4)(l);
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 s = 0;
    for (int i = 0; i < 1024; i++) s += sh[(l + i) & 255];
    y[get_global_id(0)] = s.x + s.y + s.z + s.w;
}
__kernel void lds_bw1(__global float* y) {
    __local float sh[1024];
    uint l = get_local_id(0);
    for (int q = 0; q < 4; q++) sh[l + 256 * q] = l;
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0;
    for (int i = 0; i < 1024; i++) s += sh[(l + i) & 1023];
    y[get_global_id(0)] = s;
}
__kernel void copy4(__global const float4* x, __global float4* y) { y[get_global_id(0)] = x[get_global_id(0)] * 2.0f; }
"#;
        let prog = cl.program(src, "").unwrap();
        let time = |k: &Kernel, g: usize, l: usize, args: &[Arg]| {
            k.launch_timed([g, 1, 1], [l, 1, 1], args).unwrap();
            let mut v: Vec<f64> = (0..5).map(|_| k.launch_timed([g, 1, 1], [l, 1, 1], args).unwrap()).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[2]
        };
        let n = 1 << 20;
        let y = cl.alloc(n).unwrap();
        let k = prog.kernel("fma_peak").unwrap();
        let ms = time(&k, n / 4, 256, &[Arg::Buf(&y), Arg::F32(0.999), Arg::F32(0.001)]);
        println!("fma: {:.0} GFLOP/s", (n / 4) as f64 * 8.0 * 1024.0 * 2.0 / ms / 1e6);
        let k = prog.kernel("lds_bw").unwrap();
        let ms = time(&k, n / 4, 256, &[Arg::Buf(&y)]);
        println!("local float4 reads: {:.0} GB/s", (n / 4) as f64 * 1024.0 * 16.0 / ms / 1e6);
        let k = prog.kernel("lds_bw1").unwrap();
        let ms = time(&k, n / 4, 256, &[Arg::Buf(&y)]);
        println!("local float reads: {:.0} GB/s", (n / 4) as f64 * 1024.0 * 4.0 / ms / 1e6);
        let m = 1 << 24;
        let a = cl.alloc(m).unwrap();
        let b = cl.alloc(m).unwrap();
        let k = prog.kernel("copy4").unwrap();
        let ms = time(&k, m / 4, 256, &[Arg::Buf(&a), Arg::Buf(&b)]);
        println!("global copy: {:.1} GB/s", m as f64 * 8.0 / ms / 1e6);
    }
}
