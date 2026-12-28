//! Pooling (1-d/2-d/3-d max & average, global average), forward and backward.
//! Semantics match PyTorch (`-inf` padding for max, `ceil_mode`, `count_include_pad`).

use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolParams {
    pub kernel: [usize; 3],
    pub stride: [usize; 3],
    pub padding: [usize; 3],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

impl PoolParams {
    pub fn uniform(nd: usize, kernel: usize, stride: usize, padding: usize) -> PoolParams {
        let mut p = PoolParams { kernel: [1; 3], stride: [1; 3], padding: [0; 3], ceil_mode: false, count_include_pad: true };
        for i in 3 - nd..3 {
            p.kernel[i] = kernel;
            p.stride[i] = stride;
            p.padding[i] = padding;
        }
        p
    }
}

fn pool_out(inp: usize, k: usize, s: usize, p: usize, ceil: bool) -> usize {
    assert!(p * 2 <= k, "padding must be at most half the kernel size");
    let num = inp + 2 * p - k;
    let mut o = if ceil { num.div_ceil(s) } else { num / s } + 1;
    if ceil && (o - 1) * s >= inp + p {
        o -= 1;
    }
    o
}

#[derive(Clone, Copy, Debug)]
struct PoolGeom {
    nc: usize,
    sp: [usize; 3],
    o: [usize; 3],
    nd: usize,
}

fn geom(x: &[usize], p: &PoolParams) -> PoolGeom {
    let nd = x.len() - 2;
    assert!((1..=3).contains(&nd));
    let mut sp = [1usize; 3];
    for i in 0..nd {
        sp[3 - nd + i] = x[2 + i];
    }
    let mut o = [1usize; 3];
    for i in 0..3 {
        o[i] = pool_out(sp[i], p.kernel[i], p.stride[i], p.padding[i], p.ceil_mode);
    }
    PoolGeom { nc: x[0] * x[1], sp, o, nd }
}

/// Output dims of a pooling of an input with dims `x`.
pub fn pool_out_dims(x: &[usize], p: &PoolParams) -> Vec<usize> {
    out_dims(x, &geom(x, p))
}

fn out_dims(x: &[usize], g: &PoolGeom) -> Vec<usize> {
    let mut d = vec![x[0], x[1]];
    d.extend_from_slice(&g.o[3 - g.nd..]);
    d
}

/// Window `[start, end)` along an axis, clipped to the input.
#[inline(always)]
fn window(o: usize, k: usize, s: usize, p: usize, n: usize) -> (usize, usize) {
    let st = (o * s) as isize - p as isize;
    let en = (st + k as isize).min(n as isize);
    (st.max(0) as usize, en.max(0) as usize)
}

/// `max` that propagates NaN like PyTorch (keeps `a` on ties).
#[inline(always)]
fn nan_max(a: f32, b: f32) -> f32 {
    if b > a || b.is_nan() {
        b
    } else {
        a
    }
}

crate::multiversion! {
    fn max_into(acc: &mut [f32], row: &[f32]) {
        for (a, &v) in acc.iter_mut().zip(row) {
            *a = nan_max(*a, v);
        }
    }
}

crate::multiversion! {
    /// Horizontal pass: `out[ox] = max(tmp[window(ox)])` along one row.
    fn max_pool_row(tmp: &[f32], out: &mut [f32], k: usize, s: usize, p: usize) {
        let w = tmp.len();
        let n = out.len();
        // Interior outputs (window fully inside): ox*s >= p and ox*s - p + k <= w.
        let lo = p.div_ceil(s).min(n);
        let hi = if w + p >= k { ((w + p - k) / s + 1).clamp(lo, n) } else { lo };
        for ox in (0..lo).chain(hi..n) {
            let (x0, x1) = window(ox, k, s, p, w);
            let mut m = f32::NEG_INFINITY;
            for &v in &tmp[x0..x1] {
                m = nan_max(m, v);
            }
            out[ox] = m;
        }
        if hi > lo {
            let base = lo * s - p;
            let o = &mut out[lo..hi];
            o.fill(f32::NEG_INFINITY);
            for j in 0..k {
                let t = &tmp[base + j..];
                for (i, v) in o.iter_mut().enumerate() {
                    *v = nan_max(*v, t[i * s]);
                }
            }
        }
    }
}

/// Max pooling without argmax (inference): separable, so take the max over the window's rows
/// first (contiguous, vectorised), then along x.
fn max_pool_fast(x: &Tensor, p: &PoolParams, g: &PoolGeom, y: &mut Tensor) {
    let ip = g.sp[0] * g.sp[1] * g.sp[2];
    let op = g.o[0] * g.o[1] * g.o[2];
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    let w = g.sp[2];
    parallel_for(g.nc, |pl| {
        let inp = &xd[pl * ip..(pl + 1) * ip];
        // SAFETY: each task owns one output plane.
        let out = unsafe { std::slice::from_raw_parts_mut(yp.get().add(pl * op), op) };
        let mut tmp = vec![f32::NEG_INFINITY; w];
        let mut oi = 0;
        for oz in 0..g.o[0] {
            let (z0, z1) = window(oz, p.kernel[0], p.stride[0], p.padding[0], g.sp[0]);
            for oy in 0..g.o[1] {
                let (y0, y1) = window(oy, p.kernel[1], p.stride[1], p.padding[1], g.sp[1]);
                tmp.fill(f32::NEG_INFINITY);
                for z in z0..z1 {
                    for yy in y0..y1 {
                        let r = (z * g.sp[1] + yy) * w;
                        max_into(&mut tmp, &inp[r..r + w]);
                    }
                }
                max_pool_row(&tmp, &mut out[oi..oi + g.o[2]], p.kernel[2], p.stride[2], p.padding[2]);
                oi += g.o[2];
            }
        }
    });
}

/// Max pooling. Returns the output and (if `with_indices`) the in-plane argmax of every output.
pub fn max_pool_forward(x: &Tensor, p: &PoolParams, with_indices: bool) -> (Tensor, Option<Vec<u32>>) {
    if !with_indices {
        if let Some((y, _)) = crate::kernels::cuda_train::max_pool(x, p) {
            return (y, None);
        }
    }
    let g = geom(x.dims(), p);
    let mut y = Tensor::empty(out_dims(x.dims(), &g));
    if !with_indices {
        max_pool_fast(x, p, &g, &mut y);
        return (y, None);
    }
    let ip = g.sp[0] * g.sp[1] * g.sp[2];
    let op = g.o[0] * g.o[1] * g.o[2];
    assert!(ip <= u32::MAX as usize);
    let mut idx = if with_indices { vec![0u32; g.nc * op] } else { Vec::new() };
    let ix = SyncPtr(idx.as_mut_ptr());
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    parallel_for(g.nc, |pl| {
        let inp = &xd[pl * ip..(pl + 1) * ip];
        let out = unsafe { std::slice::from_raw_parts_mut(yp.get().add(pl * op), op) };
        let mut oi = 0;
        for oz in 0..g.o[0] {
            let (z0, z1) = window(oz, p.kernel[0], p.stride[0], p.padding[0], g.sp[0]);
            for oy in 0..g.o[1] {
                let (y0, y1) = window(oy, p.kernel[1], p.stride[1], p.padding[1], g.sp[1]);
                for ox in 0..g.o[2] {
                    let (x0, x1) = window(ox, p.kernel[2], p.stride[2], p.padding[2], g.sp[2]);
                    let mut m = f32::NEG_INFINITY;
                    let mut mi = (z0 * g.sp[1] + y0) * g.sp[2] + x0;
                    for z in z0..z1 {
                        for yy in y0..y1 {
                            let row = (z * g.sp[1] + yy) * g.sp[2];
                            for xx in x0..x1 {
                                let v = inp[row + xx];
                                if v > m || v.is_nan() {
                                    m = v;
                                    mi = row + xx;
                                    if v.is_nan() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    out[oi] = m;
                    if with_indices {
                        unsafe { *ix.get().add(pl * op + oi) = mi as u32 };
                    }
                    oi += 1;
                }
            }
        }
    });
    (y, with_indices.then_some(idx))
}

pub fn max_pool_backward(x_dims: &[usize], indices: &[u32], dy: &Tensor) -> Tensor {
    let mut dx = Tensor::zeros(x_dims);
    let nc = x_dims[0] * x_dims[1];
    let ip = dx.numel() / nc.max(1);
    let op = dy.numel() / nc.max(1);
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    let g = dy.data();
    parallel_for(nc, |pl| {
        let d = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(pl * ip), ip) };
        for o in 0..op {
            d[indices[pl * op + o] as usize] += g[pl * op + o];
        }
    });
    dx
}

/// Divisor for average pooling at one output position.
#[inline(always)]
fn avg_div(p: &PoolParams, g: &PoolGeom, o: [usize; 3]) -> f32 {
    let mut cnt = 1usize;
    for i in 0..3 {
        let st = (o[i] * p.stride[i]) as isize - p.padding[i] as isize;
        if p.count_include_pad {
            let en = (st + p.kernel[i] as isize).min((g.sp[i] + p.padding[i]) as isize);
            cnt *= (en - st) as usize;
        } else {
            let (a, b) = window(o[i], p.kernel[i], p.stride[i], p.padding[i], g.sp[i]);
            cnt *= b - a;
        }
    }
    1.0 / cnt.max(1) as f32
}

pub fn avg_pool_forward(x: &Tensor, p: &PoolParams) -> Tensor {
    let g = geom(x.dims(), p);
    let mut y = Tensor::empty(out_dims(x.dims(), &g));
    let ip = g.sp[0] * g.sp[1] * g.sp[2];
    let op = g.o[0] * g.o[1] * g.o[2];
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    parallel_for(g.nc, |pl| {
        let inp = &xd[pl * ip..(pl + 1) * ip];
        let out = unsafe { std::slice::from_raw_parts_mut(yp.get().add(pl * op), op) };
        let mut oi = 0;
        for oz in 0..g.o[0] {
            let (z0, z1) = window(oz, p.kernel[0], p.stride[0], p.padding[0], g.sp[0]);
            for oy in 0..g.o[1] {
                let (y0, y1) = window(oy, p.kernel[1], p.stride[1], p.padding[1], g.sp[1]);
                for ox in 0..g.o[2] {
                    let (x0, x1) = window(ox, p.kernel[2], p.stride[2], p.padding[2], g.sp[2]);
                    let mut s = 0.0f32;
                    for z in z0..z1 {
                        for yy in y0..y1 {
                            let row = (z * g.sp[1] + yy) * g.sp[2];
                            for xx in x0..x1 {
                                s += inp[row + xx];
                            }
                        }
                    }
                    out[oi] = s * avg_div(p, &g, [oz, oy, ox]);
                    oi += 1;
                }
            }
        }
    });
    y
}

pub fn avg_pool_backward(x_dims: &[usize], p: &PoolParams, dy: &Tensor) -> Tensor {
    let g = geom(x_dims, p);
    let mut dx = Tensor::zeros(x_dims);
    let ip = g.sp[0] * g.sp[1] * g.sp[2];
    let op = g.o[0] * g.o[1] * g.o[2];
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    let gd = dy.data();
    parallel_for(g.nc, |pl| {
        let d = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(pl * ip), ip) };
        let mut oi = 0;
        for oz in 0..g.o[0] {
            let (z0, z1) = window(oz, p.kernel[0], p.stride[0], p.padding[0], g.sp[0]);
            for oy in 0..g.o[1] {
                let (y0, y1) = window(oy, p.kernel[1], p.stride[1], p.padding[1], g.sp[1]);
                for ox in 0..g.o[2] {
                    let (x0, x1) = window(ox, p.kernel[2], p.stride[2], p.padding[2], g.sp[2]);
                    let v = gd[pl * op + oi] * avg_div(p, &g, [oz, oy, ox]);
                    for z in z0..z1 {
                        for yy in y0..y1 {
                            let row = (z * g.sp[1] + yy) * g.sp[2];
                            for xx in x0..x1 {
                                d[row + xx] += v;
                            }
                        }
                    }
                    oi += 1;
                }
            }
        }
    });
    dx
}

/// Global average pooling: `[N, C, ...] -> [N, C, 1, ...]` (spatial dims kept as 1).
pub fn global_avg_pool(x: &Tensor) -> Tensor {
    if let Some(y) = crate::kernels::cuda_train::global_avg_pool(x) {
        return y;
    }
    let (n, c) = (x.dim(0), x.dim(1));
    let plane = x.numel() / (n * c).max(1);
    let mut d = vec![n, c];
    d.extend(std::iter::repeat(1).take(x.ndim() - 2));
    let mut y = Tensor::empty(d);
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let xd = x.data();
    let inv = 1.0 / plane as f64;
    parallel_for(n * c, |i| unsafe {
        *yp.get().add(i) = (crate::kernels::reduce::sum_f64(&xd[i * plane..(i + 1) * plane]) * inv) as f32;
    });
    y
}

pub fn global_avg_pool_backward(x_dims: &[usize], dy: &Tensor) -> Tensor {
    if let Some(dx) = crate::kernels::cuda_train::global_avg_pool_backward(x_dims, dy) {
        return dx;
    }
    let nc = x_dims[0] * x_dims[1];
    let mut dx = Tensor::empty(x_dims);
    let plane = dx.numel() / nc.max(1);
    let inv = 1.0 / plane as f32;
    let dxp = SyncPtr(dx.data_mut().as_mut_ptr());
    let g = dy.data();
    parallel_for(nc, |i| {
        let d = unsafe { std::slice::from_raw_parts_mut(dxp.get().add(i * plane), plane) };
        d.fill(g[i] * inv);
    });
    dx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    #[test]
    fn maxpool_2d_basic() {
        let x = Tensor::arange([1, 1, 4, 4]);
        let (y, idx) = max_pool_forward(&x, &PoolParams::uniform(2, 2, 2, 0), true);
        assert_eq!(y.data(), &[5.0, 7.0, 13.0, 15.0]);
        let dx = max_pool_backward(x.dims(), idx.as_ref().unwrap(), &Tensor::ones([1, 1, 2, 2]));
        assert_eq!(dx.data()[5], 1.0);
        assert_eq!(dx.data()[0], 0.0);
        // 3x3 s2 p1 on 5x5 (resnet stem style)
        let x = Tensor::arange([1, 1, 5, 5]);
        let (y, _) = max_pool_forward(&x, &PoolParams::uniform(2, 3, 2, 1), false);
        assert_eq!(y.dims(), &[1, 1, 3, 3]);
        assert_eq!(y.data(), &[6.0, 8.0, 9.0, 16.0, 18.0, 19.0, 21.0, 23.0, 24.0]);
    }

    #[test]
    fn maxpool_fast_path_matches_reference() {
        let mut rng = Rng::new(5);
        let cases: [(&[usize], usize, usize, usize, usize, bool); 6] = [
            (&[2, 3, 13, 11], 2, 3, 2, 1, false),
            (&[1, 2, 12, 12], 2, 2, 2, 0, false),
            (&[1, 2, 9, 10], 2, 3, 2, 1, true),
            (&[1, 4, 33], 1, 3, 1, 1, false),
            (&[1, 2, 5, 6, 7], 3, 3, 2, 1, false),
            (&[1, 1, 7, 7], 2, 5, 3, 2, true),
        ];
        for (dims, nd, k, st, pad, ceil) in cases {
            let mut x = Tensor::randn(dims, &mut rng);
            x.data_mut()[3] = f32::NAN; // NaN must propagate like PyTorch
            let mut p = PoolParams::uniform(nd, k, st, pad);
            p.ceil_mode = ceil;
            let (fast, _) = max_pool_forward(&x, &p, false);
            let (slow, _) = max_pool_forward(&x, &p, true);
            assert_eq!(fast.dims(), slow.dims());
            for (a, b) in fast.data().iter().zip(slow.data()) {
                assert!(a == b || (a.is_nan() && b.is_nan()), "{dims:?}: {a} vs {b}");
            }
            assert!(fast.data().iter().any(|v| v.is_nan()));
        }
    }

    #[test]
    fn avgpool_matches_definition_and_adjoint() {
        let mut rng = Rng::new(3);
        let x = Tensor::randn([2, 3, 7, 6], &mut rng);
        for cip in [true, false] {
            for ceil in [false, true] {
                let mut p = PoolParams::uniform(2, 3, 2, 1);
                p.count_include_pad = cip;
                p.ceil_mode = ceil;
                let y = avg_pool_forward(&x, &p);
                let dy = Tensor::randn(y.dims(), &mut rng);
                let dx = avg_pool_backward(x.dims(), &p, &dy);
                // adjoint: <avg(x), dy> == <x, avg^T(dy)>
                let l: f64 = y.data().iter().zip(dy.data()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                let r: f64 = x.data().iter().zip(dx.data()).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
                assert!((l - r).abs() < 1e-4, "{l} vs {r}");
            }
        }
        // torch: avg_pool2d(arange(16).view(1,1,4,4), 2) == [[2.5, 4.5], [10.5, 12.5]]
        let y = avg_pool_forward(&Tensor::arange([1, 1, 4, 4]), &PoolParams::uniform(2, 2, 2, 0));
        assert_eq!(y.data(), &[2.5, 4.5, 10.5, 12.5]);
    }

    #[test]
    fn global_pool() {
        let x = Tensor::arange([2, 2, 2, 2]);
        let y = global_avg_pool(&x);
        assert_eq!(y.dims(), &[2, 2, 1, 1]);
        assert_eq!(y.data(), &[1.5, 5.5, 9.5, 13.5]);
    }
}
