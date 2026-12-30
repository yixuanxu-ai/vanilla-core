//! Every graph op, against a float64 reference written here from the op's definition (not from the kernels):
//! on the CPU executor, after a `.vn` round trip, after an ONNX round trip (ops ONNX has), on every GPU backend
//! present (CUDA, Metal, OpenCL; others skipped), with 1 and all threads (bit-identical), and twice (identical).
//! Shapes include size-1 dims, odd sizes and batches of 1 and 3.
mod common;
use common::*;
use vanilla_core::graph::exec::Model;
use vanilla_core::graph::{onnx, vn, Act, Graph, Node, Op};
use vanilla_core::tensor::{rng::Rng, Tensor};

/// One test case: a graph of one op (plus graph inputs and weights) and its float64 answer.
struct Case {
    name: String,
    g: Graph,
    xs: Vec<Tensor>,
    want: A,
    /// error bound relative to the output's scale (float32 rounding over the op's reduction length)
    tol: f64,
    /// ONNX has this op in this form
    onnx: bool,
}

fn node(op: Op, ins: &[&str]) -> Node {
    Node { name: "n".into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec!["y".into()] }
}

fn graph(op: Op, ins: &[&str], inputs: &[(&str, &Tensor)], weights: Vec<(&str, Tensor)>) -> Graph {
    Graph {
        inputs: inputs.iter().map(|(n, t)| (n.to_string(), t.dims().iter().map(|&d| d as i64).collect())).collect(),
        outputs: vec!["y".into()],
        nodes: vec![node(op, ins)],
        weights: weights.into_iter().map(|(n, t)| (n.to_string(), t)).collect(),
        meta: vec![],
        quant: vec![],
    }
}

fn act64(a: Act, x: f64) -> f64 {
    match a {
        Act::None => x,
        Act::Relu => x.max(0.0),
        Act::Relu6 => x.clamp(0.0, 6.0),
        Act::LeakyRelu(s) => {
            if x >= 0.0 {
                x
            } else {
                x * s as f64
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// float64 references
// ----------------------------------------------------------------------------------------------------------------

/// N-d convolution (1-3 spatial dims), NC... layout, groups, asymmetric pads (all begins, then all ends).
#[allow(clippy::too_many_arguments)]
fn conv_ref(x: &A, w: &A, b: Option<&A>, res: Option<&A>, s: &[usize], pads: &[usize], dil: &[usize], groups: usize, act: Act) -> A {
    let nd = x.d.len() - 2;
    let (n, c, co) = (x.d[0], x.d[1], w.d[0]);
    let cg = c / groups;
    let cog = co / groups;
    let k: Vec<usize> = w.d[2..].to_vec();
    let inn: Vec<usize> = x.d[2..].to_vec();
    let out: Vec<usize> = (0..nd).map(|i| (inn[i] + pads[i] + pads[nd + i] - dil[i] * (k[i] - 1) - 1) / s[i] + 1).collect();
    let mut od = vec![n, co];
    od.extend(&out);
    let mut y = A::zeros(&od);
    let (xs, ws, ys) = (x.strides(), w.strides(), y.strides());
    let opix: usize = out.iter().product();
    let kvol: usize = k.iter().product();
    for ni in 0..n {
        for o in 0..co {
            let gi = o / cog;
            for p in 0..opix {
                let mut oc = vec![0; nd];
                let mut r = p;
                for i in (0..nd).rev() {
                    oc[i] = r % out[i];
                    r /= out[i];
                }
                let mut acc = b.map_or(0.0, |b| b.v[o]);
                for ci in 0..cg {
                    let cin = gi * cg + ci;
                    'k: for kk in 0..kvol {
                        let mut kc = vec![0; nd];
                        let mut r = kk;
                        for i in (0..nd).rev() {
                            kc[i] = r % k[i];
                            r /= k[i];
                        }
                        let mut xo = ni * xs[0] + cin * xs[1];
                        for i in 0..nd {
                            let pos = (oc[i] * s[i] + kc[i] * dil[i]) as i64 - pads[i] as i64;
                            if pos < 0 || pos >= inn[i] as i64 {
                                continue 'k;
                            }
                            xo += pos as usize * xs[2 + i];
                        }
                        let mut wo = o * ws[0] + ci * ws[1];
                        for i in 0..nd {
                            wo += kc[i] * ws[2 + i];
                        }
                        acc += x.v[xo] * w.v[wo];
                    }
                }
                let mut yo = ni * ys[0] + o * ys[1];
                let mut r = p;
                for i in (0..nd).rev() {
                    yo += (r % out[i]) * ys[2 + i];
                    r /= out[i];
                }
                if let Some(res) = res {
                    acc += res.v[yo];
                }
                y.v[yo] = act64(act, acc);
            }
        }
    }
    y
}

/// 2-d transposed conv, w: [cin, cout, kh, kw], full output cropped by (top, left, bottom, right); negative crop
/// adds bias-only rows/columns.
fn conv_t_ref(x: &A, w: &A, b: Option<&A>, s: [usize; 2], dil: [usize; 2], crop: [i64; 4], act: Act) -> A {
    let (n, c, h, wd) = (x.d[0], x.d[1], x.d[2], x.d[3]);
    let (co, kh, kw) = (w.d[1], w.d[2], w.d[3]);
    let fh = (h - 1) * s[0] + dil[0] * (kh - 1) + 1;
    let fw = (wd - 1) * s[1] + dil[1] * (kw - 1) + 1;
    let mut full = A::zeros(&[n, co, fh, fw]);
    for ni in 0..n {
        for ci in 0..c {
            for yi in 0..h {
                for xi in 0..wd {
                    let xv = x.at4(ni, ci, yi, xi);
                    for o in 0..co {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let (oy, ox) = (yi * s[0] + ky * dil[0], xi * s[1] + kx * dil[1]);
                                full.v[((ni * co + o) * fh + oy) * fw + ox] += xv * w.v[((ci * co + o) * kh + ky) * kw + kx];
                            }
                        }
                    }
                }
            }
        }
    }
    let oh = (fh as i64 - crop[0] - crop[2]) as usize;
    let ow = (fw as i64 - crop[1] - crop[3]) as usize;
    let mut y = A::zeros(&[n, co, oh, ow]);
    for ni in 0..n {
        for o in 0..co {
            for yy in 0..oh {
                for xx in 0..ow {
                    let (sy, sx) = (yy as i64 + crop[0], xx as i64 + crop[1]);
                    let v = if sy >= 0 && sx >= 0 && (sy as usize) < fh && (sx as usize) < fw { full.v[((ni * co + o) * fh + sy as usize) * fw + sx as usize] } else { 0.0 };
                    y.v[((ni * co + o) * oh + yy) * ow + xx] = act64(act, v + b.map_or(0.0, |b| b.v[o]));
                }
            }
        }
    }
    y
}

/// Bilinear sample of one channel plane, zero outside (torchvision deform_conv2d).
fn bilinear(x: &A, n: usize, c: usize, py: f64, px: f64) -> f64 {
    let (h, w) = (x.d[2] as i64, x.d[3] as i64);
    if py <= -1.0 || py >= h as f64 || px <= -1.0 || px >= w as f64 {
        return 0.0;
    }
    let (y0, x0) = (py.floor() as i64, px.floor() as i64);
    let (ly, lx) = (py - y0 as f64, px - x0 as f64);
    let at = |yy: i64, xx: i64| if yy >= 0 && yy < h && xx >= 0 && xx < w { x.at4(n, c, yy as usize, xx as usize) } else { 0.0 };
    (1.0 - ly) * (1.0 - lx) * at(y0, x0) + (1.0 - ly) * lx * at(y0, x0 + 1) + ly * (1.0 - lx) * at(y0 + 1, x0) + ly * lx * at(y0 + 1, x0 + 1)
}

#[allow(clippy::too_many_arguments)]
fn deform_ref(x: &A, w: &A, off: &A, mask: Option<&A>, b: Option<&A>, s: [usize; 2], p: [usize; 2], dil: [usize; 2], groups: usize, og: usize, act: Act) -> A {
    let (n, c) = (x.d[0], x.d[1]);
    let (co, kh, kw) = (w.d[0], w.d[2], w.d[3]);
    let (oh, ow) = (off.d[2], off.d[3]);
    let (cg, cog, cpo) = (c / groups, co / groups, c / og);
    let mut y = A::zeros(&[n, co, oh, ow]);
    for ni in 0..n {
        for o in 0..co {
            let gi = o / cog;
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut acc = b.map_or(0.0, |b| b.v[o]);
                    for ci in 0..cg {
                        let cin = gi * cg + ci;
                        let g = cin / cpo;
                        for ky in 0..kh {
                            for kx in 0..kw {
                                let t = ky * kw + kx;
                                let dy = off.at4(ni, 2 * (g * kh * kw + t), oy, ox);
                                let dx = off.at4(ni, 2 * (g * kh * kw + t) + 1, oy, ox);
                                let py = (oy * s[0]) as f64 - p[0] as f64 + (ky * dil[0]) as f64 + dy;
                                let px = (ox * s[1]) as f64 - p[1] as f64 + (kx * dil[1]) as f64 + dx;
                                let m = mask.map_or(1.0, |m| m.at4(ni, g * kh * kw + t, oy, ox));
                                acc += w.v[((o * cg + ci) * kh + ky) * kw + kx] * m * bilinear(x, ni, cin, py, px);
                            }
                        }
                    }
                    y.v[((ni * co + o) * oh + oy) * ow + ox] = act64(act, acc);
                }
            }
        }
    }
    y
}

/// Pooling over the last two dims (pads top, left, bottom, right; ceil mode keeps windows that start inside).
#[allow(clippy::too_many_arguments)]
fn pool_ref(x: &A, k: [usize; 2], s: [usize; 2], p: [usize; 4], ceil: bool, max: bool, include_pad: bool) -> A {
    let (n, c, h, w) = (x.d[0], x.d[1], x.d[2], x.d[3]);
    let span = |i: usize, pb: usize, pe: usize, k: usize, s: usize| {
        let len = i + pb + pe - k;
        let mut o = if ceil { len.div_ceil(s) + 1 } else { len / s + 1 };
        if ceil && (o - 1) * s >= i + pb {
            o -= 1;
        }
        o
    };
    let (oh, ow) = (span(h, p[0], p[2], k[0], s[0]), span(w, p[1], p[3], k[1], s[1]));
    let mut y = A::zeros(&[n, c, oh, ow]);
    for ni in 0..n {
        for ci in 0..c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let (y0, x0) = ((oy * s[0]) as i64 - p[0] as i64, (ox * s[1]) as i64 - p[1] as i64);
                    let (mut acc, mut cnt, mut padcnt) = (if max { f64::NEG_INFINITY } else { 0.0 }, 0usize, 0usize);
                    for ky in 0..k[0] as i64 {
                        for kx in 0..k[1] as i64 {
                            let (yy, xx) = (y0 + ky, x0 + kx);
                            // positions inside the padded input count for count_include_pad
                            if yy < h as i64 + p[2] as i64 && xx < w as i64 + p[3] as i64 {
                                padcnt += 1;
                            }
                            if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
                                continue;
                            }
                            let v = x.at4(ni, ci, yy as usize, xx as usize);
                            if max {
                                acc = acc.max(v);
                            } else {
                                acc += v;
                            }
                            cnt += 1;
                        }
                    }
                    y.v[((ni * c + ci) * oh + oy) * ow + ox] = if max { acc } else { acc / if include_pad { padcnt } else { cnt } as f64 };
                }
            }
        }
    }
    y
}

/// Broadcast binary op (numpy rules).
fn binary_ref(a: &A, b: &A, f: impl Fn(f64, f64) -> f64) -> A {
    let nd = a.d.len().max(b.d.len());
    let pad = |d: &[usize]| {
        let mut v = vec![1; nd - d.len()];
        v.extend(d);
        v
    };
    let (ad, bd) = (pad(&a.d), pad(&b.d));
    let od: Vec<usize> = (0..nd).map(|i| ad[i].max(bd[i])).collect();
    let mut y = A::zeros(&od);
    let (sa, sb) = (A::zeros(&ad).strides(), A::zeros(&bd).strides());
    for (i, out) in y.v.iter_mut().enumerate() {
        let (mut r, mut ia, mut ib) = (i, 0, 0);
        for k in (0..nd).rev() {
            let c = r % od[k];
            r /= od[k];
            if ad[k] > 1 {
                ia += c * sa[k];
            }
            if bd[k] > 1 {
                ib += c * sb[k];
            }
        }
        *out = f(a.v[ia], b.v[ib]);
    }
    y
}

fn matmul_ref(a: &A, b: &A) -> A {
    // batched over leading dims of a (b 2-d or same batch)
    let (m, k) = (a.d[a.d.len() - 2], a.d[a.d.len() - 1]);
    let nn = b.d[b.d.len() - 1];
    let batch: usize = a.d[..a.d.len() - 2].iter().product();
    let bb = if b.d.len() == 2 { 0 } else { k * nn };
    let mut od = a.d[..a.d.len() - 1].to_vec();
    od.push(nn);
    let mut y = A::zeros(&od);
    for t in 0..batch {
        for i in 0..m {
            for j in 0..nn {
                y.v[(t * m + i) * nn + j] = (0..k).map(|p| a.v[(t * m + i) * k + p] * b.v[t * bb + p * nn + j]).sum();
            }
        }
    }
    y
}

fn transpose_ref(x: &A, perm: &[usize]) -> A {
    let od: Vec<usize> = perm.iter().map(|&p| x.d[p]).collect();
    let mut y = A::zeros(&od);
    let xs = x.strides();
    for (i, out) in y.v.iter_mut().enumerate() {
        let (mut r, mut src) = (i, 0);
        for k in (0..od.len()).rev() {
            src += (r % od[k]) * xs[perm[k]];
            r /= od[k];
        }
        *out = x.v[src];
    }
    y
}

/// Apply `f` to each line along `axis` (lines of length d[axis]).
fn along(x: &A, axis: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> A {
    let (outer, len, inner) = (x.d[..axis].iter().product::<usize>(), x.d[axis], x.d[axis + 1..].iter().product::<usize>());
    let mut y = x.clone();
    for o in 0..outer {
        for i in 0..inner {
            let line: Vec<f64> = (0..len).map(|l| x.v[(o * len + l) * inner + i]).collect();
            for (l, v) in f(&line).into_iter().enumerate() {
                y.v[(o * len + l) * inner + i] = v;
            }
        }
    }
    y
}

// ----------------------------------------------------------------------------------------------------------------
// the cases
// ----------------------------------------------------------------------------------------------------------------

fn cases() -> Vec<Case> {
    let mut r = Rng::new(2026);
    let mut v = Vec::new();
    let a = A::of;

    // --- convolutions: 1-d, 2-d, 3-d; groups, depthwise, pointwise, strides, dilation, asymmetric pads, bias,
    // residual, every fused activation
    let convs: Vec<(Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, usize, Act, bool, bool)> = vec![
        // (x dims, w dims, strides, pads, dilations, groups, act, bias, residual)
        (vec![2, 3, 9, 8], vec![5, 3, 3, 3], vec![1, 1], vec![1, 1, 1, 1], vec![1, 1], 1, Act::None, true, false),
        (vec![1, 8, 11, 7], vec![12, 4, 3, 3], vec![2, 1], vec![1, 0, 2, 1], vec![1, 2], 2, Act::Relu, true, false),
        (vec![3, 6, 7, 7], vec![6, 1, 3, 3], vec![1, 1], vec![1, 1, 1, 1], vec![1, 1], 6, Act::Relu6, true, false),
        (vec![2, 16, 5, 6], vec![9, 16, 1, 1], vec![1, 1], vec![0, 0, 0, 0], vec![1, 1], 1, Act::LeakyRelu(0.1), true, true),
        (vec![1, 4, 13, 13], vec![4, 4, 5, 5], vec![3, 3], vec![2, 2, 2, 2], vec![1, 1], 1, Act::Relu, true, false),
        (vec![2, 32, 6, 6], vec![32, 32, 3, 3], vec![1, 1], vec![1, 1, 1, 1], vec![1, 1], 1, Act::Relu, true, true),
        (vec![2, 3, 17], vec![4, 3, 5], vec![2], vec![2, 1], vec![1], 1, Act::None, true, false),
        (vec![1, 2, 5, 6, 4], vec![3, 2, 3, 3, 2], vec![1, 2, 1], vec![1, 1, 0, 1, 0, 1], vec![1, 1, 1], 1, Act::None, true, false),
        (vec![1, 1, 1, 1], vec![1, 1, 1, 1], vec![1, 1], vec![0, 0, 0, 0], vec![1, 1], 1, Act::None, true, false),
    ];
    for (i, (xd, wd, s, p, d, g, act, bias, resid)) in convs.into_iter().enumerate() {
        let x = randn(&xd, &mut r);
        let w = randn(&wd, &mut r);
        let b = randn(&[wd[0]], &mut r);
        let want0 = conv_ref(&a(&x), &a(&w), bias.then(|| a(&b)).as_ref(), None, &s, &p, &d, g, Act::None);
        let res = randn(&want0.d, &mut r);
        let want = conv_ref(&a(&x), &a(&w), bias.then(|| a(&b)).as_ref(), resid.then(|| a(&res)).as_ref(), &s, &p, &d, g, act);
        let mut ins = vec!["x", "w"];
        let mut ws = vec![("w", w)];
        let mut inputs = vec![("x", &x)];
        if bias || resid {
            ins.push(if bias { "b" } else { "" });
            if bias {
                ws.push(("b", b));
            }
        }
        if resid {
            ins.push("r");
            inputs.push(("r", &res));
        }
        let k: usize = wd[1..].iter().product();
        let op = Op::Conv { strides: s, pads: p, dilations: d, groups: g, act };
        let onnx_ok = act == Act::None && !resid;
        let g = graph(op, &ins, &inputs, ws);
        let xs = inputs.iter().map(|(_, t)| (*t).clone()).collect();
        v.push(Case { name: format!("conv{i} {xd:?} w{wd:?} {act:?}"), g, xs, want, tol: 2e-7 * (k as f64).sqrt() * 8.0, onnx: onnx_ok });
    }

    // --- transposed convs: strides, dilation, crops (incl. negative = output_padding), bias, act
    for (i, (xd, wd, s, d, crop, act)) in [
        (vec![2, 4, 5, 6], vec![4, 3, 3, 3], [2, 2], [1, 1], [1, 1, 1, 1], Act::None),
        (vec![1, 3, 4, 4], vec![3, 5, 4, 4], [2, 2], [1, 1], [1, 1, 0, 0], Act::Relu),
        (vec![1, 2, 3, 5], vec![2, 2, 3, 2], [1, 3], [2, 1], [0, 0, -1, -2], Act::None),
    ]
    .into_iter()
    .enumerate()
    {
        let x = randn(&xd, &mut r);
        let w = randn(&wd, &mut r);
        let b = randn(&[wd[1]], &mut r);
        let want = conv_t_ref(&a(&x), &a(&w), Some(&a(&b)), s, d, crop, act);
        let op = Op::ConvTranspose { strides: s.to_vec(), dilations: d.to_vec(), crop: crop.to_vec(), act };
        let g = graph(op, &["x", "w", "b"], &[("x", &x)], vec![("w", w), ("b", b)]);
        v.push(Case { name: format!("convT{i} {xd:?} w{wd:?} crop {crop:?}"), g, xs: vec![x], want, tol: 2e-6, onnx: act == Act::None });
    }

    // --- deformable convs (v1 and v2): offset groups, groups, stride, dilation, offsets reaching off the map
    for (i, (n, c, co, h, w_, s, p, d, groups, og, masked)) in
        [(2, 4, 6, 7, 8, [1, 1], [1, 1], [1, 1], 1, 1, true), (1, 6, 4, 9, 6, [2, 1], [2, 1], [2, 1], 2, 3, false), (1, 2, 2, 3, 3, [1, 1], [0, 0], [1, 1], 1, 2, true)]
            .into_iter()
            .enumerate()
    {
        let (kh, kw) = (3usize, 3usize);
        let x = randn(&[n, c, h, w_], &mut r);
        let wt = randn(&[co, c / groups, kh, kw], &mut r);
        let b = randn(&[co], &mut r);
        let oh = (h + 2 * p[0] - d[0] * (kh - 1) - 1) / s[0] + 1;
        let ow = (w_ + 2 * p[1] - d[1] * (kw - 1) - 1) / s[1] + 1;
        let off = uniform(&[n, 2 * og * kh * kw, oh, ow], -2.5, 2.5, &mut r);
        let m = uniform(&[n, og * kh * kw, oh, ow], 0.0, 1.0, &mut r);
        let want = deform_ref(&a(&x), &a(&wt), &a(&off), masked.then(|| a(&m)).as_ref(), Some(&a(&b)), s, p, d, groups, og, Act::None);
        let op = Op::DeformConv { strides: s.to_vec(), pads: vec![p[0], p[1], p[0], p[1]], dilations: d.to_vec(), groups, offset_groups: og, act: Act::None };
        let (ins, inputs): (Vec<&str>, Vec<(&str, &Tensor)>) = if masked { (vec!["x", "w", "off", "b", "m"], vec![("x", &x), ("off", &off), ("m", &m)]) } else { (vec!["x", "w", "off", "b"], vec![("x", &x), ("off", &off)]) };
        let g = graph(op, &ins, &inputs, vec![("w", wt), ("b", b)]);
        let xs = inputs.iter().map(|(_, t)| (*t).clone()).collect();
        v.push(Case { name: format!("deform{i} og{og} g{groups} mask {masked}"), g, xs, want, tol: 3e-6, onnx: true });
    }

    // --- linear / gemm / matmul
    for (i, (rows, inf, outf, act, bias)) in [(1, 37, 5, Act::None, true), (7, 64, 33, Act::Relu, true), (3, 1, 4, Act::None, false), (16, 300, 70, Act::LeakyRelu(0.2), true)].into_iter().enumerate() {
        let x = randn(&[rows, inf], &mut r);
        let w = randn(&[outf, inf], &mut r);
        let b = randn(&[outf], &mut r);
        let mut want = matmul_ref(&a(&x), &transpose_ref(&a(&w), &[1, 0]));
        for (j, y) in want.v.iter_mut().enumerate() {
            *y = act64(act, *y + if bias { b.data()[j % outf] as f64 } else { 0.0 });
        }
        let (ins, ws) = if bias { (vec!["x", "w", "b"], vec![("w", w), ("b", b)]) } else { (vec!["x", "w"], vec![("w", w)]) };
        let g = graph(Op::Linear { act }, &ins, &[("x", &x)], ws);
        v.push(Case { name: format!("linear{i} {rows}x{inf}->{outf}"), g, xs: vec![x], want, tol: 2e-7 * (inf as f64).sqrt() * 8.0, onnx: false });
    }
    for (i, (m, k, n, ta, tb, alpha, beta, with_c)) in [(4, 6, 5, false, false, 1.0, 1.0, true), (3, 7, 2, true, false, 0.5, 2.0, true), (5, 3, 6, false, true, 1.5, 0.0, false), (2, 9, 4, true, true, -1.0, 0.25, true)].into_iter().enumerate() {
        let at = randn(&if ta { vec![k, m] } else { vec![m, k] }, &mut r);
        let bt = randn(&if tb { vec![n, k] } else { vec![k, n] }, &mut r);
        let ct = randn(&[n], &mut r);
        let aa = if ta { transpose_ref(&a(&at), &[1, 0]) } else { a(&at) };
        let bb = if tb { transpose_ref(&a(&bt), &[1, 0]) } else { a(&bt) };
        let mut want = matmul_ref(&aa, &bb);
        for (j, y) in want.v.iter_mut().enumerate() {
            *y = alpha * *y + if with_c { beta * ct.data()[j % n] as f64 } else { 0.0 };
        }
        let op = Op::Gemm { alpha: alpha as f32, beta: beta as f32, trans_a: ta, trans_b: tb };
        let (ins, ws) = if with_c { (vec!["a", "bm", "c"], vec![("bm", bt), ("c", ct)]) } else { (vec!["a", "bm"], vec![("bm", bt)]) };
        let g = graph(op, &ins, &[("a", &at)], ws);
        v.push(Case { name: format!("gemm{i} ta {ta} tb {tb}"), g, xs: vec![at], want, tol: 4e-6, onnx: true });
    }
    for (i, (ad, bd)) in [(vec![3, 4], vec![4, 5]), (vec![2, 3, 6], vec![6, 2]), (vec![2, 3, 6], vec![2, 6, 4])].into_iter().enumerate() {
        let x = randn(&ad, &mut r);
        let y = randn(&bd, &mut r);
        let want = matmul_ref(&a(&x), &a(&y));
        let g = graph(Op::MatMul, &["x", "y2"], &[("x", &x), ("y2", &y)], vec![]);
        v.push(Case { name: format!("matmul{i} {ad:?}@{bd:?}"), g, xs: vec![x, y], want, tol: 4e-6, onnx: true });
    }

    // --- affine, batch norm
    {
        let x = randn(&[2, 5, 3, 4], &mut r);
        let (sc, sh) = (randn(&[5], &mut r), randn(&[5], &mut r));
        for relu in [false, true] {
            let mut want = a(&x);
            for (i, y) in want.v.iter_mut().enumerate() {
                let c = (i / 12) % 5;
                *y = *y * sc.data()[c] as f64 + sh.data()[c] as f64;
                if relu {
                    *y = y.max(0.0);
                }
            }
            let g = graph(Op::Affine { relu }, &["x", "s", "t"], &[("x", &x)], vec![("s", sc.clone()), ("t", sh.clone())]);
            v.push(Case { name: format!("affine relu {relu}"), g, xs: vec![x.clone()], want, tol: 1e-6, onnx: false });
        }
        let (mean, var) = (randn(&[5], &mut r), uniform(&[5], 0.1, 3.0, &mut r));
        let eps = 1e-3f32;
        let mut want = a(&x);
        for (i, y) in want.v.iter_mut().enumerate() {
            let c = (i / 12) % 5;
            *y = (*y - mean.data()[c] as f64) / (var.data()[c] as f64 + eps as f64).sqrt() * sc.data()[c] as f64 + sh.data()[c] as f64;
        }
        let g = graph(Op::BatchNorm { eps }, &["x", "s", "t", "m", "v"], &[("x", &x)], vec![("s", sc), ("t", sh), ("m", mean), ("v", var)]);
        v.push(Case { name: "batchnorm".into(), g, xs: vec![x], want, tol: 2e-6, onnx: true });
    }

    // --- elementwise activations, over a range that reaches the saturating parts
    let acts: Vec<(Op, Box<dyn Fn(f64) -> f64>, f64)> = vec![
        (Op::Relu, Box::new(|x: f64| x.max(0.0)), 1e-7),
        (Op::LeakyRelu { alpha: 0.03 }, Box::new(|x: f64| if x >= 0.0 { x } else { 0.03f32 as f64 * x }), 1e-7),
        (Op::Clip { min: -1.5, max: 0.75 }, Box::new(|x: f64| x.clamp(-1.5, 0.75)), 1e-7),
        (Op::Sigmoid, Box::new(|x: f64| 1.0 / (1.0 + (-x).exp())), 1e-6),
        (Op::Tanh, Box::new(|x: f64| x.tanh()), 1e-6),
        (Op::Gelu, Box::new(|x: f64| 0.5 * x * (1.0 + erf(x / 2f64.sqrt()))), 1e-6),
        (Op::Erf, Box::new(erf), 1e-6),
        (Op::Silu, Box::new(|x: f64| x / (1.0 + (-x).exp())), 1e-6),
        (Op::HardSigmoid { alpha: 0.2, beta: 0.5 }, Box::new(|x: f64| (0.2f32 as f64 * x + 0.5).clamp(0.0, 1.0)), 1e-6),
        (Op::HardSwish, Box::new(|x: f64| x * (x / 6.0 + 0.5).clamp(0.0, 1.0)), 1e-6),
    ];
    for (op, f, tol) in acts {
        let mut x = uniform(&[3, 7, 5, 9], -9.0, 9.0, &mut r);
        x.data_mut()[..6].copy_from_slice(&[0.0, -0.0, 1e-30, -1e-30, 88.0, -88.0]);
        let want = a(&x).map(&f);
        let name = format!("{op:?}");
        let g = graph(op, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name, g, xs: vec![x], want, tol, onnx: true });
    }

    // --- pooling
    for (i, (xd, k, s, p, ceil, max, incl)) in [
        (vec![2, 3, 9, 9], [3, 3], [2, 2], [1, 1, 1, 1], false, true, false),
        (vec![1, 4, 8, 7], [2, 2], [2, 2], [0, 0, 0, 0], true, true, false),
        (vec![1, 2, 7, 9], [3, 2], [2, 3], [1, 0, 1, 1], true, true, false),
        (vec![1, 2, 7, 9], [3, 3], [2, 2], [1, 1, 1, 1], true, false, false),
        (vec![1, 2, 8, 9], [3, 3], [2, 2], [1, 1, 1, 1], true, false, true),
        (vec![2, 3, 6, 6], [3, 3], [1, 1], [1, 1, 1, 1], false, false, true),
        (vec![1, 1, 5, 5], [5, 5], [1, 1], [0, 0, 0, 0], false, false, false),
    ]
    .into_iter()
    .enumerate()
    {
        let x = randn(&xd, &mut r);
        let want = pool_ref(&a(&x), k, s, p, ceil, max, incl);
        let op = if max { Op::MaxPool { kernel: k.to_vec(), strides: s.to_vec(), pads: p.to_vec(), ceil } } else { Op::AvgPool { kernel: k.to_vec(), strides: s.to_vec(), pads: p.to_vec(), ceil, count_include_pad: incl } };
        let g = graph(op, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: format!("pool{i} max {max} ceil {ceil} incl {incl}"), g, xs: vec![x], want, tol: 1e-6, onnx: true });
    }
    {
        let x = randn(&[3, 5, 7, 6], &mut r);
        let mut want = A::zeros(&[3, 5, 1, 1]);
        for (i, y) in want.v.iter_mut().enumerate() {
            *y = a(&x).v[i * 42..(i + 1) * 42].iter().sum::<f64>() / 42.0;
        }
        let g = graph(Op::GlobalAvgPool, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: "global avg pool".into(), g, xs: vec![x], want, tol: 1e-6, onnx: true });
    }

    // --- reductions, softmax
    for (axes, keep) in [(vec![2, 3], true), (vec![-1], false), (vec![1], true), (vec![], false)] {
        let x = randn(&[2, 3, 4, 5], &mut r);
        let ax: Vec<usize> = if axes.is_empty() { (0..4).collect() } else { axes.iter().map(|&a| if a < 0 { (4 + a) as usize } else { a as usize }).collect() };
        let od: Vec<usize> = (0..4).filter_map(|i| if ax.contains(&i) { keep.then_some(1) } else { Some(x.dims()[i]) }).collect();
        let full: Vec<usize> = (0..4).map(|i| if ax.contains(&i) { 1 } else { x.dims()[i] }).collect();
        let mut want = A::zeros(&full);
        let cnt: usize = ax.iter().map(|&i| x.dims()[i]).product();
        let xa = a(&x);
        let xs = xa.strides();
        let fs = A::zeros(&full).strides();
        for i in 0..xa.numel() {
            let mut o = 0;
            for k in 0..4 {
                let c = (i / xs[k]) % x.dims()[k];
                if !ax.contains(&k) {
                    o += c * fs[k];
                }
            }
            want.v[o] += xa.v[i] / cnt as f64;
        }
        want.d = od;
        let g = graph(Op::ReduceMean { axes: axes.clone(), keepdims: keep }, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: format!("reduce mean {axes:?} keep {keep}"), g, xs: vec![x], want, tol: 1e-6, onnx: true });
    }
    for axis in [1i64, -1, 0] {
        let mut x = randn(&[3, 6, 4], &mut r);
        x.data_mut()[0] = 80.0; // large values: the max must be subtracted
        let ax = if axis < 0 { (3 + axis) as usize } else { axis as usize };
        let want = along(&a(&x), ax, |l| {
            let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = l.iter().map(|v| (v - m).exp()).sum();
            l.iter().map(|v| (v - m).exp() / s).collect()
        });
        let g = graph(Op::Softmax { axis }, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: format!("softmax axis {axis}"), g, xs: vec![x], want, tol: 1e-6, onnx: true });
    }

    // --- binary ops with broadcasting
    let bins: Vec<(Op, fn(f64, f64) -> f64)> = vec![(Op::Add, |a, b| a + b), (Op::Sub, |a, b| a - b), (Op::Mul, |a, b| a * b), (Op::Div, |a, b| a / b)];
    for (op, f) in bins {
        for (ad, bd) in [(vec![2, 3, 4, 5], vec![2, 3, 4, 5]), (vec![2, 3, 4, 5], vec![1, 3, 1, 1]), (vec![2, 3, 4, 5], vec![5]), (vec![4, 1], vec![1, 6])] {
            let x = randn(&ad, &mut r);
            let mut y = randn(&bd, &mut r);
            if matches!(op, Op::Div) {
                y.data_mut().iter_mut().for_each(|v| *v = v.signum() * (v.abs() + 0.5));
            }
            let want = binary_ref(&a(&x), &a(&y), f);
            let name = format!("{op:?} {ad:?} {bd:?}");
            let g = graph(op.clone(), &["x", "y2"], &[("x", &x), ("y2", &y)], vec![]);
            v.push(Case { name, g, xs: vec![x, y], want, tol: 1e-7, onnx: true });
        }
    }

    // --- shape ops
    {
        let x = randn(&[2, 3, 4], &mut r);
        let y = randn(&[2, 5, 4], &mut r);
        let mut want = A::zeros(&[2, 8, 4]);
        for n in 0..2 {
            for c in 0..8 {
                for k in 0..4 {
                    want.v[(n * 8 + c) * 4 + k] = if c < 3 { a(&x).v[(n * 3 + c) * 4 + k] } else { a(&y).v[(n * 5 + c - 3) * 4 + k] };
                }
            }
        }
        let g = graph(Op::Concat { axis: 1 }, &["x", "y2"], &[("x", &x), ("y2", &y)], vec![]);
        v.push(Case { name: "concat".into(), g, xs: vec![x.clone(), y], want, tol: 0.0, onnx: true });
        for axis in [1i64, 2] {
            let mut want = a(&x);
            want.d = vec![x.dims()[..axis as usize].iter().product(), x.dims()[axis as usize..].iter().product()];
            let g = graph(Op::Flatten { axis }, &["x"], &[("x", &x)], vec![]);
            v.push(Case { name: format!("flatten {axis}"), g, xs: vec![x.clone()], want, tol: 0.0, onnx: true });
        }
        let mut want = a(&x);
        want.d = vec![4, 6];
        let g = graph(Op::Reshape { shape: vec![4, -1] }, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: "reshape".into(), g, xs: vec![x.clone()], want, tol: 0.0, onnx: false });
        let g = graph(Op::Identity, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: "identity".into(), g, xs: vec![x.clone()], want: a(&x), tol: 0.0, onnx: true });
        for perm in [vec![0, 2, 1], vec![2, 0, 1], vec![1, 0, 2]] {
            let want = transpose_ref(&a(&x), &perm);
            let g = graph(Op::Transpose { perm: perm.clone() }, &["x"], &[("x", &x)], vec![]);
            v.push(Case { name: format!("transpose {perm:?}"), g, xs: vec![x.clone()], want, tol: 0.0, onnx: true });
        }
    }
    for (axis, start, end) in [(1i64, 1i64, -1i64), (2, 0, 2), (-1, -3, 100), (1, 2, 3)] {
        let x = randn(&[2, 4, 5], &mut r);
        let ax = if axis < 0 { (3 + axis) as usize } else { axis as usize };
        let len = x.dims()[ax] as i64;
        let cl = |v: i64| if v < 0 { (len + v).max(0) } else { v.min(len) } as usize;
        let (s0, e0) = (cl(start), cl(end));
        let mut od = x.dims().to_vec();
        od[ax] = e0 - s0;
        let mut want = A::zeros(&od);
        let (xa, os) = (a(&x), A::zeros(&od).strides());
        let xs = xa.strides();
        for (i, y) in want.v.iter_mut().enumerate() {
            let mut src = 0;
            for k in 0..3 {
                let c = (i / os[k]) % od[k];
                src += (c + if k == ax { s0 } else { 0 }) * xs[k];
            }
            *y = xa.v[src];
        }
        let g = graph(Op::Slice { axis, start, end }, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: format!("slice {axis} {start}..{end}"), g, xs: vec![x], want, tol: 0.0, onnx: true });
    }
    for scales in [vec![2, 2], vec![1, 3], vec![3, 1]] {
        let x = randn(&[2, 3, 4, 5], &mut r);
        let (oh, ow) = (4 * scales[0], 5 * scales[1]);
        let mut want = A::zeros(&[2, 3, oh, ow]);
        for nc in 0..6 {
            for yy in 0..oh {
                for xx in 0..ow {
                    want.v[(nc * oh + yy) * ow + xx] = a(&x).v[(nc * 4 + yy / scales[0]) * 5 + xx / scales[1]];
                }
            }
        }
        let g = graph(Op::Upsample { scales: scales.clone() }, &["x"], &[("x", &x)], vec![]);
        v.push(Case { name: format!("upsample {scales:?}"), g, xs: vec![x], want, tol: 0.0, onnx: true });
    }
    v
}

/// Bit-identical, or the first differing element.
fn same(a: &Tensor, b: &Tensor, name: &str, what: &str) {
    assert_eq!(a.dims(), b.dims(), "{name}: {what}: shape");
    if let Some(i) = a.data().iter().zip(b.data()).position(|(x, y)| x.to_bits() != y.to_bits()) {
        panic!("{name}: {what}: element {i} is {} not {}", a.data()[i], b.data()[i]);
    }
}

fn check(c: &Case, got: &[Tensor], what: &str, tol: f64) -> f64 {
    assert_eq!(got.len(), 1, "{}: {what}: one output", c.name);
    assert_eq!(got[0].dims(), &c.want.d[..], "{}: {what}: output shape", c.name);
    let e = rel_err(&got[0], &c.want);
    assert!(e <= tol, "{}: {what}: error {e:.3e} > {tol:.1e}", c.name);
    e
}

#[test]
fn every_op_matches_float64_everywhere() {
    let all = cases();
    assert!(all.len() > 80, "{} cases", all.len());
    let mut report = Vec::new();
    let mut gpu_seen = std::collections::BTreeSet::new();
    for c in &all {
        let m = Model::new(&c.g).unwrap_or_else(|e| panic!("{}: prepare: {e}", c.name));
        let tol = c.tol.max(2e-7);
        let got = m.run(&c.xs).unwrap_or_else(|e| panic!("{}: run: {e}", c.name));
        let e_cpu = check(c, &got, "cpu", tol);
        // twice: identical
        same(&m.run(&c.xs).unwrap()[0], &got[0], &c.name, "second run");
        // one thread: within the bound too, and itself repeatable (the split of work may round differently:
        // results are per thread count, as the gate records them)
        let nt = vanilla_core::runtime::parallel::num_threads();
        vanilla_core::runtime::parallel::set_num_threads(1);
        let one = m.run(&c.xs).unwrap();
        same(&m.run(&c.xs).unwrap()[0], &one[0], &c.name, "second 1-thread run");
        vanilla_core::runtime::parallel::set_num_threads(nt);
        check(c, &one, "1 thread", tol);
        // .vn round trip: same bits
        let mv = Model::new(&vn::from_bytes(&vn::to_bytes(&c.g).unwrap()).unwrap()).unwrap();
        same(&mv.run(&c.xs).unwrap()[0], &got[0], &c.name, "after .vn");
        // ONNX round trip
        if c.onnx {
            let bytes = onnx::export(&c.g).unwrap_or_else(|e| panic!("{}: onnx export: {e}", c.name));
            let gi = onnx::import(&bytes).unwrap_or_else(|e| panic!("{}: onnx import: {e}", c.name));
            let mo = Model::new(&gi).unwrap();
            check(c, &mo.run(&c.xs).unwrap(), "after onnx", tol);
        }
        // GPU backends present here: the CPU rule (within 1.5x the CPU's error, floor 1e-6)
        for (name, run) in gpus(&m) {
            gpu_seen.insert(name);
            match run(&m, &c.xs) {
                Ok(g) => {
                    check(c, &g, name, (1.5 * e_cpu).max(1e-6).max(tol));
                }
                Err(e) => panic!("{}: {name}: {e}", c.name),
            }
        }
        report.push(format!("{:44} cpu {e_cpu:.1e}", c.name));
    }
    println!("{} ops checked; GPUs: {:?}\n{}", all.len(), gpu_seen, report.join("\n"));
}
