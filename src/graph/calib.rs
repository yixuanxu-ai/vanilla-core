//! Quantization calibrated on real inputs (GPTQ per conv / linear layer).
//!
//! For each quantized layer, `H = Σ x xᵀ` over every input patch the layer sees on the
//! calibration images is collected (per group for grouped convs), then
//! [`crate::kernels::gptq::gptq_rows`] picks levels minimising the layer's output error.
//! Layers are processed in batches sized so their `H` matrices fit a memory budget; every
//! batch reruns the calibration images through the original (f32) model.

use super::exec::Model;
use super::{opt, Graph, Op};
use crate::kernels::gptq::gptq_rows;
use crate::kernels::quant::{QTensor, QType};
use crate::Tensor;
use std::collections::HashMap;
use std::sync::Arc;

type Result<T> = std::result::Result<T, String>;

/// A layer to quantize: weight name, its type, and how to turn its input into patches.
struct Layer {
    weight: String,
    input: String,
    qt: QType,
    rows: usize,
    k: usize,
    groups: usize,
    conv: Option<ConvGeo>,
}

#[derive(Clone)]
struct ConvGeo {
    k: [usize; 2],
    s: [usize; 2],
    p: [usize; 4], // top, left, bottom, right
    d: [usize; 2],
}

/// Inputs per step: patches of a whole batch are materialised, so keep it modest.
const BATCH: usize = 4;
/// Budget for the `H` matrices of one pass over the calibration set.
const H_BUDGET: usize = 384 << 20;

/// Patches kept per layer: at least this many times the patch length (the size of `H`).
/// Early layers see hundreds of thousands of patches; a uniform sample estimates `H` as well.
const SAMPLES_PER_DIM: usize = 16;

/// Keep output pixel `p` of batch `b` when sampling one in `every` (hash, so no aliasing
/// with the image width).
fn keep(p: usize, b: usize, every: usize) -> bool {
    every <= 1 || ((p as u64 ^ ((b as u64) << 40)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33) % every as u64 == 0
}

/// `Σ patchᵀ patch` for group `gi` of a conv input `x: [n, c, h, w]`, added into `h`;
/// only one in `every` output pixels (chosen by hash with `batch`) contributes.
#[allow(clippy::too_many_arguments)]
fn conv_moment(x: &Tensor, geo: &ConvGeo, groups: usize, gi: usize, kk: usize, h: &mut [f64], every: usize, batch: usize) {
    let d = x.dims();
    let (n, c, ih, iw) = (d[0], d[1], d[2], d[3]);
    let cg = c / groups;
    let oh = (ih + geo.p[0] + geo.p[2] - geo.d[0] * (geo.k[0] - 1) - 1) / geo.s[0] + 1;
    let ow = (iw + geo.p[1] + geo.p[3] - geo.d[1] * (geo.k[1] - 1) - 1) / geo.s[1] + 1;
    let picked: Vec<usize> = (0..n * oh * ow).filter(|&p| keep(p, batch, every)).collect();
    let p = picked.len();
    if p == 0 {
        return;
    }
    let mut cols = vec![0.0f32; p * kk];
    let xs = x.data();
    for (pi, &pix) in picked.iter().enumerate() {
        let (img, oy, ox) = (pix / (oh * ow), pix / ow % oh, pix % ow);
        {
            {
                let row = &mut cols[pi * kk..][..kk];
                let mut t = 0;
                for ci in 0..cg {
                    let plane = &xs[((img * c) + gi * cg + ci) * ih * iw..][..ih * iw];
                    for ky in 0..geo.k[0] {
                        let y = (oy * geo.s[0] + ky * geo.d[0]) as isize - geo.p[0] as isize;
                        for kx in 0..geo.k[1] {
                            let xx = (ox * geo.s[1] + kx * geo.d[1]) as isize - geo.p[1] as isize;
                            row[t] = if y >= 0 && (y as usize) < ih && xx >= 0 && (xx as usize) < iw { plane[y as usize * iw + xx as usize] } else { 0.0 };
                            t += 1;
                        }
                    }
                }
            }
        }
    }
    add_moment(&cols, p, kk, h);
}

/// `h += Xᵀ X` for `x: [p, k]` (f32 product, f64 accumulation across calls).
fn add_moment(x: &[f32], p: usize, k: usize, h: &mut [f64]) {
    let mut c = vec![0.0f32; k * k];
    crate::kernels::gemm::sgemm(true, false, k, k, p, x, x, &mut c, false);
    for (a, b) in h.iter_mut().zip(&c) {
        *a += *b as f64;
    }
}

/// Optimize `g`, then quantize its conv and linear weights to `qt` with GPTQ on `calib`
/// (`[n, ...]` model inputs). Layer selection matches [`Graph::quantized`]; F16 needs no
/// calibration and rounds directly.
pub fn quantize_calibrated(g: &Graph, qt: QType, calib: &Tensor, mut log: impl FnMut(&str)) -> Result<Graph> {
    let plain = g.quantized(qt)?; // decides each layer's type
    if qt == QType::F16 {
        return Ok(plain);
    }
    let g = opt::optimize(g)?;
    if g.inputs.len() != 1 {
        return Err("calibration supports single-input models".into());
    }
    let input_name = g.inputs[0].0.clone();
    let mut layers = Vec::new();
    for n in &g.nodes {
        let Some(q) = n.inputs.get(1).and_then(|w| plain.quant(w)) else { continue };
        let w = g.weight(&n.inputs[1]).ok_or("quantized weight missing")?;
        let (groups, conv) = match &n.op {
            Op::Conv { strides, pads, dilations, groups, .. } if w.ndim() == 4 => {
                let p = if pads.len() == 4 { [pads[0], pads[1], pads[2], pads[3]] } else { [0; 4] };
                let two = |v: &[usize]| if v.len() == 2 { [v[0], v[1]] } else { [1, 1] };
                (*groups, Some(ConvGeo { k: [w.dim(2), w.dim(3)], s: two(strides), p, d: two(dilations) }))
            }
            Op::Linear { .. } => (1, None),
            _ => continue, // other ranks: keep plain rounding
        };
        layers.push(Layer { weight: n.inputs[1].clone(), input: n.inputs[0].clone(), qt: q.qt, rows: w.dim(0), k: w.numel() / w.dim(0), groups, conv });
    }
    let mut out = plain.clone();
    let per_image = calib.numel() / calib.dim(0);
    let mut i = 0;
    while i < layers.len() {
        // a pass: as many layers as fit the budget
        let mut j = i;
        let mut bytes = 0;
        while j < layers.len() && (j == i || bytes + layers[j].groups * layers[j].k * layers[j].k * 8 <= H_BUDGET) {
            bytes += layers[j].groups * layers[j].k * layers[j].k * 8;
            j += 1;
        }
        let pass = &layers[i..j];
        let mut probe = g.clone();
        probe.outputs = pass.iter().map(|l| l.input.clone()).filter(|n| *n != input_name).collect();
        probe.outputs.dedup();
        let model = if probe.outputs.is_empty() { None } else { Some(Model::new(&probe)?) };
        let t0 = std::time::Instant::now();
        let mut hs: Vec<Vec<Vec<f64>>> = pass.iter().map(|l| vec![vec![0.0f64; l.k * l.k]; l.groups]).collect();
        for b0 in (0..calib.dim(0)).step_by(BATCH) {
            let b1 = (b0 + BATCH).min(calib.dim(0));
            let mut d = calib.dims().to_vec();
            d[0] = b1 - b0;
            let xb = Tensor::from_vec(calib.data()[b0 * per_image..b1 * per_image].to_vec(), d);
            let outs: HashMap<&str, Tensor> = match &model {
                Some(m) => probe.outputs.iter().map(String::as_str).zip(m.run(std::slice::from_ref(&xb))?).collect(),
                None => HashMap::new(),
            };
            for (l, h) in pass.iter().zip(hs.iter_mut()) {
                let x = if l.input == input_name { &xb } else { &outs[l.input.as_str()] };
                match &l.conv {
                    Some(geo) => {
                        let d = x.dims();
                        let oh = (d[2] + geo.p[0] + geo.p[2] - geo.d[0] * (geo.k[0] - 1) - 1) / geo.s[0] + 1;
                        let ow = (d[3] + geo.p[1] + geo.p[3] - geo.d[1] * (geo.k[1] - 1) - 1) / geo.s[1] + 1;
                        let total = oh * ow * calib.dim(0);
                        let every = total / (SAMPLES_PER_DIM * l.k).max(1);
                        for (gi, hg) in h.iter_mut().enumerate() {
                            conv_moment(x, geo, l.groups, gi, l.k, hg, every, b0);
                        }
                    }
                    None => add_moment(x.data(), x.numel() / l.k, l.k, &mut h[0]),
                }
            }
        }
        let t1 = std::time::Instant::now();
        for (l, h) in pass.iter().zip(hs) {
            let w = g.weight(&l.weight).unwrap();
            let rows_g = l.rows / l.groups;
            let mut data = Vec::with_capacity(QTensor::bytes_for(l.qt, w.dims()).unwrap());
            for (gi, mut hg) in h.into_iter().enumerate() {
                data.extend(gptq_rows(&w.data()[gi * rows_g * l.k..(gi + 1) * rows_g * l.k], rows_g, l.k, &mut hg, l.qt));
            }
            let q = QTensor::from_bytes(l.qt, w.dims().to_vec(), data)?;
            let slot = out.weights.iter_mut().find(|(n, _)| *n == l.weight).unwrap();
            slot.1 = q.dequantize();
            let e = out.quant.iter_mut().find(|(n, _)| *n == l.weight).unwrap();
            e.1 = Arc::new(q);
        }
        log(&format!("calibrated {}/{} layers (statistics {:.1} s, solve {:.1} s)", j, layers.len(), (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64()));
        i = j;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Act, Node};
    use crate::tensor::rng::Rng;

    /// A small CNN (stem, grouped and depthwise convs, residual, classifier) quantized to
    /// 4 bits: calibrated levels give a smaller output error than plain rounding on held-out
    /// inputs drawn like the calibration ones.
    #[test]
    fn calibrated_beats_rounding_end_to_end() {
        let mut r = Rng::new(21);
        let nd = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let conv = |g: usize, s: usize, act: Act| Op::Conv { strides: vec![s, s], pads: vec![1, 1, 1, 1], dilations: vec![1, 1], groups: g, act };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, 3, 12, 12])],
            outputs: vec!["y".into()],
            nodes: vec![
                nd("stem", conv(1, 1, Act::Relu), &["x", "w0", "b0"], "a"),
                nd("grp", conv(2, 1, Act::Relu), &["a", "w1", "b1"], "b"),
                nd("dw", conv(32, 2, Act::Relu6), &["b", "w2", "b2"], "c"),
                nd("pw", Op::Conv { strides: vec![1, 1], pads: vec![0, 0, 0, 0], dilations: vec![1, 1], groups: 1, act: Act::None }, &["c", "w3", "b3"], "d"),
                nd("gap", Op::GlobalAvgPool, &["d"], "e"),
                nd("fl", Op::Flatten { axis: 1 }, &["e"], "f"),
                nd("fc", Op::Linear { act: Act::None }, &["f", "w4", "b4"], "y"),
            ],
            weights: vec![
                ("w0".into(), Tensor::randn([32, 3, 3, 3], &mut r)),
                ("b0".into(), Tensor::randn([32], &mut r)),
                ("w1".into(), Tensor::randn([32, 16, 3, 3], &mut r)),
                ("b1".into(), Tensor::randn([32], &mut r)),
                ("w2".into(), Tensor::randn([32, 1, 3, 3], &mut r)),
                ("b2".into(), Tensor::randn([32], &mut r)),
                ("w3".into(), Tensor::randn([48, 32, 1, 1], &mut r)),
                ("b3".into(), Tensor::randn([48], &mut r)),
                ("w4".into(), Tensor::randn([10, 48], &mut r)),
                ("b4".into(), Tensor::randn([10], &mut r)),
            ],
            meta: vec![],
            quant: vec![],
        };
        // smooth "images": correlated pixels, like real inputs
        let images = |n: usize, r: &mut Rng| {
            let base = Tensor::randn([n, 3, 4, 4], r);
            let mut t = Tensor::zeros([n, 3, 12, 12]);
            for i in 0..n * 3 {
                for y in 0..12 {
                    for x in 0..12 {
                        t.data_mut()[(i * 12 + y) * 12 + x] = base.data()[(i * 4 + y / 3) * 4 + x / 3];
                    }
                }
            }
            t
        };
        let (calib, test) = (images(16, &mut r), images(8, &mut r));
        let want = Model::new(&g).unwrap().run1(&test).unwrap();
        let err = |q: &Graph| Model::new(q).unwrap().run1(&test).unwrap().max_abs_diff(&want);
        let plain = g.quantized(QType::Q4).unwrap();
        let cal = quantize_calibrated(&g, QType::Q4, &calib, |_| {}).unwrap();
        assert_eq!(cal.quant.len(), plain.quant.len());
        for (a, b) in cal.quant.iter().zip(&plain.quant) {
            assert_eq!((&a.0, a.1.qt), (&b.0, b.1.qt), "same layers, same formats");
        }
        let (ep, ec) = (err(&plain), err(&cal));
        assert!(ec < ep, "calibrated {ec} vs plain {ep}");
        // and it still saves and loads like any quantized graph
        let back = crate::graph::vn::from_bytes(&crate::graph::vn::to_bytes(&cal).unwrap()).unwrap();
        assert_eq!(Model::new(&back).unwrap().run1(&test).unwrap().max_abs_diff(&Model::new(&cal).unwrap().run1(&test).unwrap()), 0.0);
    }
}
