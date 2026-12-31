//! Model graphs: the IR behind `.vn` model files and the planned inference runtime.
//!
//! * [`Graph`]: inputs, outputs, nodes (an op + named inputs/outputs) and weights.
//! * [`opt`]: rewrites a graph into vanilla's fused op set (BatchNorm folded, activations and
//!   residual adds inside convs, `Linear` layers). This is the form `.vn` files store.
//! * [`vn`]: the `.vn` file format: vanilla's own binary format for optimized models.
//! * [`exec::Model`]: prepares an optimized graph for this machine (weight packing, layout
//!   choice, buffer liveness) and runs inference.
//! * [`onnx`]: ONNX import and export (protobuf handled here, no dependencies).
//! * [`export`]: turns the engine's own `nn` models into graphs.

pub mod calib;
pub mod exec;
pub mod export;
pub mod onnx;
pub mod opt;
pub mod json;
pub mod vmdl;
pub mod vn;

pub use crate::kernels::gemm::Act;

use std::collections::HashMap;
use crate::tensor::Tensor;
use std::fmt::Write as _;

/// One operation. Spatial attributes have one entry per spatial axis (`pads`: all begins,
/// then all ends, like ONNX).
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// `act(conv(x, w) + bias + residual)`; inputs: x, w, [bias], [residual]
    Conv { strides: Vec<usize>, pads: Vec<usize>, dilations: Vec<usize>, groups: usize, act: Act },
    /// 2-d transposed conv, `act(convT(x, w) + bias)`, `w: [cin, cout, kh, kw]`; inputs: x, w, [bias]. The full
    /// output (`(in - 1) * s + d * (k - 1) + 1`) is cropped by `crop` = top, left, bottom, right; a negative value
    /// adds rows or columns that hold only the bias (ONNX's output_padding).
    ConvTranspose { strides: Vec<usize>, dilations: Vec<usize>, crop: Vec<i64>, act: Act },
    /// 2-d deformable conv (v1/v2, as ONNX DeformConv / torchvision deform_conv2d), `act(dconv(x, offset, mask, w) +
    /// bias)`; inputs: x, w, offset, [bias], [mask]. `offset: [n, 2 * offset_groups * kh * kw, oh, ow]`, `mask:
    /// [n, offset_groups * kh * kw, oh, ow]`; pads are top, left, bottom, right (bottom = top, right = left).
    DeformConv { strides: Vec<usize>, pads: Vec<usize>, dilations: Vec<usize>, groups: usize, offset_groups: usize, act: Act },
    /// `act(x @ w^T + bias)`, `w: [out, in]`; inputs: x, w, [bias]
    Linear { act: Act },
    /// `x * scale[c] + shift[c]` over channel axis 1, optional ReLU; inputs: x, scale, shift
    Affine { relu: bool },
    /// inputs: x, scale, bias, mean, var (only before optimization)
    BatchNorm { eps: f32 },
    Relu,
    LeakyRelu { alpha: f32 },
    Clip { min: f32, max: f32 },
    Sigmoid,
    Tanh,
    Gelu,
    Erf,
    /// x * sigmoid(x)
    Silu,
    HardSigmoid { alpha: f32, beta: f32 },
    /// x * hard_sigmoid(x) with alpha = 1/6, beta = 0.5
    HardSwish,
    MaxPool { kernel: Vec<usize>, strides: Vec<usize>, pads: Vec<usize>, ceil: bool },
    AvgPool { kernel: Vec<usize>, strides: Vec<usize>, pads: Vec<usize>, ceil: bool, count_include_pad: bool },
    GlobalAvgPool,
    /// Mean over `axes` (negative = from the end; empty = all axes).
    ReduceMean { axes: Vec<i64>, keepdims: bool },
    Add,
    Sub,
    Mul,
    Div,
    Concat { axis: i64 },
    Flatten { axis: i64 },
    Reshape { shape: Vec<i64> },
    /// `alpha * op(A) * op(B) + beta * C`; inputs: a, b, [c]
    Gemm { alpha: f32, beta: f32, trans_a: bool, trans_b: bool },
    MatMul,
    Softmax { axis: i64 },
    Identity,
    /// `x[.., start..end, ..]` along `axis` (step 1; bounds clamped like ONNX, negatives from the end)
    Slice { axis: i64, start: i64, end: i64 },
    /// dims permuted: output dim `i` is input dim `perm[i]`
    Transpose { perm: Vec<usize> },
    /// nearest-neighbour upsampling of the last two dims by whole factors (`[fh, fw]`)
    Upsample { scales: Vec<usize> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub op: Op,
    /// Value names; an empty string is an omitted optional input.
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// A model: graph inputs (name, shape; -1 = any size), outputs, nodes in execution order,
/// and named weights.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub inputs: Vec<(String, Vec<i64>)>,
    pub outputs: Vec<String>,
    pub nodes: Vec<Node>,
    pub weights: Vec<(String, Tensor)>,
    pub meta: Vec<(String, String)>,
    /// Weights stored in a low-precision format. `weights` then holds their decoded values
    /// (exactly what the kernels compute with); this keeps the compact form for saving and
    /// for kernels that read it directly.
    pub quant: Vec<(String, std::sync::Arc<crate::kernels::quant::QTensor>)>,
}

impl Graph {
    pub fn quant(&self, name: &str) -> Option<&std::sync::Arc<crate::kernels::quant::QTensor>> {
        self.quant.iter().find(|(n, _)| n == name).map(|(_, q)| q)
    }

    /// Optimize, then store every conv and linear weight in `qt` (biases, scales and other
    /// small tensors stay f32). The returned graph computes with the decoded weights.
    ///
    /// Below 8 bits, the layers that are most sensitive and hold few weights stay in Q8: convs
    /// reading a graph input, layers producing a graph output, and depthwise convs (one
    /// filter per channel, so no averaging of rounding errors).
    pub fn quantized(&self, qt: crate::kernels::quant::QType) -> std::result::Result<Graph, String> {
        use crate::kernels::quant::{QTensor, QType};
        let mut g = opt::optimize(self)?;
        let mut targets: HashMap<String, QType> = HashMap::new();
        let low = matches!(qt, QType::Q4 | QType::Q2 | QType::Q1);
        for n in &g.nodes {
            let sensitive = match &n.op {
                Op::Conv { groups, .. } => g.inputs.iter().any(|(i, _)| *i == n.inputs[0]) || g.outputs.contains(&n.outputs[0]) || (*groups > 1 && g.weight(&n.inputs[1]).is_some_and(|w| w.ndim() > 1 && w.dim(1) == 1)),
                Op::Linear { .. } => g.inputs.iter().any(|(i, _)| *i == n.inputs[0]) || g.outputs.contains(&n.outputs[0]),
                _ => continue,
            };
            targets.insert(n.inputs[1].clone(), if low && sensitive { QType::Q8 } else { qt });
        }
        g.quant.retain(|(n, _)| !targets.contains_key(n));
        for (name, t) in g.weights.iter_mut() {
            if let Some(&qt) = targets.get(name).filter(|_| t.ndim() >= 2) {
                let q = QTensor::quantize(t, qt);
                *t = q.dequantize();
                g.quant.push((name.clone(), std::sync::Arc::new(q)));
            }
        }
        Ok(g)
    }

    pub fn weight(&self, name: &str) -> Option<&Tensor> {
        self.weights.iter().find(|(n, _)| n == name).map(|(_, t)| t)
    }

    /// Structural checks: unique names, every value produced before it is read, op arity and
    /// attribute sanity. Runs on every load and save, so a malformed graph is rejected with
    /// a message instead of failing (or silently misbehaving) mid-inference.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_structure()?;
        self.check_no_nan(|_| true)
    }

    /// No weight in `which` holds a NaN (legal f32, but almost always a broken export). Scanned in parallel, in
    /// pieces of up to 1M values; the first weight in order with a NaN is reported.
    pub(crate) fn check_no_nan(&self, which: impl Fn(&Tensor) -> bool) -> Result<(), String> {
        const PIECE: usize = 1 << 20;
        let mut pieces = Vec::new();
        for (i, (_, t)) in self.weights.iter().enumerate() {
            if which(t) {
                pieces.extend((0..t.numel().div_ceil(PIECE)).map(|k| (i, k * PIECE)));
            }
        }
        let first = std::sync::atomic::AtomicUsize::new(usize::MAX);
        crate::runtime::parallel::parallel_for(pieces.len(), |p| {
            let (i, at) = pieces[p];
            let d = self.weights[i].1.data();
            if d[at..(at + PIECE).min(d.len())].iter().any(|v| v.is_nan()) {
                first.fetch_min(i, std::sync::atomic::Ordering::Relaxed);
            }
        });
        match first.into_inner() {
            usize::MAX => Ok(()),
            i => Err(format!("weight {:?} contains NaN", self.weights[i].0)),
        }
    }

    /// [`Graph::validate`] without looking at weight values: names, references, arities, shapes.
    pub(crate) fn validate_structure(&self) -> Result<(), String> {
        use std::collections::HashSet;
        let mut known: HashSet<&str> = HashSet::new();
        for (n, _) in &self.weights {
            if n.is_empty() || !known.insert(n) {
                return Err(format!("weight name {n:?} is empty or repeated"));
            }
        }
        for (n, d) in &self.inputs {
            if n.is_empty() || !known.insert(n) {
                return Err(format!("input name {n:?} is empty, repeated or also a weight"));
            }
            if d.iter().any(|&x| x < -1 || x == 0) {
                return Err(format!("input {n:?} has bad dims {d:?}"));
            }
        }
        for node in &self.nodes {
            let e = |m: String| Err(format!("{} ({}): {m}", node.name, node.op.name()));
            if node.outputs.len() != 1 || node.outputs[0].is_empty() {
                return e("needs exactly one named output".into());
            }
            for i in &node.inputs {
                if !i.is_empty() && !known.contains(i.as_str()) {
                    return e(format!("reads {i:?} before it is produced"));
                }
            }
            let n = node.inputs.len();
            let (lo, hi) = match &node.op {
                Op::Conv { .. } => (2, 4),
                Op::ConvTranspose { .. } => (2, 3),
                Op::DeformConv { .. } => (3, 5),
                Op::Linear { .. } | Op::Gemm { .. } => (2, 3),
                Op::Affine { .. } => (3, 3),
                Op::BatchNorm { .. } => (5, 5),
                Op::Add | Op::Sub | Op::Mul | Op::Div | Op::MatMul => (2, 2),
                Op::Concat { .. } => (1, 255),
                _ => (1, 1),
            };
            if n < lo || n > hi {
                return e(format!("takes {lo}..={hi} inputs, has {n}"));
            }
            let required = match &node.op {
                Op::Conv { .. } | Op::ConvTranspose { .. } | Op::Linear { .. } | Op::Gemm { .. } => 2,
                Op::DeformConv { .. } => 3,
                _ => n,
            };
            if node.inputs[..required].iter().any(String::is_empty) {
                return e("a required input is empty".into());
            }
            let finite = |v: f32, what: &str| if v.is_finite() { Ok(()) } else { Err(format!("{}: {what} is not finite", node.name)) };
            match &node.op {
                Op::Conv { strides, pads, dilations, groups, act } => {
                    let nd = strides.len();
                    if !(1..=3).contains(&nd) || dilations.len() != nd || !(pads.is_empty() || pads.len() == 2 * nd) {
                        return e(format!("inconsistent strides {strides:?} / pads {pads:?} / dilations {dilations:?}"));
                    }
                    if *groups == 0 || strides.contains(&0) || dilations.contains(&0) {
                        return e("zero stride, dilation or groups".into());
                    }
                    if let Act::LeakyRelu(a) = act {
                        finite(*a, "leaky slope")?;
                    }
                    if n == 4 && node.inputs[2].is_empty() {
                        return e("a residual needs a bias input".into());
                    }
                }
                Op::DeformConv { strides, pads, dilations, groups, offset_groups, act } => {
                    if strides.len() != 2 || dilations.len() != 2 || pads.len() != 4 {
                        return e(format!("deformable conv is 2-d: strides {strides:?} / pads {pads:?} / dilations {dilations:?}"));
                    }
                    if pads[0] != pads[2] || pads[1] != pads[3] {
                        return e(format!("deformable conv needs symmetric pads, got {pads:?}"));
                    }
                    if strides.contains(&0) || dilations.contains(&0) || *groups == 0 || *offset_groups == 0 {
                        return e("zero stride, dilation, groups or offset groups".into());
                    }
                    if let Act::LeakyRelu(a) = act {
                        finite(*a, "leaky slope")?;
                    }
                }
                Op::ConvTranspose { strides, dilations, crop, act } => {
                    if strides.len() != 2 || dilations.len() != 2 || crop.len() != 4 {
                        return e(format!("transposed conv is 2-d: strides {strides:?} / dilations {dilations:?} / crop {crop:?}"));
                    }
                    if strides.contains(&0) || dilations.contains(&0) {
                        return e("zero stride or dilation".into());
                    }
                    if let Act::LeakyRelu(a) = act {
                        finite(*a, "leaky slope")?;
                    }
                }
                Op::MaxPool { kernel, strides, pads, .. } | Op::AvgPool { kernel, strides, pads, .. } => {
                    let nd = kernel.len();
                    if !(1..=3).contains(&nd) || !(strides.is_empty() || strides.len() == nd) || !(pads.is_empty() || pads.len() == 2 * nd) {
                        return e(format!("inconsistent kernel {kernel:?} / strides {strides:?} / pads {pads:?}"));
                    }
                    if kernel.contains(&0) || strides.contains(&0) {
                        return e("zero kernel or stride".into());
                    }
                    if pads.iter().enumerate().any(|(i, &p)| p >= kernel[i % nd]) {
                        return e("padding must be smaller than the kernel".into());
                    }
                }
                Op::Reshape { shape } => {
                    if shape.iter().filter(|&&d| d == -1).count() > 1 || shape.iter().any(|&d| d < -1) {
                        return e(format!("bad shape {shape:?}"));
                    }
                }
                Op::Clip { min, max } => {
                    if min.is_nan() || max.is_nan() || min > max {
                        return e(format!("bad bounds {min}..{max}"));
                    }
                }
                Op::BatchNorm { eps } => finite(*eps, "eps")?,
                Op::LeakyRelu { alpha } => finite(*alpha, "alpha")?,
                Op::HardSigmoid { alpha, beta } => {
                    finite(*alpha, "alpha")?;
                    finite(*beta, "beta")?;
                }
                Op::Gemm { alpha, beta, .. } => {
                    finite(*alpha, "alpha")?;
                    finite(*beta, "beta")?;
                }
                _ => {}
            }
            if !known.insert(&node.outputs[0]) {
                return e(format!("output {:?} is produced twice (or shadows an input/weight)", node.outputs[0]));
            }
        }
        if self.outputs.is_empty() {
            return Err("graph has no outputs".into());
        }
        for o in &self.outputs {
            if !known.contains(o.as_str()) {
                return Err(format!("graph output {o:?} is never produced"));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Text form of ops (used inside .vn files; floats round-trip exactly)
// ---------------------------------------------------------------------------

fn list<T: std::fmt::Display>(v: &[T]) -> String {
    v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

/// Shortest decimal that parses back to exactly the same f32 (Rust's `{:?}` guarantee).
fn fl(x: f32) -> String {
    format!("{x:?}")
}

impl Op {
    pub fn name(&self) -> &'static str {
        match self {
            Op::Conv { .. } => "Conv",
            Op::ConvTranspose { .. } => "ConvTranspose",
            Op::DeformConv { .. } => "DeformConv",
            Op::Linear { .. } => "Linear",
            Op::Affine { .. } => "Affine",
            Op::BatchNorm { .. } => "BatchNorm",
            Op::Relu => "Relu",
            Op::LeakyRelu { .. } => "LeakyRelu",
            Op::Clip { .. } => "Clip",
            Op::Sigmoid => "Sigmoid",
            Op::Tanh => "Tanh",
            Op::Gelu => "Gelu",
            Op::Erf => "Erf",
            Op::Silu => "Silu",
            Op::HardSigmoid { .. } => "HardSigmoid",
            Op::HardSwish => "HardSwish",
            Op::MaxPool { .. } => "MaxPool",
            Op::AvgPool { .. } => "AvgPool",
            Op::GlobalAvgPool => "GlobalAvgPool",
            Op::ReduceMean { .. } => "ReduceMean",
            Op::Add => "Add",
            Op::Sub => "Sub",
            Op::Mul => "Mul",
            Op::Div => "Div",
            Op::Concat { .. } => "Concat",
            Op::Flatten { .. } => "Flatten",
            Op::Reshape { .. } => "Reshape",
            Op::Gemm { .. } => "Gemm",
            Op::MatMul => "MatMul",
            Op::Softmax { .. } => "Softmax",
            Op::Identity => "Identity",
            Op::Slice { .. } => "Slice",
            Op::Transpose { .. } => "Transpose",
            Op::Upsample { .. } => "Upsample",
        }
    }

    /// `Name key=value ...` (for plans and error messages)
    pub fn to_text(&self) -> String {
        let mut s = self.name().to_string();
        let w = &mut s;
        match self {
            Op::Conv { strides, pads, dilations, groups, act } => {
                let _ = write!(w, " s={} p={} d={} g={groups} act={act:?}", list(strides), list(pads), list(dilations));
            }
            Op::DeformConv { strides, pads, dilations, groups, offset_groups, act } => {
                let _ = write!(w, " s={} p={} d={} g={groups} og={offset_groups} act={act:?}", list(strides), list(pads), list(dilations));
            }
            Op::ConvTranspose { strides, dilations, crop, act } => {
                let _ = write!(w, " s={} d={} crop={crop:?} act={act:?}", list(strides), list(dilations));
            }
            Op::Linear { act } => {
                let _ = write!(w, " act={act:?}");
            }
            Op::Affine { relu } => {
                let _ = write!(w, " relu={relu}");
            }
            Op::BatchNorm { eps } => {
                let _ = write!(w, " eps={}", fl(*eps));
            }
            Op::LeakyRelu { alpha } => {
                let _ = write!(w, " a={}", fl(*alpha));
            }
            Op::Clip { min, max } => {
                let _ = write!(w, " lo={} hi={}", fl(*min), fl(*max));
            }
            Op::HardSigmoid { alpha, beta } => {
                let _ = write!(w, " a={} b={}", fl(*alpha), fl(*beta));
            }
            Op::MaxPool { kernel, strides, pads, ceil } => {
                let _ = write!(w, " k={} s={} p={} ceil={}", list(kernel), list(strides), list(pads), *ceil as u8);
            }
            Op::AvgPool { kernel, strides, pads, ceil, count_include_pad } => {
                let _ = write!(w, " k={} s={} p={} ceil={} incl={}", list(kernel), list(strides), list(pads), *ceil as u8, *count_include_pad as u8);
            }
            Op::Concat { axis } | Op::Flatten { axis } | Op::Softmax { axis } => {
                let _ = write!(w, " axis={axis}");
            }
            Op::Reshape { shape } => {
                let _ = write!(w, " shape={}", list(shape));
            }
            Op::Slice { axis, start, end } => {
                let _ = write!(w, " axis={axis} start={start} end={end}");
            }
            Op::Transpose { perm } => {
                let _ = write!(w, " perm={}", list(perm));
            }
            Op::Upsample { scales } => {
                let _ = write!(w, " scales={}", list(scales));
            }
            Op::ReduceMean { axes, keepdims } => {
                let _ = write!(w, " axes={} keep={}", list(axes), *keepdims as u8);
            }
            Op::Gemm { alpha, beta, trans_a, trans_b } => {
                let _ = write!(w, " alpha={} beta={} ta={} tb={}", fl(*alpha), fl(*beta), *trans_a as u8, *trans_b as u8);
            }
            _ => {}
        }
        s
    }
}

