//! ONNX import: a minimal protobuf reader (no dependencies) and a lowering of the ONNX ops
//! CNNs use into [`Graph`]. Shape-computing subgraphs (`Shape -> Gather -> Concat ->
//! Reshape`, `Constant`, ...) are evaluated at import time when their inputs are constant.

use super::{Graph, Node, Op};
use crate::tensor::Tensor;
use std::collections::HashMap;

type Result<T> = std::result::Result<T, String>;

// ---------------------------------------------------------------------------
// protobuf wire format
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Val<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

fn varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*p).ok_or("truncated varint")?;
        *p += 1;
        v |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err("varint too long".into())
}

/// All (field number, value) pairs of a message.
fn fields(b: &[u8]) -> Result<Vec<(u32, Val<'_>)>> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < b.len() {
        let key = varint(b, &mut p)?;
        let (field, wire) = ((key >> 3) as u32, key & 7);
        let v = match wire {
            0 => Val::Varint(varint(b, &mut p)?),
            1 => {
                let s = b.get(p..p + 8).ok_or("truncated fixed64")?;
                p += 8;
                Val::Fixed64(u64::from_le_bytes(s.try_into().unwrap()))
            }
            2 => {
                let n = varint(b, &mut p)? as usize;
                let s = b.get(p..p.checked_add(n).ok_or("overflow")?).ok_or("truncated length-delimited field")?;
                p += n;
                Val::Bytes(s)
            }
            5 => {
                let s = b.get(p..p + 4).ok_or("truncated fixed32")?;
                p += 4;
                Val::Fixed32(u32::from_le_bytes(s.try_into().unwrap()))
            }
            w => return Err(format!("unsupported protobuf wire type {w}")),
        };
        out.push((field, v));
    }
    Ok(out)
}

fn string(v: Val) -> String {
    match v {
        Val::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
        _ => String::new(),
    }
}

/// Repeated int64 (packed or not).
fn ints(fs: &[(u32, Val)], field: u32) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    for (f, v) in fs {
        if *f != field {
            continue;
        }
        match v {
            Val::Varint(x) => out.push(*x as i64),
            Val::Bytes(b) => {
                let mut p = 0;
                while p < b.len() {
                    out.push(varint(b, &mut p)? as i64);
                }
            }
            _ => return Err("bad int field".into()),
        }
    }
    Ok(out)
}

fn floats(fs: &[(u32, Val)], field: u32) -> Vec<f32> {
    let mut out = Vec::new();
    for (f, v) in fs {
        if *f != field {
            continue;
        }
        match v {
            Val::Fixed32(x) => out.push(f32::from_bits(*x)),
            Val::Bytes(b) => out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()))),
            _ => {}
        }
    }
    out
}

fn doubles(fs: &[(u32, Val)], field: u32) -> Vec<f64> {
    let mut out = Vec::new();
    for (f, v) in fs {
        if *f != field {
            continue;
        }
        match v {
            Val::Fixed64(x) => out.push(f64::from_bits(*x)),
            Val::Bytes(b) => out.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()))),
            _ => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// ONNX messages
// ---------------------------------------------------------------------------

/// A constant: float tensors become weights; integer tensors drive shapes and axes.
#[derive(Clone, Debug)]
enum Const {
    F(Tensor),
    I(Vec<usize>, Vec<i64>),
}

impl Const {
    fn ints(&self) -> Vec<i64> {
        match self {
            Const::I(_, v) => v.clone(),
            Const::F(t) => t.data().iter().map(|&x| x as i64).collect(),
        }
    }
    fn dims(&self) -> Vec<usize> {
        match self {
            Const::I(d, _) => d.clone(),
            Const::F(t) => t.dims().to_vec(),
        }
    }
    fn scalar_f32(&self) -> f32 {
        match self {
            Const::F(t) => t.data()[0],
            Const::I(_, v) => v[0] as f32,
        }
    }
}

fn tensor(b: &[u8]) -> Result<(String, Const)> {
    let fs = fields(b)?;
    let mut name = String::new();
    let mut dtype = 1;
    let mut raw: Option<&[u8]> = None;
    for (f, v) in &fs {
        match (*f, *v) {
            (8, v) => name = string(v),
            (2, Val::Varint(d)) => dtype = d,
            (9, Val::Bytes(r)) => raw = Some(r),
            (14, Val::Varint(1)) => return Err(format!("tensor {name}: external data is not supported (save the model as a single file)")),
            _ => {}
        }
    }
    let dims: Vec<usize> = ints(&fs, 1)?.into_iter().map(|d| d as usize).collect();
    let n: usize = dims.iter().product();
    let c = match dtype {
        // FLOAT
        1 => {
            let data: Vec<f32> = match raw {
                Some(r) => r.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                None => floats(&fs, 4),
            };
            if data.len() != n {
                return Err(format!("tensor {name}: {} values for shape {dims:?}", data.len()));
            }
            Const::F(Tensor::from_vec(data, dims.clone()))
        }
        // DOUBLE
        11 => {
            let data: Vec<f64> = match raw {
                Some(r) => r.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
                None => doubles(&fs, 10),
            };
            Const::F(Tensor::from_vec(data.into_iter().map(|x| x as f32).collect(), dims.clone()))
        }
        // INT64, INT32, INT8/16, UINT8, BOOL
        7 | 6 | 2 | 3 | 4 | 5 | 9 => {
            let width = match dtype {
                7 => 8,
                6 => 4,
                4 | 5 => 2,
                _ => 1,
            };
            let data: Vec<i64> = match raw {
                Some(r) => r
                    .chunks_exact(width)
                    .map(|c| match (dtype, width) {
                        (_, 8) => i64::from_le_bytes(c.try_into().unwrap()),
                        (_, 4) => i32::from_le_bytes(c.try_into().unwrap()) as i64,
                        (5, 2) => i16::from_le_bytes(c.try_into().unwrap()) as i64,
                        (4, 2) => u16::from_le_bytes(c.try_into().unwrap()) as i64,
                        (3, 1) => c[0] as i8 as i64,
                        _ => c[0] as i64,
                    })
                    .collect(),
                None => {
                    let mut v = ints(&fs, 7)?;
                    v.extend(ints(&fs, 5)?);
                    v
                }
            };
            if data.len() != n {
                return Err(format!("tensor {name}: {} values for shape {dims:?}", data.len()));
            }
            Const::I(dims, data)
        }
        d => return Err(format!("tensor {name}: data type {d} is not supported (float32 models only)")),
    };
    Ok((name, c))
}

#[derive(Default, Debug, Clone)]
struct Attr {
    f: Option<f32>,
    i: Option<i64>,
    s: Option<String>,
    t: Option<Const>,
    floats: Vec<f32>,
    ints: Vec<i64>,
}

struct ONode {
    name: String,
    op: String,
    domain: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    attrs: HashMap<String, Attr>,
}

fn node(b: &[u8]) -> Result<ONode> {
    let fs = fields(b)?;
    let mut n = ONode { name: String::new(), op: String::new(), domain: String::new(), inputs: vec![], outputs: vec![], attrs: HashMap::new() };
    for (f, v) in &fs {
        match f {
            1 => n.inputs.push(string(*v)),
            2 => n.outputs.push(string(*v)),
            3 => n.name = string(*v),
            4 => n.op = string(*v),
            7 => n.domain = string(*v),
            5 => {
                let Val::Bytes(ab) = v else { continue };
                let afs = fields(ab)?;
                let mut a = Attr::default();
                let mut name = String::new();
                for (af, av) in &afs {
                    match (*af, *av) {
                        (1, v) => name = string(v),
                        (2, Val::Fixed32(x)) => a.f = Some(f32::from_bits(x)),
                        (3, Val::Varint(x)) => a.i = Some(x as i64),
                        (4, v) => a.s = Some(string(v)),
                        (5, Val::Bytes(t)) => a.t = Some(tensor(t)?.1),
                        _ => {}
                    }
                }
                a.floats = floats(&afs, 7);
                a.ints = ints(&afs, 8)?;
                n.attrs.insert(name, a);
            }
            _ => {}
        }
    }
    Ok(n)
}

fn value_info(b: &[u8]) -> Result<(String, Vec<i64>)> {
    let fs = fields(b)?;
    let mut name = String::new();
    let mut dims = Vec::new();
    for (f, v) in &fs {
        match (*f, *v) {
            (1, v) => name = string(v),
            (2, Val::Bytes(tp)) => {
                for (tf, tv) in fields(tp)? {
                    let (1, Val::Bytes(tt)) = (tf, tv) else { continue };
                    for (sf, sv) in fields(tt)? {
                        let (2, Val::Bytes(shape)) = (sf, sv) else { continue };
                        for (df, dv) in fields(shape)? {
                            let (1, Val::Bytes(dim)) = (df, dv) else { continue };
                            let mut d = -1;
                            for (xf, xv) in fields(dim)? {
                                if let (1, Val::Varint(x)) = (xf, xv) {
                                    d = x as i64;
                                }
                            }
                            dims.push(d);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok((name, dims))
}

// ---------------------------------------------------------------------------
// Lowering
// ---------------------------------------------------------------------------

struct Ctx {
    consts: HashMap<String, Const>,
    /// Known shapes of runtime values (from the graph inputs and value_info), for Shape ops.
    shapes: HashMap<String, Vec<i64>>,
    /// Runtime aliases (Identity/Dropout/no-op Reshape outputs -> their input).
    alias: HashMap<String, String>,
    opset: i64,
    g: Graph,
}

impl Ctx {
    fn name(&self, v: &str) -> String {
        let mut v = v.to_string();
        while let Some(a) = self.alias.get(&v) {
            v = a.clone();
        }
        v
    }
    fn konst(&self, v: &str) -> Option<&Const> {
        self.consts.get(&self.name(v))
    }
}

fn attr_ints(n: &ONode, k: &str) -> Vec<i64> {
    n.attrs.get(k).map(|a| a.ints.clone()).unwrap_or_default()
}
fn attr_i(n: &ONode, k: &str, d: i64) -> i64 {
    n.attrs.get(k).and_then(|a| a.i).unwrap_or(d)
}
fn attr_f(n: &ONode, k: &str, d: f32) -> f32 {
    n.attrs.get(k).and_then(|a| a.f).unwrap_or(d)
}
fn us(v: Vec<i64>) -> Result<Vec<usize>> {
    v.into_iter().map(|x| usize::try_from(x).map_err(|_| format!("negative value {x}"))).collect()
}

fn check_auto_pad(n: &ONode) -> Result<()> {
    match n.attrs.get("auto_pad").and_then(|a| a.s.clone()).as_deref() {
        None | Some("NOTSET") | Some("VALID") | Some("") => Ok(()),
        Some(p) => Err(format!("{}: auto_pad={p} is not supported yet (export with explicit pads)", n.name)),
    }
}

/// Evaluate an op on constant integer inputs (shape arithmetic).
fn fold_int(ctx: &Ctx, n: &ONode) -> Option<Const> {
    let k = |i: usize| n.inputs.get(i).filter(|s| !s.is_empty()).and_then(|s| ctx.konst(s));
    match n.op.as_str() {
        "Shape" => {
            let s: Vec<i64> = match k(0) {
                Some(c) => c.dims().iter().map(|&d| d as i64).collect(),
                None => ctx.shapes.get(&ctx.name(&n.inputs[0]))?.clone(),
            };
            if s.iter().any(|&d| d < 0) {
                return None;
            }
            let start = attr_i(n, "start", 0);
            let end = attr_i(n, "end", s.len() as i64);
            let norm = |x: i64| (if x < 0 { x + s.len() as i64 } else { x }).clamp(0, s.len() as i64) as usize;
            let v = s[norm(start)..norm(end).max(norm(start))].to_vec();
            Some(Const::I(vec![v.len()], v))
        }
        "Gather" => {
            let (d, idx) = (k(0)?, k(1)?);
            let data = d.ints();
            if d.dims().len() != 1 {
                return None;
            }
            let v: Vec<i64> = idx.ints().iter().map(|&i| data[if i < 0 { (i + data.len() as i64) as usize } else { i as usize }]).collect();
            Some(Const::I(idx.dims(), v))
        }
        "Unsqueeze" | "Squeeze" => {
            let c = k(0)?;
            let v = c.ints();
            Some(Const::I(if v.len() == 1 && n.op == "Unsqueeze" { vec![1] } else { vec![v.len()] }, v))
        }
        "Concat" => {
            let mut v = Vec::new();
            for i in 0..n.inputs.len() {
                v.extend(k(i)?.ints());
            }
            Some(Const::I(vec![v.len()], v))
        }
        "Cast" => {
            let c = k(0)?;
            match (c, attr_i(n, "to", 1)) {
                (Const::F(t), 7 | 6) => Some(Const::I(t.dims().to_vec(), t.data().iter().map(|&x| x as i64).collect())),
                (Const::I(d, v), 1) => Some(Const::F(Tensor::from_vec(v.iter().map(|&x| x as f32).collect(), d.clone()))),
                (c, _) => Some(c.clone()),
            }
        }
        "Mul" | "Add" | "Sub" | "Div" => {
            let (Const::I(da, a), Const::I(db, b)) = (k(0)?, k(1)?) else { return None };
            let len = a.len().max(b.len());
            if !(a.len() == len || a.len() == 1) || !(b.len() == len || b.len() == 1) {
                return None;
            }
            let v: Vec<i64> = (0..len)
                .map(|i| {
                    let (x, y) = (a[i % a.len()], b[i % b.len()]);
                    match n.op.as_str() {
                        "Mul" => x * y,
                        "Add" => x + y,
                        "Sub" => x - y,
                        _ => x.checked_div(y).unwrap_or(0),
                    }
                })
                .collect();
            Some(Const::I(if da.len() >= db.len() { da.clone() } else { db.clone() }, v))
        }
        _ => None,
    }
}

fn lower(ctx: &mut Ctx, n: &ONode) -> Result<()> {
    if !(n.domain.is_empty() || n.domain == "ai.onnx") {
        return Err(format!("{}: custom-domain op {}::{} is not supported", n.name, n.domain, n.op));
    }
    if n.op == "Constant" {
        let a = n.attrs.get("value").and_then(|a| a.t.clone());
        let c = match (a, n.attrs.get("value_float"), n.attrs.get("value_ints"), n.attrs.get("value_floats"), n.attrs.get("value_int")) {
            (Some(t), ..) => t,
            (_, Some(f), ..) => Const::F(Tensor::from_vec(vec![f.f.unwrap_or(0.0)], vec![])),
            (_, _, Some(i), ..) => Const::I(vec![i.ints.len()], i.ints.clone()),
            (_, _, _, Some(f), _) => Const::F(Tensor::from_vec(f.floats.clone(), vec![f.floats.len()])),
            (_, _, _, _, Some(i)) => Const::I(vec![], vec![i.i.unwrap_or(0)]),
            _ => return Err(format!("{}: unsupported Constant", n.name)),
        };
        ctx.consts.insert(n.outputs[0].clone(), c);
        return Ok(());
    }
    if let Some(c) = fold_int(ctx, n) {
        ctx.consts.insert(n.outputs[0].clone(), c);
        return Ok(());
    }
    let ins: Vec<String> = n.inputs.iter().map(|i| if i.is_empty() { String::new() } else { ctx.name(i) }).collect();
    let out = n.outputs[0].clone();
    let k = |i: usize| ins.get(i).filter(|s| !s.is_empty()).and_then(|s| ctx.consts.get(s));
    let alias = |ctx: &mut Ctx, from: &str| {
        ctx.alias.insert(out.clone(), from.to_string());
        if let Some(s) = ctx.shapes.get(from).cloned() {
            ctx.shapes.insert(out.clone(), s);
        }
    };
    let push = |ctx: &mut Ctx, name: String, op: Op, inputs: Vec<String>, out: String| {
        ctx.g.nodes.push(Node { name, op, inputs, outputs: vec![out] });
    };
    let ints_of = |i: usize| -> Option<Vec<i64>> { k(i).map(|c| c.ints()) };
    match n.op.as_str() {
        "Split" => {
            // one Slice per output
            let axis = attr_i(n, "axis", 0);
            let sizes = match ints_of(1) {
                Some(v) => v,
                None if !attr_ints(n, "split").is_empty() => attr_ints(n, "split"),
                None => {
                    let d = ctx.shapes.get(&ins[0]).cloned().ok_or_else(|| format!("{}: Split into equal parts of an input of unknown shape", n.name))?;
                    let r = if axis < 0 { axis + d.len() as i64 } else { axis } as usize;
                    let parts = n.outputs.len() as i64;
                    if d.get(r).copied().unwrap_or(-1) <= 0 || d[r] % parts != 0 {
                        return Err(format!("{}: Split of dim {:?} into {parts} equal parts", n.name, d.get(r)));
                    }
                    vec![d[r] / parts; n.outputs.len()]
                }
            };
            if sizes.len() != n.outputs.len() {
                return Err(format!("{}: {} split sizes for {} outputs", n.name, sizes.len(), n.outputs.len()));
            }
            let mut start = 0i64;
            for (o, sz) in n.outputs.iter().zip(&sizes) {
                if !o.is_empty() {
                    push(ctx, format!("{}#{o}", n.name), Op::Slice { axis, start, end: start + sz }, vec![ins[0].clone()], o.clone());
                }
                start += sz;
            }
            return Ok(());
        }
        "Slice" => {
            let (starts, ends) = (ints_of(1).ok_or(format!("{}: Slice starts must be constant", n.name))?, ints_of(2).ok_or(format!("{}: Slice ends must be constant", n.name))?);
            let axes = ints_of(3).unwrap_or_else(|| (0..starts.len() as i64).collect());
            if let Some(steps) = ints_of(4) {
                if steps.iter().any(|&s| s != 1) {
                    return Err(format!("{}: Slice steps {steps:?} (only 1 is supported yet)", n.name));
                }
            }
            // one Slice node per axis, chained
            let mut cur = ins[0].clone();
            for (j, ((&a, &s), &e)) in axes.iter().zip(&starts).zip(&ends).enumerate() {
                let o = if j + 1 == axes.len() { out.clone() } else { format!("{out}#{j}") };
                push(ctx, if j + 1 == axes.len() { n.name.clone() } else { format!("{}#{j}", n.name) }, Op::Slice { axis: a, start: s, end: e }, vec![cur], o.clone());
                cur = o;
            }
            return Ok(());
        }
        _ => {}
    }
    let op = match n.op.as_str() {
        "Transpose" => {
            let perm = attr_ints(n, "perm");
            if perm.is_empty() {
                return Err(format!("{}: Transpose without perm", n.name));
            }
            Op::Transpose { perm: us(perm)? }
        }
        "Resize" | "Upsample" => {
            let s = |k: &str| n.attrs.get(k).and_then(|a| a.s.clone());
            if s("mode").as_deref().unwrap_or("nearest") != "nearest" {
                return Err(format!("{}: Resize mode {:?} (only nearest is supported yet)", n.name, s("mode")));
            }
            // whole factors with asymmetric/floor (or half_pixel/round_prefer_floor: the same for whole factors)
            let scales: Vec<f32> = match k(if n.op == "Upsample" { 1 } else { 2 }) {
                Some(Const::F(t)) if t.numel() > 0 => t.data().to_vec(),
                _ => return Err(format!("{}: Resize needs constant scales", n.name)),
            };
            if scales.len() < 3 || scales[..scales.len() - 2].iter().any(|&f| f != 1.0) || scales.iter().any(|&f| f < 1.0 || f.fract() != 0.0) {
                return Err(format!("{}: Resize scales {scales:?} (only whole factors on the last two dims are supported yet)", n.name));
            }
            let ins0 = ins[0].clone();
            push(ctx, n.name.clone(), Op::Upsample { scales: scales[scales.len() - 2..].iter().map(|&f| f as usize).collect() }, vec![ins0], out);
            return Ok(());
        }
        "Conv" => {
            check_auto_pad(n)?;
            Op::Conv { strides: us(attr_ints(n, "strides"))?, pads: us(attr_ints(n, "pads"))?, dilations: us(attr_ints(n, "dilations"))?, groups: attr_i(n, "group", 1) as usize, act: super::Act::None }
        }
        "DeformConv" => {
            let two = |v: Vec<i64>, d: i64, len: usize| -> Result<Vec<usize>> {
                let v = if v.is_empty() { vec![d; len] } else { v };
                if v.len() != len || v.iter().any(|&x| x < 0) {
                    return Err(format!("{}: DeformConv is supported in 2-d only", n.name));
                }
                Ok(v.into_iter().map(|x| x as usize).collect())
            };
            let pads = two(attr_ints(n, "pads"), 0, 4)?;
            if pads[0] != pads[2] || pads[1] != pads[3] {
                return Err(format!("{}: DeformConv with asymmetric pads {pads:?} is not supported", n.name));
            }
            Op::DeformConv { strides: two(attr_ints(n, "strides"), 1, 2)?, pads, dilations: two(attr_ints(n, "dilations"), 1, 2)?, groups: attr_i(n, "group", 1) as usize, offset_groups: attr_i(n, "offset_group", 1) as usize, act: super::Act::None }
        }
        "ConvTranspose" => {
            check_auto_pad(n)?;
            if attr_i(n, "group", 1) != 1 {
                return Err(format!("{}: grouped ConvTranspose is not supported yet", n.name));
            }
            if n.attrs.contains_key("output_shape") {
                return Err(format!("{}: ConvTranspose with output_shape is not supported yet (give pads instead)", n.name));
            }
            let two = |v: Vec<i64>, d: i64| -> Result<Vec<i64>> {
                match v.len() {
                    0 => Ok(vec![d, d]),
                    2 => Ok(v),
                    _ => Err(format!("{}: ConvTranspose is supported in 2-d only", n.name)),
                }
            };
            let (s, d, op) = (two(attr_ints(n, "strides"), 1)?, two(attr_ints(n, "dilations"), 1)?, two(attr_ints(n, "output_padding"), 0)?);
            let pads = attr_ints(n, "pads");
            let pads = if pads.is_empty() { vec![0; 4] } else { pads };
            if pads.len() != 4 || pads.iter().chain(&op).chain(&s).chain(&d).any(|&v| v < 0) || s.contains(&0) || d.contains(&0) {
                return Err(format!("{}: bad ConvTranspose attributes", n.name));
            }
            Op::ConvTranspose { strides: us(s)?, dilations: us(d)?, crop: vec![pads[0], pads[1], pads[2] - op[0], pads[3] - op[1]], act: super::Act::None }
        }
        "BatchNormalization" => Op::BatchNorm { eps: attr_f(n, "epsilon", 1e-5) },
        "Relu" => Op::Relu,
        "LeakyRelu" => Op::LeakyRelu { alpha: attr_f(n, "alpha", 0.01) },
        "Clip" => {
            let (lo, hi) = if ctx.opset >= 11 {
                (k(1).map_or(f32::NEG_INFINITY, Const::scalar_f32), k(2).map_or(f32::INFINITY, Const::scalar_f32))
            } else {
                (attr_f(n, "min", f32::NEG_INFINITY), attr_f(n, "max", f32::INFINITY))
            };
            if (ins.len() > 1 && !ins[1].is_empty() && k(1).is_none()) || (ins.len() > 2 && !ins[2].is_empty() && k(2).is_none()) {
                return Err(format!("{}: Clip bounds must be constant", n.name));
            }
            Op::Clip { min: lo, max: hi }
        }
        "Sigmoid" => Op::Sigmoid,
        "Tanh" => Op::Tanh,
        "Erf" => Op::Erf,
        "Gelu" => match n.attrs.get("approximate").and_then(|a| a.s.clone()).as_deref() {
            None | Some("none") => Op::Gelu,
            Some(a) => return Err(format!("{}: Gelu approximate={a} is not supported", n.name)),
        },
        "HardSigmoid" => Op::HardSigmoid { alpha: attr_f(n, "alpha", 0.2), beta: attr_f(n, "beta", 0.5) },
        "HardSwish" => Op::HardSwish,
        "MaxPool" => {
            check_auto_pad(n)?;
            if attr_ints(n, "dilations").iter().any(|&d| d != 1) {
                return Err(format!("{}: dilated max-pool is not supported", n.name));
            }
            if n.outputs.len() > 1 && !n.outputs[1].is_empty() {
                return Err(format!("{}: max-pool indices output is not supported", n.name));
            }
            Op::MaxPool { kernel: us(attr_ints(n, "kernel_shape"))?, strides: us(attr_ints(n, "strides"))?, pads: us(attr_ints(n, "pads"))?, ceil: attr_i(n, "ceil_mode", 0) != 0 }
        }
        "AveragePool" => {
            check_auto_pad(n)?;
            Op::AvgPool { kernel: us(attr_ints(n, "kernel_shape"))?, strides: us(attr_ints(n, "strides"))?, pads: us(attr_ints(n, "pads"))?, ceil: attr_i(n, "ceil_mode", 0) != 0, count_include_pad: attr_i(n, "count_include_pad", 0) != 0 }
        }
        "GlobalAveragePool" => Op::GlobalAvgPool,
        "ReduceMean" => {
            // axes: an attribute up to opset 17, an optional constant input from opset 18
            let axes = match k(1) {
                Some(c) => c.ints(),
                None if ins.len() > 1 && !ins[1].is_empty() => return Err(format!("{}: ReduceMean axes must be constant", n.name)),
                None => attr_ints(n, "axes"),
            };
            if axes.is_empty() && attr_i(n, "noop_with_empty_axes", 0) != 0 {
                alias(ctx, &ins[0]);
                return Ok(());
            }
            ctx.g.nodes.push(Node { name: n.name.clone(), op: Op::ReduceMean { axes, keepdims: attr_i(n, "keepdims", 1) != 0 }, inputs: vec![ins[0].clone()], outputs: vec![out] });
            return Ok(());
        }
        "Add" => Op::Add,
        "Sub" => Op::Sub,
        "Mul" => Op::Mul,
        "Div" => Op::Div,
        "Concat" => Op::Concat { axis: attr_i(n, "axis", 1) },
        "Flatten" => Op::Flatten { axis: attr_i(n, "axis", 1) },
        "Reshape" => {
            let shape = k(1).ok_or_else(|| format!("{}: Reshape needs a constant shape", n.name))?.ints();
            if attr_i(n, "allowzero", 0) != 0 && shape.contains(&0) {
                return Err(format!("{}: Reshape allowzero is not supported", n.name));
            }
            ctx.g.nodes.push(Node { name: n.name.clone(), op: Op::Reshape { shape }, inputs: vec![ins[0].clone()], outputs: vec![out] });
            return Ok(());
        }
        "Gemm" => Op::Gemm { alpha: attr_f(n, "alpha", 1.0), beta: attr_f(n, "beta", 1.0), trans_a: attr_i(n, "transA", 0) != 0, trans_b: attr_i(n, "transB", 0) != 0 },
        "MatMul" => Op::MatMul,
        "Softmax" => Op::Softmax { axis: attr_i(n, "axis", if ctx.opset >= 13 { -1 } else { 1 }) },
        "Identity" | "Dropout" => {
            alias(ctx, &ins[0]);
            return Ok(());
        }
        other => return Err(format!("{}: ONNX op {other} is not supported yet", n.name)),
    };
    // Constant float inputs become weights.
    for i in &ins {
        if let Some(Const::F(t)) = ctx.consts.get(i) {
            if ctx.g.weight(i).is_none() {
                ctx.g.weights.push((i.clone(), t.clone()));
            }
        }
    }
    let keep = match &op {
        Op::Clip { .. } => 1,
        _ => ins.len(),
    };
    ctx.g.nodes.push(Node { name: if n.name.is_empty() { out.clone() } else { n.name.clone() }, op, inputs: ins[..keep].to_vec(), outputs: vec![out] });
    Ok(())
}

/// Import an ONNX model (`ModelProto` bytes).
pub fn import(bytes: &[u8]) -> Result<Graph> {
    let model = fields(bytes)?;
    let mut graph_b = None;
    let mut opset = 13;
    let mut producer = String::new();
    for (f, v) in &model {
        match (*f, *v) {
            (7, Val::Bytes(g)) => graph_b = Some(g),
            (2, v) => producer = string(v),
            (8, Val::Bytes(os)) => {
                let ofs = fields(os)?;
                let domain = ofs.iter().find(|(f, _)| *f == 1).map(|(_, v)| string(*v)).unwrap_or_default();
                if domain.is_empty() || domain == "ai.onnx" {
                    if let Some((_, Val::Varint(v))) = ofs.iter().find(|(f, _)| *f == 2) {
                        opset = *v as i64;
                    }
                }
            }
            _ => {}
        }
    }
    let gb = graph_b.ok_or("not an ONNX model (no graph)")?;
    let gf = fields(gb)?;
    let mut ctx = Ctx { consts: HashMap::new(), shapes: HashMap::new(), alias: HashMap::new(), opset, g: Graph::default() };
    ctx.g.meta.push(("source".into(), format!("onnx opset {opset}{}", if producer.is_empty() { String::new() } else { format!(", produced by {producer}") })));
    for (f, v) in &gf {
        if let (5, Val::Bytes(t)) = (*f, *v) {
            let (name, c) = tensor(t)?;
            ctx.consts.insert(name, c);
        }
    }
    let mut nodes = Vec::new();
    for (f, v) in &gf {
        match (*f, *v) {
            (1, Val::Bytes(nb)) => nodes.push(node(nb)?),
            (11, Val::Bytes(vi)) => {
                let (name, dims) = value_info(vi)?;
                if !ctx.consts.contains_key(&name) {
                    ctx.shapes.insert(name.clone(), dims.clone());
                    ctx.g.inputs.push((name, dims));
                }
            }
            (13, Val::Bytes(vi)) => {
                let (name, dims) = value_info(vi)?;
                ctx.shapes.insert(name, dims);
            }
            _ => {}
        }
    }
    for n in &nodes {
        lower(&mut ctx, n)?;
    }
    for (f, v) in &gf {
        if let (12, Val::Bytes(vi)) = (*f, *v) {
            let (name, _) = value_info(vi)?;
            let real = ctx.name(&name);
            if real != name {
                // the output is an alias: give it its own Identity node
                ctx.g.nodes.push(Node { name: format!("{name}.identity"), op: Op::Identity, inputs: vec![real], outputs: vec![name.clone()] });
            }
            ctx.g.outputs.push(name);
        }
    }
    // keep only weights that some node reads
    let used: std::collections::HashSet<&String> = ctx.g.nodes.iter().flat_map(|n| n.inputs.iter()).collect();
    let weights = std::mem::take(&mut ctx.g.weights);
    ctx.g.weights = weights.into_iter().filter(|(n, _)| used.contains(n)).collect();
    Ok(ctx.g)
}

pub fn load(path: impl AsRef<std::path::Path>) -> Result<Graph> {
    let b = std::fs::read(path.as_ref()).map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
    import(&b)
}

// ---------------------------------------------------------------------------
// Export: Graph -> ONNX (opset 17)
// ---------------------------------------------------------------------------

/// protobuf writer
mod pb {
    pub fn varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }
    pub fn key(out: &mut Vec<u8>, field: u32, wire: u8) {
        varint(out, ((field as u64) << 3) | wire as u64);
    }
    pub fn int(out: &mut Vec<u8>, field: u32, v: i64) {
        key(out, field, 0);
        varint(out, v as u64);
    }
    pub fn bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
        key(out, field, 2);
        varint(out, b.len() as u64);
        out.extend_from_slice(b);
    }
    pub fn f32(out: &mut Vec<u8>, field: u32, v: f32) {
        key(out, field, 5);
        out.extend_from_slice(&v.to_le_bytes());
    }
}

const OPSET: i64 = 17;

enum A {
    I(i64),
    F(f32),
    Is(Vec<i64>),
    S(String),
}

struct Ex {
    nodes: Vec<Vec<u8>>,
    inits: Vec<Vec<u8>>,
    n: usize,
}

impl Ex {
    fn fresh(&mut self, base: &str) -> String {
        self.n += 1;
        format!("{base}__vn{}", self.n)
    }
    fn node(&mut self, op: &str, name: &str, ins: &[&str], outs: &[&str], attrs: &[(&str, A)]) {
        let mut b = Vec::new();
        for i in ins {
            pb::bytes(&mut b, 1, i.as_bytes());
        }
        for o in outs {
            pb::bytes(&mut b, 2, o.as_bytes());
        }
        pb::bytes(&mut b, 3, name.as_bytes());
        pb::bytes(&mut b, 4, op.as_bytes());
        for (k, v) in attrs {
            let mut a = Vec::new();
            pb::bytes(&mut a, 1, k.as_bytes());
            match v {
                A::I(i) => {
                    pb::int(&mut a, 3, *i);
                    pb::int(&mut a, 20, 2);
                }
                A::F(f) => {
                    pb::f32(&mut a, 2, *f);
                    pb::int(&mut a, 20, 1);
                }
                A::Is(v) => {
                    for &i in v {
                        pb::int(&mut a, 8, i);
                    }
                    pb::int(&mut a, 20, 7);
                }
                A::S(t) => {
                    pb::bytes(&mut a, 4, t.as_bytes());
                    pb::int(&mut a, 20, 3);
                }
            }
            pb::bytes(&mut b, 5, &a);
        }
        self.nodes.push(b);
    }
    fn init_f32(&mut self, name: &str, dims: &[usize], data: &[f32]) {
        let mut t = Vec::new();
        for &d in dims {
            pb::int(&mut t, 1, d as i64);
        }
        pb::int(&mut t, 2, 1);
        pb::bytes(&mut t, 8, name.as_bytes());
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        pb::bytes(&mut t, 9, &raw);
        self.inits.push(t);
    }
    fn init_i64(&mut self, name: &str, data: &[i64]) {
        let mut t = Vec::new();
        pb::int(&mut t, 1, data.len() as i64);
        pb::int(&mut t, 2, 7);
        pb::bytes(&mut t, 8, name.as_bytes());
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        pb::bytes(&mut t, 9, &raw);
        self.inits.push(t);
    }
    fn scalar(&mut self, base: &str, v: f32) -> String {
        let n = self.fresh(base);
        self.init_f32(&n, &[], &[v]);
        n
    }
    /// The fused activation as separate ONNX nodes, `x` -> `out`.
    fn act(&mut self, name: &str, act: super::Act, x: &str, out: &str) {
        use super::Act;
        match act {
            Act::None => self.node("Identity", name, &[x], &[out], &[]),
            Act::Relu => self.node("Relu", name, &[x], &[out], &[]),
            Act::LeakyRelu(a) => self.node("LeakyRelu", name, &[x], &[out], &[("alpha", A::F(a))]),
            Act::Relu6 => {
                let (lo, hi) = (self.scalar(name, 0.0), self.scalar(name, 6.0));
                self.node("Clip", name, &[x, &lo, &hi], &[out], &[]);
            }
        }
    }
}

fn write_value_info(name: &str, dims: Option<&[i64]>) -> Vec<u8> {
    let mut shape = Vec::new();
    if let Some(d) = dims {
        for (i, &x) in d.iter().enumerate() {
            let mut dim = Vec::new();
            if x >= 0 {
                pb::int(&mut dim, 1, x);
            } else {
                pb::bytes(&mut dim, 2, format!("d{i}").as_bytes());
            }
            pb::bytes(&mut shape, 1, &dim);
        }
    }
    let mut tt = Vec::new();
    pb::int(&mut tt, 1, 1);
    if dims.is_some() {
        pb::bytes(&mut tt, 2, &shape);
    }
    let mut ty = Vec::new();
    pb::bytes(&mut ty, 1, &tt);
    let mut vi = Vec::new();
    pb::bytes(&mut vi, 1, name.as_bytes());
    pb::bytes(&mut vi, 2, &ty);
    vi
}

/// Export a graph (fused vanilla ops are expanded back into standard ONNX ops) as an ONNX
/// `ModelProto` (opset 17).
pub fn export(g: &Graph) -> Result<Vec<u8>> {
    g.validate()?;
    // DeformConv exists from opset 19; graphs without it keep opset 17
    let opset = if g.nodes.iter().any(|n| matches!(n.op, Op::DeformConv { .. })) { 19 } else { OPSET };
    let opset_v = opset;
    let mut ex = Ex { nodes: vec![], inits: vec![], n: 0 };
    let wmap: HashMap<&str, &Tensor> = g.weights.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut exported: std::collections::HashSet<String> = Default::default();
    let mut use_w = |ex: &mut Ex, name: &str| {
        if !name.is_empty() && exported.insert(name.to_string()) {
            if let Some(t) = wmap.get(name) {
                ex.init_f32(name, t.dims(), t.data());
            }
        }
    };
    let us = |v: &[usize]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
    for n in &g.nodes {
        let (name, out) = (n.name.as_str(), n.outputs[0].as_str());
        let ins: Vec<&str> = n.inputs.iter().map(String::as_str).collect();
        // weights read directly by the emitted node
        let direct: &[usize] = match &n.op {
            Op::Linear { .. } | Op::Affine { .. } => &[],
            _ => &[0, 1, 2, 3, 4],
        };
        for &i in direct {
            if let Some(v) = ins.get(i) {
                if !(matches!(n.op, Op::Conv { .. }) && i == 3) {
                    use_w(&mut ex, v);
                }
            }
        }
        if let (Op::Conv { .. }, Some(r)) = (&n.op, ins.get(3)) {
            use_w(&mut ex, r);
        }
        match &n.op {
            Op::Conv { strides, pads, dilations, groups, act } => {
                let mut attrs = vec![("strides", A::Is(us(strides))), ("dilations", A::Is(us(dilations))), ("group", A::I(*groups as i64))];
                if !pads.is_empty() {
                    attrs.push(("pads", A::Is(us(pads))));
                }
                let residual = ins.get(3).copied();
                let conv_in: Vec<&str> = ins[..ins.len().min(3)].iter().copied().filter(|s| !s.is_empty()).collect();
                if residual.is_none() && *act == super::Act::None {
                    ex.node("Conv", name, &conv_in, &[out], &attrs);
                    continue;
                }
                let c = ex.fresh(out);
                ex.node("Conv", name, &conv_in, &[&c], &attrs);
                let pre = match residual {
                    Some(r) => {
                        let s = if *act == super::Act::None { out.to_string() } else { ex.fresh(out) };
                        ex.node("Add", &format!("{name}.residual"), &[&c, r], &[&s], &[]);
                        s
                    }
                    None => c,
                };
                if *act != super::Act::None {
                    ex.act(&format!("{name}.act"), *act, &pre, out);
                }
            }
            Op::DeformConv { strides, pads, dilations, groups, offset_groups, act } => {
                let w = wmap.get(ins[1]).ok_or_else(|| format!("{name}: deformable conv weight must be constant"))?;
                let attrs = vec![
                    ("strides", A::Is(us(strides))),
                    ("pads", A::Is(us(pads))),
                    ("dilations", A::Is(us(dilations))),
                    ("group", A::I(*groups as i64)),
                    ("offset_group", A::I(*offset_groups as i64)),
                    ("kernel_shape", A::Is(vec![w.dim(2) as i64, w.dim(3) as i64])),
                ];
                if *act == super::Act::None {
                    ex.node("DeformConv", name, &ins, &[out], &attrs);
                } else {
                    let c = ex.fresh(out);
                    ex.node("DeformConv", name, &ins, &[&c], &attrs);
                    ex.act(&format!("{name}.act"), *act, &c, out);
                }
            }
            Op::ConvTranspose { strides, dilations, crop, act } => {
                if crop[0] < 0 || crop[1] < 0 {
                    return Err(format!("{name}: a negative leading crop has no ONNX form"));
                }
                let pads = vec![crop[0], crop[1], crop[2].max(0), crop[3].max(0)];
                let attrs = vec![("strides", A::Is(us(strides))), ("dilations", A::Is(us(dilations))), ("pads", A::Is(pads)), ("output_padding", A::Is(vec![(-crop[2]).max(0), (-crop[3]).max(0)]))];
                let conv_in: Vec<&str> = ins[..ins.len().min(3)].iter().copied().filter(|s| !s.is_empty()).collect();
                if *act == super::Act::None {
                    ex.node("ConvTranspose", name, &conv_in, &[out], &attrs);
                } else {
                    let c = ex.fresh(out);
                    ex.node("ConvTranspose", name, &conv_in, &[&c], &attrs);
                    ex.act(&format!("{name}.act"), *act, &c, out);
                }
            }
            Op::Linear { act } => {
                let w = wmap.get(ins[1]).ok_or_else(|| format!("{name}: linear weight must be constant"))?;
                let (o, i) = (w.dim(0), w.dim(1));
                let mut wt = vec![0.0f32; o * i];
                for a in 0..o {
                    for b in 0..i {
                        wt[b * o + a] = w.data()[a * i + b];
                    }
                }
                let wn = ex.fresh(&format!("{}.T", ins[1]));
                ex.init_f32(&wn, &[i, o], &wt);
                let has_b = ins.len() > 2 && !ins[2].is_empty();
                let mm = if has_b || *act != super::Act::None { ex.fresh(out) } else { out.to_string() };
                ex.node("MatMul", name, &[ins[0], &wn], &[&mm], &[]);
                let mut cur = mm;
                if has_b {
                    use_w(&mut ex, ins[2]);
                    let s = if *act == super::Act::None { out.to_string() } else { ex.fresh(out) };
                    ex.node("Add", &format!("{name}.bias"), &[&cur, ins[2]], &[&s], &[]);
                    cur = s;
                }
                if *act != super::Act::None {
                    ex.act(&format!("{name}.act"), *act, &cur, out);
                }
            }
            Op::Affine { relu } => {
                let c = wmap.get(ins[1]).ok_or_else(|| format!("{name}: affine scale must be constant"))?.numel();
                use_w(&mut ex, ins[1]);
                use_w(&mut ex, ins[2]);
                let (mean, var) = (ex.fresh(&format!("{name}.mean")), ex.fresh(&format!("{name}.var")));
                ex.init_f32(&mean, &[c], &vec![0.0; c]);
                ex.init_f32(&var, &[c], &vec![1.0; c]);
                // (x - 0) / sqrt(1 + 0) * scale + shift == x * scale + shift exactly
                let y = if *relu { ex.fresh(out) } else { out.to_string() };
                ex.node("BatchNormalization", name, &[ins[0], ins[1], ins[2], &mean, &var], &[&y], &[("epsilon", A::F(0.0))]);
                if *relu {
                    ex.node("Relu", &format!("{name}.relu"), &[&y], &[out], &[]);
                }
            }
            Op::BatchNorm { eps } => ex.node("BatchNormalization", name, &ins, &[out], &[("epsilon", A::F(*eps))]),
            Op::Relu => ex.node("Relu", name, &ins, &[out], &[]),
            Op::LeakyRelu { alpha } => ex.node("LeakyRelu", name, &ins, &[out], &[("alpha", A::F(*alpha))]),
            Op::Clip { min, max } => {
                let (lo, hi) = (ex.scalar(name, *min), ex.scalar(name, *max));
                ex.node("Clip", name, &[ins[0], &lo, &hi], &[out], &[]);
            }
            Op::Sigmoid => ex.node("Sigmoid", name, &ins, &[out], &[]),
            Op::Tanh => ex.node("Tanh", name, &ins, &[out], &[]),
            Op::Erf => ex.node("Erf", name, &ins, &[out], &[]),
            Op::Silu => {
                let s = ex.fresh(out);
                ex.node("Sigmoid", &format!("{name}.sigmoid"), &ins, &[&s], &[]);
                ex.node("Mul", name, &[ins[0], &s], &[out], &[]);
            }
            Op::Gelu => {
                // x * 0.5 * (1 + erf(x / sqrt(2)))
                let (r2, half, one) = (ex.scalar(name, std::f32::consts::SQRT_2), ex.scalar(name, 0.5), ex.scalar(name, 1.0));
                let (a, b, c, d) = (ex.fresh(out), ex.fresh(out), ex.fresh(out), ex.fresh(out));
                ex.node("Div", &format!("{name}.div"), &[ins[0], &r2], &[&a], &[]);
                ex.node("Erf", &format!("{name}.erf"), &[&a], &[&b], &[]);
                ex.node("Add", &format!("{name}.add"), &[&b, &one], &[&c], &[]);
                ex.node("Mul", &format!("{name}.mul"), &[ins[0], &c], &[&d], &[]);
                ex.node("Mul", name, &[&d, &half], &[out], &[]);
            }
            Op::HardSigmoid { alpha, beta } => ex.node("HardSigmoid", name, &ins, &[out], &[("alpha", A::F(*alpha)), ("beta", A::F(*beta))]),
            Op::HardSwish => ex.node("HardSwish", name, &ins, &[out], &[]),
            Op::MaxPool { kernel, strides, pads, ceil } => {
                let mut attrs = vec![("kernel_shape", A::Is(us(kernel))), ("ceil_mode", A::I(*ceil as i64))];
                if !strides.is_empty() {
                    attrs.push(("strides", A::Is(us(strides))));
                }
                if !pads.is_empty() {
                    attrs.push(("pads", A::Is(us(pads))));
                }
                ex.node("MaxPool", name, &ins, &[out], &attrs);
            }
            Op::AvgPool { kernel, strides, pads, ceil, count_include_pad } => {
                let mut attrs = vec![("kernel_shape", A::Is(us(kernel))), ("ceil_mode", A::I(*ceil as i64)), ("count_include_pad", A::I(*count_include_pad as i64))];
                if !strides.is_empty() {
                    attrs.push(("strides", A::Is(us(strides))));
                }
                if !pads.is_empty() {
                    attrs.push(("pads", A::Is(us(pads))));
                }
                ex.node("AveragePool", name, &ins, &[out], &attrs);
            }
            Op::GlobalAvgPool => ex.node("GlobalAveragePool", name, &ins, &[out], &[]),
            Op::ReduceMean { axes, keepdims } => {
                // axes: an attribute up to opset 17, an input from opset 18
                let mut attrs = vec![("keepdims", A::I(*keepdims as i64))];
                if opset >= 18 {
                    let mut ri = ins.clone();
                    let an;
                    if !axes.is_empty() {
                        an = format!("{name}.axes");
                        ex.init_i64(&an, axes);
                        ri.push(&an);
                    }
                    ex.node("ReduceMean", name, &ri, &[out], &attrs);
                } else {
                    if !axes.is_empty() {
                        attrs.push(("axes", A::Is(axes.clone())));
                    }
                    ex.node("ReduceMean", name, &ins, &[out], &attrs);
                }
            }
            Op::Add => ex.node("Add", name, &ins, &[out], &[]),
            Op::Sub => ex.node("Sub", name, &ins, &[out], &[]),
            Op::Mul => ex.node("Mul", name, &ins, &[out], &[]),
            Op::Div => ex.node("Div", name, &ins, &[out], &[]),
            Op::Concat { axis } => ex.node("Concat", name, &ins, &[out], &[("axis", A::I(*axis))]),
            Op::Flatten { axis } => ex.node("Flatten", name, &ins, &[out], &[("axis", A::I(*axis))]),
            Op::Reshape { shape } => {
                let sn = ex.fresh(&format!("{name}.shape"));
                ex.init_i64(&sn, shape);
                ex.node("Reshape", name, &[ins[0], &sn], &[out], &[]);
            }
            Op::Gemm { alpha, beta, trans_a, trans_b } => {
                let ins: Vec<&str> = ins.into_iter().filter(|s| !s.is_empty()).collect();
                ex.node("Gemm", name, &ins, &[out], &[("alpha", A::F(*alpha)), ("beta", A::F(*beta)), ("transA", A::I(*trans_a as i64)), ("transB", A::I(*trans_b as i64))]);
            }
            Op::MatMul => ex.node("MatMul", name, &ins, &[out], &[]),
            Op::Softmax { axis } => ex.node("Softmax", name, &ins, &[out], &[("axis", A::I(*axis))]),
            Op::Identity => ex.node("Identity", name, &ins, &[out], &[]),
            Op::Slice { axis, start, end } => {
                let (sn, en, an) = (ex.fresh(&format!("{name}.starts")), ex.fresh(&format!("{name}.ends")), ex.fresh(&format!("{name}.axes")));
                ex.init_i64(&sn, &[*start]);
                ex.init_i64(&en, &[*end]);
                ex.init_i64(&an, &[*axis]);
                ex.node("Slice", name, &[ins[0], &sn, &en, &an], &[out], &[]);
            }
            Op::Transpose { perm } => ex.node("Transpose", name, &ins, &[out], &[("perm", A::Is(perm.iter().map(|&p| p as i64).collect()))]),
            Op::Upsample { scales } => {
                let sc = ex.fresh(&format!("{name}.scales"));
                let mut f = vec![1.0f32, 1.0];
                f.extend(scales.iter().map(|&s| s as f32));
                ex.init_f32(&sc, &[f.len()], &f);
                ex.node("Resize", name, &[ins[0], "", &sc], &[out], &[("mode", A::S("nearest".into())), ("coordinate_transformation_mode", A::S("asymmetric".into())), ("nearest_mode", A::S("floor".into()))]);
            }
        }
    }
    let mut graph = Vec::new();
    for n in &ex.nodes {
        pb::bytes(&mut graph, 1, n);
    }
    pb::bytes(&mut graph, 2, b"vanilla");
    for t in &ex.inits {
        pb::bytes(&mut graph, 5, t);
    }
    for (n, d) in &g.inputs {
        pb::bytes(&mut graph, 11, &write_value_info(n, Some(d)));
    }
    for o in &g.outputs {
        pb::bytes(&mut graph, 12, &write_value_info(o, None));
    }
    let mut model = Vec::new();
    pb::int(&mut model, 1, 8); // IR version 8
    pb::bytes(&mut model, 2, b"vanilla-core");
    pb::bytes(&mut model, 3, env!("CARGO_PKG_VERSION").as_bytes());
    pb::bytes(&mut model, 7, &graph);
    let mut opset = Vec::new();
    pb::bytes(&mut opset, 1, b"");
    pb::int(&mut opset, 2, opset_v);
    pb::bytes(&mut model, 8, &opset);
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{exec::Model, export::export as export_nn, Act};
    use crate::nn::{models, Module};
    use crate::tensor::rng::Rng;

    /// vanilla graph -> ONNX bytes -> vanilla graph runs identically (fused ops expanded on
    /// export and fused again on import).
    #[test]
    fn export_import_roundtrip() {
        let m = models::ResNet::cifar(1, 10);
        let mut rng = Rng::new(3);
        m.visit_buffers("", &mut |n, b| {
            let mut t = b.lock().unwrap();
            let c = t.numel();
            *t = if n.ends_with("running_var") { Tensor::rand_uniform([c], 0.5, 2.0, &mut rng) } else { Tensor::randn([c], &mut rng) };
        });
        m.set_training(false);
        let g = crate::graph::opt::optimize(&export_nn(&m, &[-1, 3, 16, 16]).unwrap()).unwrap();
        // add ops the model lacks: gelu, relu6 conv epilogue via clip, silu, reduce-mean, affine
        let back = import(&export(&g).unwrap()).unwrap();
        let x = Tensor::randn([2, 3, 16, 16], &mut rng);
        let (a, b) = (Model::new(&g).unwrap().run1(&x).unwrap(), Model::new(&back).unwrap().run1(&x).unwrap());
        assert!(a.allclose(&b, 1e-6, 1e-6), "max diff {}", a.max_abs_diff(&b));

        let mut w = Tensor::randn([8, 4, 3, 3], &mut rng);
        w.data_mut()[0] = 0.5;
        let node = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, 4, 6, 6])],
            outputs: vec!["y".into()],
            nodes: vec![
                node("c", Op::Conv { strides: vec![1, 1], pads: vec![1, 1, 1, 1], dilations: vec![1, 1], groups: 1, act: Act::Relu6 }, &["x", "w", "b"], "a"),
                node("g", Op::Gelu, &["a"], "g1"),
                node("s", Op::Silu, &["g1"], "s1"),
                node("af", Op::Affine { relu: true }, &["s1", "sc", "sh"], "f1"),
                node("r", Op::ReduceMean { axes: vec![2, 3], keepdims: false }, &["f1"], "m"),
                node("l", Op::Linear { act: Act::LeakyRelu(0.1) }, &["m", "lw", "lb"], "y"),
            ],
            weights: vec![("w".into(), w), ("b".into(), Tensor::randn([8], &mut rng)), ("sc".into(), Tensor::randn([8], &mut rng)), ("sh".into(), Tensor::randn([8], &mut rng)), ("lw".into(), Tensor::randn([5, 8], &mut rng)), ("lb".into(), Tensor::randn([5], &mut rng))],
            meta: vec![],
            quant: vec![],
        };
        let back = import(&export(&g).unwrap()).unwrap();
        let x = Tensor::randn([3, 4, 6, 6], &mut rng);
        let (a, b) = (Model::new(&g).unwrap().run1(&x).unwrap(), Model::new(&back).unwrap().run1(&x).unwrap());
        assert_eq!(a.dims(), &[3, 5]);
        assert!(a.allclose(&b, 1e-5, 1e-6), "max diff {}", a.max_abs_diff(&b));
    }

    #[test]
    fn rejects_garbage() {
        assert!(import(b"").is_err());
        assert!(import(&[0xFF; 64]).is_err());
        assert!(import(&[0x0A, 0x80]).is_err());
    }
}
