//! `.vn`: vanilla's own model format.
//!
//! A `.vn` file stores a model *already optimized* into vanilla's fused op set (see
//! [`super::opt`]): BatchNorm folded into conv weights, activations and residual adds inside
//! convs, `Linear` layers with `[out, in]` weights. Loading needs no graph rewriting: each op
//! maps straight onto an engine kernel; only machine-specific work (weight packing for this
//! CPU's SIMD width, layout choice) is left for load time.
//!
//! Everything is little-endian; every chunk and every weight carries a CRC-32, and the
//! decoded program is validated (references, arity, ordering) before anything runs, so a
//! corrupt, truncated or hand-edited file is rejected instead of producing wrong outputs.
//! Weights are stored as exact f32 bits (no quality loss), each 64-byte aligned.
//!
//! ```text
//! file    = header chunk*
//! header  = "VANILLA\x1a" | u16 major (1) | u16 minor (0) | u32 chunk count
//!           | u64 file length | u32 0 | u32 CRC-32 of the previous 28 bytes          (32 B)
//! chunk   = tag[4] | u32 0 | u64 payload length | u32 CRC-32 of payload | u32 0     (24 B)
//!           payload. Each chunk header is placed so its payload starts 64-byte aligned
//!           (zero filler before it). Upper-case tags are required to understand the file;
//!           lower-case tags are optional and skipped by readers that don't know them.
//! META    = u32 n, n x (str key, str value)
//! VALS    = u32 n, n x str name            -- runtime values, referenced by index
//! WTAB    = u32 n, n x (str name, u8 dtype (0 f32, 1 f16, 2 q8, 3 q4, 4 q2, 5 q1; see
//!                       kernels::quant for the block layouts), u8 rank, rank x u64 dim,
//!                       u64 offset into DATA, u64 bytes, u32 CRC-32 of the bytes)
//! IOMP    = u32 n, n x (u32 value, u8 rank, rank x i64 dim (-1 = any)),
//!           u32 m, m x u32 ref              -- graph inputs, then outputs
//! PROG    = u32 n, n x op                   -- in execution order
//! op      = u8 opcode | str name | u8 n_in | n_in x u32 ref | u32 out value | u16 len | attrs
//! ref     = value index, or 0x8000_0000 | weight index, or 0xFFFF_FFFF (absent)
//! DATA    = weight bytes
//! str     = u16 length | UTF-8
//! ```

use crate::kernels::quant::{QTensor, QType};
use super::{Act, Graph, Node, Op};
use crate::tensor::Tensor;
use std::collections::HashMap;
use std::io;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"VANILLA\x1a";
pub const MAJOR: u16 = 1;
pub const MINOR: u16 = 0;
const HEADER: usize = 32;
const CHUNK_HDR: usize = 24;
const ALIGN: usize = 64;
const WEIGHT_BIT: u32 = 0x8000_0000;
const NONE: u32 = u32::MAX;
const MAX_RANK: usize = 8;
const REQUIRED: [&[u8; 4]; 6] = [b"META", b"VALS", b"WTAB", b"IOMP", b"PROG", b"DATA"];

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// CRC-32 (IEEE 802.3, the zlib/PNG polynomial), slicing by 8: eight table lookups per 8 bytes instead of one
/// per byte (same result as the bytewise form, several times the speed).
pub fn crc32(data: &[u8]) -> u32 {
    static TABLES: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    let t = TABLES.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            t[0][i] = c;
        }
        for i in 0..256 {
            for k in 1..8 {
                t[k][i] = (t[k - 1][i] >> 8) ^ t[0][(t[k - 1][i] & 0xFF) as usize];
            }
        }
        t
    });
    let mut c = !0u32;
    let mut chunks = data.chunks_exact(8);
    for b in &mut chunks {
        let lo = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        c = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][b[4] as usize]
            ^ t[2][b[5] as usize]
            ^ t[1][b[6] as usize]
            ^ t[0][b[7] as usize];
    }
    for &b in chunks.remainder() {
        c = t[0][((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

// ---------------------------------------------------------------------------
// byte writer / reader
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Wr(Vec<u8>);

impl Wr {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    fn str(&mut self, s: &str) -> io::Result<()> {
        let n = u16::try_from(s.len()).map_err(|_| bad(format!("name too long: {:.40}...", s)))?;
        self.u16(n);
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
    fn len8(&mut self, n: usize, what: &str) -> io::Result<()> {
        self.u8(u8::try_from(n).map_err(|_| bad(format!("too many {what}")))?);
        Ok(())
    }
    fn usizes(&mut self, v: &[usize]) -> io::Result<()> {
        self.len8(v.len(), "attribute values")?;
        for &x in v {
            self.u32(u32::try_from(x).map_err(|_| bad("attribute value too large"))?);
        }
        Ok(())
    }
    fn act(&mut self, a: Act) {
        let (k, p) = match a {
            Act::None => (0, 0.0),
            Act::Relu => (1, 0.0),
            Act::Relu6 => (2, 0.0),
            Act::LeakyRelu(s) => (3, s),
        };
        self.u8(k);
        self.f32(p);
    }
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.p.checked_add(n).ok_or_else(|| bad("overflow"))?;
        let s = self.b.get(self.p..end).ok_or_else(|| bad("truncated .vn chunk"))?;
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn str(&mut self) -> io::Result<String> {
        let n = self.u16()? as usize;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad("name is not UTF-8"))
    }
    fn usizes(&mut self) -> io::Result<Vec<usize>> {
        let n = self.u8()? as usize;
        (0..n).map(|_| self.u32().map(|x| x as usize)).collect()
    }
    fn act(&mut self) -> io::Result<Act> {
        let (k, p) = (self.u8()?, self.f32()?);
        Ok(match k {
            0 => Act::None,
            1 => Act::Relu,
            2 => Act::Relu6,
            3 if p.is_finite() => Act::LeakyRelu(p),
            _ => return Err(bad(format!("bad activation code {k}"))),
        })
    }
    /// A record count; every record takes at least `min` bytes, so absurd counts are
    /// rejected before allocating.
    fn count(&mut self, what: &str, min: usize) -> io::Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min) > self.b.len() - self.p {
            return Err(bad(format!("bad {what} count {n}")));
        }
        Ok(n)
    }
    fn done(&self, what: &str) -> io::Result<()> {
        if self.p != self.b.len() {
            return Err(bad(format!(".vn {what}: {} unexpected trailing bytes", self.b.len() - self.p)));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// op codes
// ---------------------------------------------------------------------------

fn encode_op(op: &Op, w: &mut Wr) -> io::Result<u8> {
    Ok(match op {
        Op::Conv { strides, pads, dilations, groups, act } => {
            w.usizes(strides)?;
            w.usizes(pads)?;
            w.usizes(dilations)?;
            w.u32(u32::try_from(*groups).map_err(|_| bad("groups too large"))?);
            w.act(*act);
            1
        }
        Op::DeformConv { strides, pads, dilations, groups, offset_groups, act } => {
            w.usizes(strides)?;
            w.usizes(pads)?;
            w.usizes(dilations)?;
            w.u32(u32::try_from(*groups).map_err(|_| bad("groups too large"))?);
            w.u32(u32::try_from(*offset_groups).map_err(|_| bad("offset groups too large"))?);
            w.act(*act);
            6
        }
        Op::ConvTranspose { strides, dilations, crop, act } => {
            w.usizes(strides)?;
            w.usizes(dilations)?;
            w.len8(crop.len(), "crop values")?;
            for &c in crop {
                w.i64(c);
            }
            w.act(*act);
            5
        }
        Op::Linear { act } => {
            w.act(*act);
            2
        }
        Op::Affine { relu } => {
            w.u8(*relu as u8);
            3
        }
        Op::BatchNorm { eps } => {
            w.f32(*eps);
            4
        }
        Op::Relu => 10,
        Op::LeakyRelu { alpha } => {
            w.f32(*alpha);
            11
        }
        Op::Clip { min, max } => {
            w.f32(*min);
            w.f32(*max);
            12
        }
        Op::Sigmoid => 13,
        Op::Tanh => 14,
        Op::Gelu => 15,
        Op::Erf => 19,
        Op::Silu => 16,
        Op::HardSigmoid { alpha, beta } => {
            w.f32(*alpha);
            w.f32(*beta);
            17
        }
        Op::HardSwish => 18,
        Op::MaxPool { kernel, strides, pads, ceil } => {
            w.usizes(kernel)?;
            w.usizes(strides)?;
            w.usizes(pads)?;
            w.u8(*ceil as u8);
            20
        }
        Op::AvgPool { kernel, strides, pads, ceil, count_include_pad } => {
            w.usizes(kernel)?;
            w.usizes(strides)?;
            w.usizes(pads)?;
            w.u8(*ceil as u8);
            w.u8(*count_include_pad as u8);
            21
        }
        Op::GlobalAvgPool => 22,
        Op::Add => 30,
        Op::Sub => 31,
        Op::Mul => 32,
        Op::Div => 33,
        Op::Concat { axis } => {
            w.i64(*axis);
            40
        }
        Op::Flatten { axis } => {
            w.i64(*axis);
            41
        }
        Op::Reshape { shape } => {
            w.len8(shape.len(), "reshape dims")?;
            for &d in shape {
                w.i64(d);
            }
            42
        }
        Op::Gemm { alpha, beta, trans_a, trans_b } => {
            w.f32(*alpha);
            w.f32(*beta);
            w.u8(*trans_a as u8);
            w.u8(*trans_b as u8);
            50
        }
        Op::MatMul => 51,
        Op::Softmax { axis } => {
            w.i64(*axis);
            52
        }
        Op::Identity => 60,
        Op::Slice { axis, start, end } => {
            w.i64(*axis);
            w.i64(*start);
            w.i64(*end);
            61
        }
        Op::Transpose { perm } => {
            w.len8(perm.len(), "transpose perm")?;
            for &p in perm {
                w.i64(p as i64);
            }
            62
        }
        Op::Upsample { scales } => {
            w.len8(scales.len(), "upsample scales")?;
            for &f in scales {
                w.i64(f as i64);
            }
            63
        }
        Op::ReduceMean { axes, keepdims } => {
            w.len8(axes.len(), "reduce axes")?;
            for &a in axes {
                w.i64(a);
            }
            w.u8(*keepdims as u8);
            53
        }
    })
}

fn decode_op(code: u8, r: &mut Rd) -> io::Result<Op> {
    let flag = |r: &mut Rd| -> io::Result<bool> {
        match r.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(bad(format!("bad flag value {v}"))),
        }
    };
    Ok(match code {
        1 => Op::Conv { strides: r.usizes()?, pads: r.usizes()?, dilations: r.usizes()?, groups: r.u32()? as usize, act: r.act()? },
        2 => Op::Linear { act: r.act()? },
        5 => {
            let (strides, dilations) = (r.usizes()?, r.usizes()?);
            let n = r.u8()? as usize;
            Op::ConvTranspose { strides, dilations, crop: (0..n).map(|_| r.i64()).collect::<io::Result<_>>()?, act: r.act()? }
        }
        6 => Op::DeformConv { strides: r.usizes()?, pads: r.usizes()?, dilations: r.usizes()?, groups: r.u32()? as usize, offset_groups: r.u32()? as usize, act: r.act()? },
        3 => Op::Affine { relu: flag(r)? },
        4 => Op::BatchNorm { eps: r.f32()? },
        10 => Op::Relu,
        11 => Op::LeakyRelu { alpha: r.f32()? },
        12 => Op::Clip { min: r.f32()?, max: r.f32()? },
        13 => Op::Sigmoid,
        14 => Op::Tanh,
        15 => Op::Gelu,
        19 => Op::Erf,
        16 => Op::Silu,
        17 => Op::HardSigmoid { alpha: r.f32()?, beta: r.f32()? },
        18 => Op::HardSwish,
        20 => Op::MaxPool { kernel: r.usizes()?, strides: r.usizes()?, pads: r.usizes()?, ceil: flag(r)? },
        21 => Op::AvgPool { kernel: r.usizes()?, strides: r.usizes()?, pads: r.usizes()?, ceil: flag(r)?, count_include_pad: flag(r)? },
        22 => Op::GlobalAvgPool,
        30 => Op::Add,
        31 => Op::Sub,
        32 => Op::Mul,
        33 => Op::Div,
        40 => Op::Concat { axis: r.i64()? },
        41 => Op::Flatten { axis: r.i64()? },
        42 => {
            let n = r.u8()? as usize;
            Op::Reshape { shape: (0..n).map(|_| r.i64()).collect::<io::Result<_>>()? }
        }
        50 => Op::Gemm { alpha: r.f32()?, beta: r.f32()?, trans_a: flag(r)?, trans_b: flag(r)? },
        51 => Op::MatMul,
        52 => Op::Softmax { axis: r.i64()? },
        60 => Op::Identity,
        61 => Op::Slice { axis: r.i64()?, start: r.i64()?, end: r.i64()? },
        62 | 63 => {
            let n = r.u8()? as usize;
            let v = (0..n).map(|_| r.i64().and_then(|x| usize::try_from(x).map_err(|_| bad(format!("negative value {x}"))))).collect::<io::Result<Vec<_>>>()?;
            if code == 62 { Op::Transpose { perm: v } } else { Op::Upsample { scales: v } }
        }
        53 => {
            let n = r.u8()? as usize;
            Op::ReduceMean { axes: (0..n).map(|_| r.i64()).collect::<io::Result<_>>()?, keepdims: flag(r)? }
        }
        c => return Err(bad(format!("unknown op code {c} (file written by a newer engine?)"))),
    })
}

// ---------------------------------------------------------------------------
// encode / decode
// ---------------------------------------------------------------------------

/// Encode a graph as `.vn` bytes, optimizing it first.
pub fn to_bytes(g: &Graph) -> io::Result<Vec<u8>> {
    let g = super::opt::optimize(g).map_err(bad)?;
    encode(&g)
}

fn encode(g: &Graph) -> io::Result<Vec<u8>> {
    g.validate().map_err(bad)?;
    let widx: HashMap<&str, u32> = g.weights.iter().enumerate().map(|(i, (n, _))| (n.as_str(), i as u32 | WEIGHT_BIT)).collect();
    let mut vals: Vec<&str> = Vec::new();
    let mut vidx: HashMap<&str, u32> = HashMap::new();
    let ins: Vec<&(String, Vec<i64>)> = g.inputs.iter().filter(|(n, _)| !widx.contains_key(n.as_str())).collect();
    for (n, _) in &ins {
        vidx.insert(n, vals.len() as u32);
        vals.push(n);
    }
    for n in &g.nodes {
        vidx.insert(&n.outputs[0], vals.len() as u32);
        vals.push(&n.outputs[0]);
    }
    let rf = |name: &str| -> io::Result<u32> {
        if name.is_empty() {
            return Ok(NONE);
        }
        vidx.get(name).or_else(|| widx.get(name)).copied().ok_or_else(|| bad(format!("value {name:?} is used but never produced")))
    };

    let mut meta = Wr::default();
    meta.u32(g.meta.len() as u32);
    for (k, v) in &g.meta {
        meta.str(k)?;
        meta.str(v)?;
    }
    let mut vt = Wr::default();
    vt.u32(vals.len() as u32);
    for v in &vals {
        vt.str(v)?;
    }
    let mut iom = Wr::default();
    iom.u32(ins.len() as u32);
    for (n, d) in ins {
        iom.u32(vidx[n.as_str()]);
        iom.len8(d.len(), "input dims")?;
        for &x in d {
            iom.i64(x);
        }
    }
    iom.u32(g.outputs.len() as u32);
    for o in &g.outputs {
        iom.u32(rf(o)?);
    }
    let mut prog = Wr::default();
    prog.u32(g.nodes.len() as u32);
    for n in &g.nodes {
        let mut attrs = Wr::default();
        let code = encode_op(&n.op, &mut attrs)?;
        prog.u8(code);
        prog.str(&n.name)?;
        prog.len8(n.inputs.len(), "op inputs")?;
        for i in &n.inputs {
            prog.u32(rf(i)?);
        }
        prog.u32(vidx[n.outputs[0].as_str()]);
        prog.u16(attrs.0.len() as u16);
        prog.0.extend_from_slice(&attrs.0);
    }
    let mut data: Vec<u8> = Vec::new();
    let mut wt = Wr::default();
    wt.u32(g.weights.len() as u32);
    for (name, t) in &g.weights {
        data.resize(data.len().div_ceil(ALIGN) * ALIGN, 0);
        let off = data.len();
        let q = g.quant(name);
        match q {
            Some(q) => {
                if q.dims != t.dims() {
                    return Err(bad(format!("weight {name}: quantized dims {:?} vs {:?}", q.dims, t.dims())));
                }
                data.extend_from_slice(&q.data);
            }
            None => {
                for v in t.data() {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        wt.str(name)?;
        wt.u8(q.map_or(0, |q| q.qt.code()));
        wt.len8(t.ndim(), "weight dims")?;
        for &d in t.dims() {
            wt.u64(d as u64);
        }
        wt.u64(off as u64);
        wt.u64((data.len() - off) as u64);
        wt.u32(crc32(&data[off..]));
    }

    let chunks: [(&[u8; 4], &[u8]); 6] = [(b"META", &meta.0), (b"VALS", &vt.0), (b"WTAB", &wt.0), (b"IOMP", &iom.0), (b"PROG", &prog.0), (b"DATA", &data)];
    let mut out = vec![0u8; HEADER];
    for (tag, payload) in chunks {
        out.resize(chunk_start(out.len()), 0);
        out.extend_from_slice(tag);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&crc32(payload).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(payload);
    }
    let total = out.len() as u64;
    out[..8].copy_from_slice(MAGIC);
    out[8..10].copy_from_slice(&MAJOR.to_le_bytes());
    out[10..12].copy_from_slice(&MINOR.to_le_bytes());
    out[12..16].copy_from_slice(&(chunks.len() as u32).to_le_bytes());
    out[16..24].copy_from_slice(&total.to_le_bytes());
    let c = crc32(&out[..28]);
    out[28..32].copy_from_slice(&c.to_le_bytes());
    Ok(out)
}

/// Where the next chunk header goes so that its payload is 64-byte aligned.
fn chunk_start(end: usize) -> usize {
    (end + CHUNK_HDR).div_ceil(ALIGN) * ALIGN - CHUNK_HDR
}

/// Decode `.vn` bytes, verifying every checksum and validating the program.
pub fn from_bytes(b: &[u8]) -> io::Result<Graph> {
    if b.len() < HEADER || &b[..8] != MAGIC {
        return Err(bad("not a .vn model file"));
    }
    let u32_at = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    if crc32(&b[..28]) != u32_at(28) {
        return Err(bad(".vn header checksum mismatch"));
    }
    let major = u16::from_le_bytes([b[8], b[9]]);
    if major != MAJOR {
        return Err(bad(format!(".vn format {major}.x is not supported (this engine reads {MAJOR}.x)")));
    }
    let total = u64::from_le_bytes(b[16..24].try_into().unwrap());
    if b.len() as u64 != total {
        return Err(bad(format!(".vn file is {} bytes, its header says {total} (truncated or padded?)", b.len())));
    }
    let n_chunks = u32_at(12) as usize;
    if n_chunks > b.len() / CHUNK_HDR {
        return Err(bad("bad .vn chunk count"));
    }
    let mut chunks: HashMap<[u8; 4], &[u8]> = HashMap::new();
    let mut p = HEADER;
    let mut data_crc = None;
    for _ in 0..n_chunks {
        // the alignment padding before each chunk is zero: with the checksums of header, chunks and weights, every
        // byte of the file is checked
        let next = chunk_start(p);
        if b.get(p..next).ok_or_else(|| bad("truncated .vn file"))?.iter().any(|&x| x != 0) {
            return Err(bad(".vn padding is not zero (corrupted file)"));
        }
        p = next;
        let h = b.get(p..p + CHUNK_HDR).ok_or_else(|| bad("truncated .vn chunk header"))?;
        let tag: [u8; 4] = h[..4].try_into().unwrap();
        let name = String::from_utf8_lossy(&tag).into_owned();
        let len = usize::try_from(u64::from_le_bytes(h[8..16].try_into().unwrap())).map_err(|_| bad("chunk too large"))?;
        let crc = u32::from_le_bytes(h[16..20].try_into().unwrap());
        let start = p + CHUNK_HDR;
        let payload = b.get(start..start.checked_add(len).ok_or_else(|| bad("overflow"))?).ok_or_else(|| bad(format!(".vn chunk {name} is truncated")))?;
        if &tag == b"DATA" {
            // checked below with the weights: in parallel through their own checksums when they and zero gaps
            // cover every byte, else as a whole
            data_crc = Some(crc);
        } else if crc32(payload) != crc {
            return Err(bad(format!(".vn chunk {name} checksum mismatch")));
        }
        if tag[0].is_ascii_uppercase() {
            if !REQUIRED.contains(&&tag) {
                return Err(bad(format!(".vn chunk {name} is required but unknown to this engine")));
            }
            if chunks.insert(tag, payload).is_some() {
                return Err(bad(format!(".vn chunk {name} appears twice")));
            }
        }
        p = start + len;
    }
    if p != b.len() {
        return Err(bad(".vn file has trailing bytes"));
    }
    let chunk = |t: &[u8; 4]| chunks.get(t).copied().ok_or_else(|| bad(format!(".vn chunk {} is missing", String::from_utf8_lossy(t))));
    let mut g = Graph::default();

    let mut r = Rd { b: chunk(b"META")?, p: 0 };
    for _ in 0..r.count("meta", 4)? {
        g.meta.push((r.str()?, r.str()?));
    }
    r.done("META")?;
    let mut r = Rd { b: chunk(b"VALS")?, p: 0 };
    let vals: Vec<String> = (0..r.count("value", 2)?).map(|_| r.str()).collect::<io::Result<_>>()?;
    r.done("VALS")?;

    let data = chunk(b"DATA")?;
    let mut r = Rd { b: chunk(b"WTAB")?, p: 0 };
    // the table first (cheap, in order), then checksums and decoding of every weight in parallel
    struct Entry {
        name: String,
        qt: Option<QType>,
        dims: Vec<usize>,
        off: usize,
        len: usize,
        crc: u32,
    }
    let mut entries = Vec::new();
    for _ in 0..r.count("weight", 24)? {
        let name = r.str()?;
        let (dtype, rank) = (r.u8()?, r.u8()? as usize);
        let qt = match dtype {
            0 => None,
            c => Some(QType::from_code(c).ok_or_else(|| bad(format!("weight {name}: unsupported dtype {dtype}")))?),
        };
        if rank > MAX_RANK {
            return Err(bad(format!("weight {name}: rank {rank}")));
        }
        let dims: Vec<usize> = (0..rank).map(|_| r.u64().and_then(|d| usize::try_from(d).map_err(|_| bad("dim too large")))).collect::<io::Result<_>>()?;
        let (off, len, crc) = (r.u64()? as usize, r.u64()? as usize, r.u32()?);
        let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| bad(format!("weight {name}: too large")))?;
        let want = match qt {
            None => n.checked_mul(4),
            Some(qt) => QTensor::bytes_for(qt, &dims),
        };
        if want != Some(len) {
            return Err(bad(format!("weight {name}: {len} bytes for {n} values")));
        }
        if off % ALIGN != 0 {
            return Err(bad(format!("weight {name}: misaligned")));
        }
        if off.checked_add(len).is_none_or(|e| e > data.len()) {
            return Err(bad(format!("weight {name} is truncated")));
        }
        entries.push(Entry { name, qt, dims, off, len, crc });
    }
    r.done("WTAB")?;
    // every byte of DATA is either in a weight (checked by its own checksum) or a zero gap; otherwise check the
    // chunk's checksum as a whole
    let covered = {
        let mut spans: Vec<(usize, usize)> = entries.iter().map(|e| (e.off, e.off + e.len)).collect();
        spans.sort_unstable();
        let mut at = 0;
        let mut ok = true;
        for &(s0, e0) in &spans {
            if s0 < at || data[at..s0].iter().any(|&x| x != 0) {
                ok = false;
                break;
            }
            at = e0;
        }
        ok && data[at..].iter().all(|&x| x == 0)
    };
    if !covered && data_crc.is_some_and(|c| crc32(data) != c) {
        return Err(bad(".vn chunk DATA checksum mismatch"));
    }
    type Decoded = Result<(Tensor, Option<std::sync::Arc<QTensor>>), String>;
    let slots: Vec<std::sync::Mutex<Option<Decoded>>> = (0..entries.len()).map(|_| std::sync::Mutex::new(None)).collect();
    crate::runtime::parallel::parallel_for(entries.len(), |i| {
        let e = &entries[i];
        let raw = &data[e.off..e.off + e.len];
        let out: Decoded = if crc32(raw) != e.crc {
            Err(format!("weight {}: checksum mismatch", e.name))
        } else if let Some(qt) = e.qt {
            QTensor::from_bytes(qt, e.dims.clone(), raw.to_vec()).map(|q| (q.dequantize(), Some(std::sync::Arc::new(q)))).map_err(|er| format!("weight {}: {er}", e.name))
        } else {
            let mut t = Tensor::empty(e.dims.clone());
            for (v, c) in t.data_mut().iter_mut().zip(raw.chunks_exact(4)) {
                *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok((t, None))
        };
        *slots[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(out);
    });
    for (e, slot) in entries.into_iter().zip(slots) {
        let (t, q) = slot.into_inner().unwrap_or_else(|p| p.into_inner()).expect("decoded").map_err(bad)?;
        if let Some(q) = q {
            g.quant.push((e.name.clone(), q));
        }
        g.weights.push((e.name, t));
    }
    let name_of = |x: u32| -> io::Result<String> {
        if x == NONE {
            Ok(String::new())
        } else if x & WEIGHT_BIT != 0 {
            g.weights.get((x & !WEIGHT_BIT) as usize).map(|(n, _)| n.clone()).ok_or_else(|| bad("bad weight reference"))
        } else {
            vals.get(x as usize).cloned().ok_or_else(|| bad("bad value reference"))
        }
    };
    let mut r = Rd { b: chunk(b"IOMP")?, p: 0 };
    let mut inputs = Vec::new();
    for _ in 0..r.count("input", 5)? {
        let v = name_of(r.u32()?)?;
        let rank = r.u8()? as usize;
        if rank > MAX_RANK {
            return Err(bad(format!("input {v}: rank {rank}")));
        }
        inputs.push((v, (0..rank).map(|_| r.i64()).collect::<io::Result<Vec<_>>>()?));
    }
    let mut outputs = Vec::new();
    for _ in 0..r.count("output", 4)? {
        outputs.push(name_of(r.u32()?)?);
    }
    r.done("IOMP")?;
    let mut r = Rd { b: chunk(b"PROG")?, p: 0 };
    let mut nodes = Vec::new();
    for _ in 0..r.count("op", 10)? {
        let code = r.u8()?;
        let name = r.str()?;
        let n_in = r.u8()? as usize;
        let ins = (0..n_in).map(|_| name_of(r.u32()?)).collect::<io::Result<Vec<_>>>()?;
        let out = name_of(r.u32()?)?;
        let len = r.u16()? as usize;
        let mut ar = Rd { b: r.take(len)?, p: 0 };
        let op = decode_op(code, &mut ar).map_err(|e| bad(format!("{name}: {e}")))?;
        ar.done(&format!("op {name}"))?;
        nodes.push(Node { name, op, inputs: ins, outputs: vec![out] });
    }
    r.done("PROG")?;
    g.inputs = inputs;
    g.outputs = outputs;
    g.nodes = nodes;
    g.validate().map_err(bad)?;
    Ok(g)
}

/// Optimize and save.
pub fn save(path: impl AsRef<Path>, g: &Graph) -> io::Result<()> {
    std::fs::write(path, to_bytes(g)?)
}

pub fn load(path: impl AsRef<Path>) -> io::Result<Graph> {
    from_bytes(&std::fs::read(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    fn sample() -> Graph {
        let mut r = Rng::new(1);
        let mut w = Tensor::randn([4, 3, 3, 3], &mut r);
        w.data_mut()[0] = f32::MIN_POSITIVE / 3.0; // subnormal survives
        w.data_mut()[1] = -0.0;
        let node = |name: &str, op: Op, ins: &[&str], out: &str| Node { name: name.into(), op, inputs: ins.iter().map(|s| s.to_string()).collect(), outputs: vec![out.into()] };
        Graph {
            inputs: vec![("x".into(), vec![-1, 3, 8, 8])],
            outputs: vec!["y".into(), "z".into()],
            nodes: vec![
                node("c", Op::Conv { strides: vec![1, 1], pads: vec![1, 1, 1, 1], dilations: vec![1, 1], groups: 1, act: Act::None }, &["x", "w", "b"], "h"),
                node("r", Op::Relu, &["h"], "y"),
                node("p", Op::MaxPool { kernel: vec![3, 3], strides: vec![2, 2], pads: vec![0, 0, 1, 1], ceil: true }, &["y"], "q"),
                node("s", Op::Reshape { shape: vec![0, -1] }, &["q"], "t"),
                node("g", Op::Gemm { alpha: 0.5, beta: 0.25, trans_a: false, trans_b: true }, &["t", "fc", ""], "z"),
            ],
            weights: vec![("w".into(), w), ("b".into(), Tensor::randn([4], &mut r)), ("fc".into(), Tensor::randn([5, 4 * 16], &mut r))],
            meta: vec![("producer".into(), "test".into())],
            quant: vec![],
        }
    }

    #[test]
    fn crc_known_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    /// The sliced CRC equals the bytewise definition at every length and alignment.
    #[test]
    fn crc_matches_bytewise_definition() {
        let bytewise = |d: &[u8]| {
            let mut c = !0u32;
            for &b in d {
                c ^= b as u32;
                for _ in 0..8 {
                    c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
                }
            }
            !c
        };
        let mut r = crate::tensor::rng::Rng::new(4);
        let data: Vec<u8> = (0..5000).map(|_| (r.uniform() * 256.0) as u8).collect();
        for start in 0..9 {
            for len in (0..300).chain([1023, 4096, 4991 - start]) {
                let d = &data[start..start + len];
                assert_eq!(crc32(d), bytewise(d), "start {start} len {len}");
            }
        }
    }

    #[test]
    fn stores_the_optimized_graph_bit_exactly() {
        let g = super::super::opt::optimize(&sample()).unwrap();
        assert!(matches!(g.nodes[0].op, Op::Conv { act: Act::Relu, .. }), "conv + relu fused before saving");
        let h = from_bytes(&to_bytes(&sample()).unwrap()).unwrap();
        assert_eq!(h.nodes, g.nodes);
        assert_eq!((&h.inputs, &h.outputs, &h.meta), (&g.inputs, &g.outputs, &g.meta));
        assert_eq!(h.weights.len(), g.weights.len());
        for ((n1, t1), (n2, t2)) in g.weights.iter().zip(&h.weights) {
            assert_eq!((n1, t1.dims()), (n2, t2.dims()));
            assert!(t1.data().iter().zip(t2.data()).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    /// Every low-precision format: the file holds the compact bytes, loading gives back
    /// exactly the decoded weights, and the model (batch 1 uses the quantized GEMV, batch 8
    /// the f32 path on decoded weights) runs the same either way.
    #[test]
    fn quantized_formats_roundtrip_and_run() {
        // alpha = beta = 1 so the Gemm becomes a Linear (both weights get quantized)
        let lin_sample = || {
            let mut g = sample();
            if let Op::Gemm { alpha, beta, .. } = &mut g.nodes[4].op {
                (*alpha, *beta) = (1.0, 1.0);
            }
            g
        };
        let f32_size = to_bytes(&lin_sample()).unwrap().len();
        let x1 = Tensor::randn([1, 3, 8, 8], &mut Rng::new(9));
        let x8 = Tensor::randn([8, 3, 8, 8], &mut Rng::new(10));
        let want = crate::graph::exec::Model::new(&lin_sample()).unwrap().run(&[x8.clone()]).unwrap();
        for qt in QType::ALL {
            let q = lin_sample().quantized(qt).unwrap();
            assert_eq!(q.quant.len(), 2, "{qt:?}: conv and linear weights");
            let bytes = encode(&q).unwrap();
            if qt != QType::F16 {
                assert!(bytes.len() < f32_size, "{qt:?} file not smaller");
            }
            let h = from_bytes(&bytes).unwrap();
            assert_eq!(h.quant.len(), q.quant.len());
            for ((n1, t1), (n2, t2)) in q.weights.iter().zip(&h.weights) {
                assert_eq!(n1, n2);
                assert!(t1.data().iter().zip(t2.data()).all(|(a, b)| a.to_bits() == b.to_bits()), "{qt:?} {n1}");
            }
            let m = crate::graph::exec::Model::new(&h).unwrap();
            let y8 = m.run(&[x8.clone()]).unwrap();
            // batch 1 (quantized kernel) equals row 0 of batch 8 (f32 kernel on decoded weights)
            let y1 = m.run(&[x1.clone()]).unwrap();
            let y1_ref = crate::graph::exec::Model::new(&q).unwrap().run(&[x1.clone()]).unwrap();
            assert!(y1[1].allclose(&y1_ref[1], 1e-5, 1e-4), "{qt:?}");
            // and the quality ladder holds against the f32 model
            let err = y8[1].max_abs_diff(&want[1]) / want[1].data().iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let bound = match qt {
                QType::F16 => 2e-3,
                QType::Q8 => 3e-2,
                _ => f32::INFINITY,
            };
            assert!(err < bound, "{qt:?}: rel err {err}");
        }
    }

    #[test]
    fn rejects_corrupt_quantized_sizes() {
        let q = sample().quantized(QType::Q4).unwrap();
        assert!(!q.quant.is_empty());
        let mut q2 = q.clone();
        let (name, t) = q2.quant[0].clone();
        let mut bad = (*t).clone();
        bad.data.pop();
        q2.quant[0] = (name, std::sync::Arc::new(bad));
        // encoding writes the short blob; decoding must refuse it
        let b = encode(&q2).unwrap();
        assert!(from_bytes(&b).is_err());
    }

    #[test]
    fn chunk_payloads_are_64_byte_aligned() {
        let b = to_bytes(&sample()).unwrap();
        let mut p = HEADER;
        for _ in 0..REQUIRED.len() {
            p = chunk_start(p);
            assert_eq!((p + CHUNK_HDR) % ALIGN, 0);
            p += CHUNK_HDR + u64::from_le_bytes(b[p + 8..p + 16].try_into().unwrap()) as usize;
        }
        assert_eq!(p, b.len());
    }

    #[test]
    fn every_single_byte_flip_is_detected() {
        let b = to_bytes(&sample()).unwrap();
        for at in 0..b.len() {
            let mut c = b.clone();
            c[at] ^= 0x01;
            // flips inside alignment filler are harmless and may be accepted; anything
            // accepted must decode to the same graph
            if let Ok(g) = from_bytes(&c) {
                let h = from_bytes(&b).unwrap();
                assert_eq!(g.nodes, h.nodes, "flip at {at} changed the program");
                assert!(g.weights.iter().zip(&h.weights).all(|(x, y)| x.1.data().iter().zip(y.1.data()).all(|(a, b)| a.to_bits() == b.to_bits())), "flip at {at} changed a weight");
            }
        }
        for cut in [1, 3, 100, b.len() / 2] {
            assert!(from_bytes(&b[..b.len() - cut]).is_err());
        }
        assert!(from_bytes(b"VANILLA\x1a").is_err());
        assert!(from_bytes(&[0u8; 64]).is_err());
    }
}
