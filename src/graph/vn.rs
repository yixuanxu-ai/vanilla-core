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

/// CRC-32 (IEEE 802.3, as zlib's `crc32`) of `data`. Hardware paths: carry-less multiplication on x86-64
/// (PCLMULQDQ, folding 64 bytes per step) and the CRC32 instructions on ARM; elsewhere slicing by 8. All give the
/// same value (tested against the bytewise definition at every length and alignment).
pub fn crc32(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("pclmulqdq") && std::is_x86_feature_detected!("sse4.1") {
        // SAFETY: the features the function is compiled for were detected above
        return unsafe { crc32_pclmul(0, data) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: as above
        return unsafe { crc32_arm(0, data) };
    }
    crc32_table(0, data)
}

/// Continue a CRC-32 (`crc`: the value for the bytes before `data`; 0 to start), slicing by 8.
fn crc32_table(crc: u32, data: &[u8]) -> u32 {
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
    let mut c = !crc;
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

/// CRC-32 by folding with carry-less multiplication (Intel, "Fast CRC Computation for Generic Polynomials Using
/// PCLMULQDQ", reflected form; the constants are x^k mod P for the fold distances, then a Barrett reduction).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2,sse4.1")]
unsafe fn crc32_pclmul(crc: u32, mut data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    const K1: i64 = 0x1_5444_2bd4;
    const K2: i64 = 0x1_c6e4_1596;
    const K3: i64 = 0x1_7519_97d0;
    const K4: i64 = 0x0_ccaa_009e;
    const K5: i64 = 0x1_63cd_6124;
    const P_X: i64 = 0x1_DB71_0641;
    const U_PRIME: i64 = 0x1_F701_1641;
    if data.len() < 128 {
        return crc32_table(crc, data);
    }
    #[inline(always)]
    unsafe fn get(d: &mut &[u8]) -> __m128i {
        // SAFETY: callers check that 16 bytes remain
        let r = unsafe { _mm_loadu_si128(d.as_ptr() as *const __m128i) };
        *d = &d[16..];
        r
    }
    #[inline(always)]
    unsafe fn fold(a: __m128i, b: __m128i, k: __m128i) -> __m128i {
        _mm_xor_si128(_mm_xor_si128(b, _mm_clmulepi64_si128(a, k, 0x00)), _mm_clmulepi64_si128(a, k, 0x11))
    }
    let mut x3 = get(&mut data);
    let mut x2 = get(&mut data);
    let mut x1 = get(&mut data);
    let mut x0 = get(&mut data);
    x3 = _mm_xor_si128(x3, _mm_cvtsi32_si128(!crc as i32));
    let k1k2 = _mm_set_epi64x(K2, K1);
    while data.len() >= 64 {
        x3 = fold(x3, get(&mut data), k1k2);
        x2 = fold(x2, get(&mut data), k1k2);
        x1 = fold(x1, get(&mut data), k1k2);
        x0 = fold(x0, get(&mut data), k1k2);
    }
    let k3k4 = _mm_set_epi64x(K4, K3);
    let mut x = fold(x3, x2, k3k4);
    x = fold(x, x1, k3k4);
    x = fold(x, x0, k3k4);
    while data.len() >= 16 {
        x = fold(x, get(&mut data), k3k4);
    }
    // 128 -> 64 bits, then Barrett reduction to 32
    let lo32 = _mm_set_epi32(0, 0, 0, !0);
    let x = _mm_xor_si128(_mm_clmulepi64_si128(x, k3k4, 0x10), _mm_srli_si128(x, 8));
    let x = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(x, lo32), _mm_set_epi64x(0, K5), 0x00), _mm_srli_si128(x, 4));
    let pu = _mm_set_epi64x(U_PRIME, P_X);
    let t1 = _mm_clmulepi64_si128(_mm_and_si128(x, lo32), pu, 0x10);
    let t2 = _mm_clmulepi64_si128(_mm_and_si128(t1, lo32), pu, 0x00);
    let c = _mm_extract_epi32(_mm_xor_si128(x, t2), 1) as u32;
    crc32_table(!c, data)
}

/// CRC-32 with the ARMv8 CRC32 instructions (the same polynomial as zlib), 8 bytes per instruction.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_arm(crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d};
    let mut c = !crc;
    let mut chunks = data.chunks_exact(8);
    for b in &mut chunks {
        c = __crc32d(c, u64::from_le_bytes(b.try_into().unwrap()));
    }
    for &b in chunks.remainder() {
        c = __crc32b(c, b);
    }
    !c
}

/// `a * b` modulo the CRC-32 polynomial (bit-reflected, as in zlib's `multmodp`).
fn multmodp(a: u32, mut b: u32) -> u32 {
    let (mut m, mut p) = (1u32 << 31, 0u32);
    loop {
        if a & m != 0 {
            p ^= b;
            if a & (m - 1) == 0 {
                return p;
            }
        }
        m >>= 1;
        b = if b & 1 != 0 { (b >> 1) ^ 0xEDB8_8320 } else { b >> 1 };
    }
}

/// The CRC-32 of `A ++ B` from `crc32(A)`, `crc32(B)` and `B`'s length (zlib's `crc32_combine`): lets the pieces
/// of one large weight be checked on different threads.
pub fn crc32_combine(crc_a: u32, crc_b: u32, len_b: u64) -> u32 {
    static X2N: std::sync::OnceLock<[u32; 32]> = std::sync::OnceLock::new();
    let x2n = X2N.get_or_init(|| {
        // x^(2^k) mod p
        let mut t = [0u32; 32];
        t[0] = 1 << 30;
        for k in 1..32 {
            t[k] = multmodp(t[k - 1], t[k - 1]);
        }
        t
    });
    // x^(8 len_b) mod p
    let (mut n, mut k, mut x) = (len_b, 3usize, 1u32 << 31);
    while n != 0 {
        if n & 1 != 0 {
            x = multmodp(x2n[k & 31], x);
        }
        n >>= 1;
        k += 1;
    }
    multmodp(x, crc_a) ^ crc_b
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
pub(crate) fn chunk_start(end: usize) -> usize {
    (end + CHUNK_HDR).div_ceil(ALIGN) * ALIGN - CHUNK_HDR
}

/// Decode `.vn` bytes, verifying every checksum and validating the program.
/// Where a `.vn` file is read from: bytes in memory, or a file read at offsets (several threads at once), so that
/// weights go from the file straight into their tensors.
pub(crate) trait Source: Sync {
    fn len(&self) -> u64;
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()>;
    /// `len` bytes at `off`, read in full.
    fn bytes(&self, off: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut v = vec![0u8; len];
        self.read_at(off, &mut v)?;
        Ok(v)
    }
}

pub(crate) struct SliceSource<'a>(pub(crate) &'a [u8]);

impl Source for SliceSource<'_> {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        let s = usize::try_from(off).ok().and_then(|o| self.0.get(o..o.checked_add(buf.len())?)).ok_or_else(|| bad("truncated .vn file"))?;
        buf.copy_from_slice(s);
        Ok(())
    }
}

pub(crate) struct FileSource {
    f: std::fs::File,
    len: u64,
}

impl FileSource {
    pub(crate) fn open(path: impl AsRef<Path>) -> io::Result<FileSource> {
        let f = std::fs::File::open(path)?;
        let len = f.metadata()?.len();
        Ok(FileSource { f, len })
    }
}

impl Source for FileSource {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, off: u64, buf: &mut [u8]) -> io::Result<()> {
        if off.checked_add(buf.len() as u64).is_none_or(|e| e > self.len) {
            return Err(bad("truncated .vn file"));
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::FileExt::read_exact_at(&self.f, buf, off)
        }
        #[cfg(windows)]
        {
            let (mut done, mut at) = (0usize, off);
            while done < buf.len() {
                match std::os::windows::fs::FileExt::seek_read(&self.f, &mut buf[done..], at)? {
                    0 => return Err(bad("truncated .vn file")),
                    n => {
                        done += n;
                        at += n as u64;
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            use std::io::{Read, Seek};
            let mut f = &self.f;
            f.seek(io::SeekFrom::Start(off))?;
            f.read_exact(buf)
        }
    }
}

/// Pieces of large reads and checks: big enough to amortize a read, small enough to spread one weight over cores.
pub(crate) const PIECE: usize = 4 << 20;

/// CRC-32 of `len` bytes at `off`, read and checked in pieces in parallel (for chunks this engine does not keep).
pub(crate) fn crc_of(src: &dyn Source, off: u64, len: usize) -> io::Result<u32> {
    let n = len.div_ceil(PIECE);
    let crcs: Vec<std::sync::Mutex<Option<io::Result<u32>>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    crate::runtime::parallel::parallel_for(n, |k| {
        let (a, b) = (k * PIECE, ((k + 1) * PIECE).min(len));
        let r = src.bytes(off + a as u64, b - a).map(|v| crc32(&v));
        *crcs[k].lock().unwrap_or_else(|x| x.into_inner()) = Some(r);
    });
    let mut c = 0u32;
    for (k, r) in crcs.into_iter().enumerate() {
        let piece = r.into_inner().unwrap_or_else(|x| x.into_inner()).expect("checked")?;
        c = if k == 0 { piece } else { crc32_combine(c, piece, (((k + 1) * PIECE).min(len) - k * PIECE) as u64) };
    }
    Ok(c)
}

pub fn from_bytes(b: &[u8]) -> io::Result<Graph> {
    parse(&SliceSource(b))
}

/// A chunk of a `.vn` file: its tag, where its payload starts, its length and its checksum (not yet compared).
pub(crate) struct ChunkRef {
    pub tag: [u8; 4],
    pub start: u64,
    pub len: usize,
    pub crc: u32,
}

/// The chunks of a `.vn` file, its structure checked: the header and its checksum, the format, the length, every
/// chunk header (reserved bytes zero) and the zero padding between chunks, nothing after the last. Payloads are
/// not read: each reader checks those it uses (a chunk it skips is its owner's to check).
pub(crate) fn walk(src: &dyn Source) -> io::Result<Vec<ChunkRef>> {
    let file_len = src.len();
    if file_len < HEADER as u64 {
        return Err(bad("not a .vn model file"));
    }
    let b = src.bytes(0, HEADER)?;
    if &b[..8] != MAGIC {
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
    if file_len != total {
        return Err(bad(format!(".vn file is {file_len} bytes, its header says {total} (truncated or padded?)")));
    }
    let n_chunks = u32_at(12) as usize;
    if n_chunks as u64 > file_len / CHUNK_HDR as u64 {
        return Err(bad("bad .vn chunk count"));
    }
    let mut out = Vec::with_capacity(n_chunks);
    let mut p = HEADER as u64;
    for _ in 0..n_chunks {
        // the alignment padding before each chunk is zero
        let next = chunk_start(p as usize) as u64;
        if next + CHUNK_HDR as u64 > file_len {
            return Err(bad("truncated .vn chunk header"));
        }
        let h = src.bytes(p, (next - p) as usize + CHUNK_HDR)?;
        let (pad, h) = h.split_at((next - p) as usize);
        if pad.iter().any(|&x| x != 0) {
            return Err(bad(".vn padding is not zero (corrupted file)"));
        }
        p = next;
        let tag: [u8; 4] = h[..4].try_into().unwrap();
        let name = String::from_utf8_lossy(&tag).into_owned();
        if h[4..8] != [0; 4] || h[20..24] != [0; 4] {
            // reserved, written as zero
            return Err(bad(format!(".vn chunk {name}: reserved header bytes are not zero (corrupted file)")));
        }
        let len64 = u64::from_le_bytes(h[8..16].try_into().unwrap());
        let crc = u32::from_le_bytes(h[16..20].try_into().unwrap());
        let start = p + CHUNK_HDR as u64;
        if start.checked_add(len64).is_none_or(|e| e > file_len) {
            return Err(bad(format!(".vn chunk {name} is truncated")));
        }
        let len = usize::try_from(len64).map_err(|_| bad("chunk too large"))?;
        out.push(ChunkRef { tag, start, len, crc });
        p = start + len64;
    }
    if p != file_len {
        return Err(bad(".vn file has trailing bytes"));
    }
    Ok(out)
}

/// Check a chunk's own checksum against what was checked inside it: `spans` (offset in the chunk, length, CRC) of
/// the parts already verified, the rest must be zero gaps (alignment padding), read here. If the spans and gaps do
/// not cover the chunk that way, the whole chunk is read and checked.
pub(crate) fn check_chunk(src: &dyn Source, start: u64, len: usize, crc: u32, mut spans: Vec<(usize, usize, u32)>, what: &str) -> io::Result<()> {
    spans.sort_unstable();
    let (mut c, mut at) = (0u32, 0usize);
    for &(s0, l, sc) in spans.iter().chain([&(len, 0, 0)]) {
        // the gaps are alignment padding (under 64 bytes each); a larger one means the chunk is checked whole
        if s0 < at || s0 - at >= 4096 || src.bytes(start + at as u64, s0 - at)?.iter().any(|&x| x != 0) {
            return if crc_of(src, start, len)? == crc { Ok(()) } else { Err(bad(format!(".vn chunk {what} checksum mismatch"))) };
        }
        c = crc32_combine(c, crc32(&vec![0u8; s0 - at]), (s0 - at) as u64);
        c = crc32_combine(c, sc, l as u64);
        at = s0 + l;
    }
    if c == crc {
        Ok(())
    } else {
        Err(bad(format!(".vn chunk {what} checksum mismatch")))
    }
}

fn parse(src: &dyn Source) -> io::Result<Graph> {
    let mut chunks: HashMap<[u8; 4], Vec<u8>> = HashMap::new();
    // DATA: (offset in the file, length, checksum); read below, weight by weight
    let mut data_at: Option<(u64, usize, u32)> = None;
    for c in walk(src)? {
        let name = String::from_utf8_lossy(&c.tag).into_owned();
        if !c.tag[0].is_ascii_uppercase() {
            // optional: another program's (vanilla's model), checked by it when it reads it
            continue;
        }
        if !REQUIRED.contains(&&c.tag) {
            return Err(bad(format!(".vn chunk {name} is required but unknown to this engine")));
        }
        if chunks.contains_key(&c.tag) {
            return Err(bad(format!(".vn chunk {name} appears twice")));
        }
        if &c.tag == b"DATA" {
            // checked below with the weights, through their own checksums
            data_at = Some((c.start, c.len, c.crc));
            chunks.insert(c.tag, Vec::new());
        } else {
            let payload = src.bytes(c.start, c.len)?;
            if crc32(&payload) != c.crc {
                return Err(bad(format!(".vn chunk {name} checksum mismatch")));
            }
            chunks.insert(c.tag, payload);
        }
    }
    let chunk = |t: &[u8; 4]| chunks.get(t).map(|v| &v[..]).ok_or_else(|| bad(format!(".vn chunk {} is missing", String::from_utf8_lossy(t))));
    let mut g = Graph::default();

    let mut r = Rd { b: chunk(b"META")?, p: 0 };
    for _ in 0..r.count("meta", 4)? {
        g.meta.push((r.str()?, r.str()?));
    }
    r.done("META")?;
    let mut r = Rd { b: chunk(b"VALS")?, p: 0 };
    let vals: Vec<String> = (0..r.count("value", 2)?).map(|_| r.str()).collect::<io::Result<_>>()?;
    r.done("VALS")?;

    chunk(b"DATA")?;
    let (data_off, data_len, data_crc) = data_at.expect("DATA present");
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
        if off.checked_add(len).is_none_or(|e| e > data_len) {
            return Err(bad(format!("weight {name} is truncated")));
        }
        entries.push(Entry { name, qt, dims, off, len, crc });
    }
    r.done("WTAB")?;
    // every byte of DATA is either in a weight (checked by its own checksum) or a zero gap; otherwise check the
    // chunk's checksum as a whole
    // pieces of at most 4 MiB over all weights, so one large weight still uses every core; each piece is read from
    // the source straight into its weight's buffer, checked (CRC) and scanned for NaN there. The pieces' CRCs are
    // then combined per weight. Quantized weights are one piece each.
    let mut pieces: Vec<(usize, usize, usize)> = Vec::new(); // (weight, byte start, byte end) within the weight
    let mut tensors: Vec<Option<Tensor>> = Vec::with_capacity(entries.len());
    for (i, e) in entries.iter().enumerate() {
        if e.qt.is_some() || e.len == 0 {
            pieces.push((i, 0, e.len));
            tensors.push(None);
        } else {
            pieces.extend((0..e.len.div_ceil(PIECE)).map(|k| (i, k * PIECE, ((k + 1) * PIECE).min(e.len))));
            tensors.push(Some(Tensor::empty(e.dims.clone())));
        }
    }
    let ptrs: Vec<crate::runtime::parallel::SyncPtr<f32>> =
        tensors.iter_mut().map(|t| crate::runtime::parallel::SyncPtr(t.as_mut().map_or(std::ptr::null_mut(), |t| t.data_mut().as_mut_ptr()))).collect();
    type Out = Result<(u32, bool, Option<(Tensor, std::sync::Arc<QTensor>)>), String>;
    let results: Vec<std::sync::Mutex<Option<Out>>> = (0..pieces.len()).map(|_| std::sync::Mutex::new(None)).collect();
    crate::runtime::parallel::parallel_for(pieces.len(), |p| {
        let (i, a, b) = pieces[p];
        let e = &entries[i];
        let at = data_off + (e.off + a) as u64;
        let out: Out = if let Some(qt) = e.qt {
            match src.bytes(at, b - a) {
                Err(er) => Err(format!("weight {}: {er}", e.name)),
                Ok(raw) => {
                    let crc = crc32(&raw);
                    if crc != e.crc {
                        Err(format!("weight {}: checksum mismatch", e.name))
                    } else {
                        QTensor::from_bytes(qt, e.dims.clone(), raw)
                            .map(|q| {
                                let t = q.dequantize();
                                (crc, t.data().iter().any(|v| v.is_nan()), Some((t, std::sync::Arc::new(q))))
                            })
                            .map_err(|er| format!("weight {}: {er}", e.name))
                    }
                }
            }
        } else {
            // SAFETY: piece `p` owns values a/4..b/4 of weight i's buffer (allocated above with e.len / 4 values);
            // no other piece touches them, and the buffer outlives the parallel loop. Any bytes are valid f32.
            let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[i].get().add(a / 4), (b - a) / 4) };
            let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, b - a) };
            match src.read_at(at, bytes) {
                Err(er) => Err(format!("weight {}: {er}", e.name)),
                Ok(()) => {
                    let crc = crc32(bytes);
                    let mut nan = false;
                    for v in dst.iter_mut() {
                        // stored little-endian (a no-op on little-endian machines)
                        *v = f32::from_bits(u32::from_le(v.to_bits()));
                        nan |= v.is_nan();
                    }
                    Ok((crc, nan, None))
                }
            }
        };
        *results[p].lock().unwrap_or_else(|x| x.into_inner()) = Some(out);
    });
    let mut crcs: Vec<Option<u32>> = vec![None; entries.len()];
    let mut nan = vec![false; entries.len()];
    let mut quant: Vec<Option<(Tensor, std::sync::Arc<QTensor>)>> = (0..entries.len()).map(|_| None).collect();
    for (&(i, a, b), r) in pieces.iter().zip(results) {
        let (crc, has_nan, q) = r.into_inner().unwrap_or_else(|x| x.into_inner()).expect("decoded").map_err(bad)?;
        crcs[i] = Some(match crcs[i] {
            None => crc,
            Some(c) => crc32_combine(c, crc, (b - a) as u64),
        });
        nan[i] |= has_nan;
        if q.is_some() {
            quant[i] = q;
        }
    }
    // DATA's own checksum, from the weights' (compared below) and its zero gaps
    check_chunk(src, data_off, data_len, data_crc, entries.iter().map(|e| (e.off, e.len, e.crc)).collect(), "DATA")?;
    for (i, e) in entries.into_iter().enumerate() {
        if crcs[i].unwrap_or(0) != e.crc {
            return Err(bad(format!("weight {}: checksum mismatch", e.name)));
        }
        if nan[i] {
            // legal f32, but almost always a broken export (as Graph::validate says)
            return Err(bad(format!("weight {:?} contains NaN", e.name)));
        }
        match quant[i].take() {
            Some((t, q)) => {
                g.quant.push((e.name.clone(), q));
                g.weights.push((e.name, t));
            }
            None => g.weights.push((e.name, tensors[i].take().unwrap_or_else(|| Tensor::empty(e.dims.clone())))),
        }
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
    // weight values were checked for NaN while decoding
    g.validate_structure().map_err(bad)?;
    Ok(g)
}

/// Optimize and save.
pub fn save(path: impl AsRef<Path>, g: &Graph) -> io::Result<()> {
    std::fs::write(path, to_bytes(g)?)
}

/// Read a `.vn` file. Weights go from the file straight into their tensors (read at their offsets, in parallel):
/// no copy of the whole file is held, and every byte is still checked.
pub fn load(path: impl AsRef<Path>) -> io::Result<Graph> {
    parse(&FileSource::open(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    pub(super) fn sample() -> Graph {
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
    fn crc_combine_matches_whole() {
        let d: Vec<u8> = (0..10_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        for cut in [0, 1, 7, 8, 63, 64, 1000, 4097, 9999, 10_000] {
            let (a, b) = d.split_at(cut);
            assert_eq!(crc32_combine(crc32(a), crc32(b), b.len() as u64), crc32(&d), "cut {cut}");
        }
        // three pieces folded left, as the parser does
        let (a, rest) = d.split_at(3000);
        let (b, c) = rest.split_at(5000);
        assert_eq!(crc32_combine(crc32_combine(crc32(a), crc32(b), b.len() as u64), crc32(c), c.len() as u64), crc32(&d));
    }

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
        // every length through the hardware paths' thresholds (128 bytes, then 64-byte folds and 16-byte tails)
        for start in 0..17 {
            for len in (0..600).chain([1023, 4096, 4983 - start]) {
                let d = &data[start..start + len];
                assert_eq!(crc32(d), bytewise(d), "start {start} len {len}");
                assert_eq!(crc32_table(0, d), bytewise(d), "table: start {start} len {len}");
            }
        }
        // continuing a CRC
        let (a, b) = data.split_at(1234);
        assert_eq!(crc32_table(crc32(a), b), crc32(&data));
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
        // every byte of a file is covered by a checksum or must be zero, so no flip passes
        for at in 0..b.len() {
            let mut c = b.clone();
            c[at] ^= 0x01;
            assert!(from_bytes(&c).is_err(), "flip at {at} of {} was accepted", b.len());
        }
        for cut in [1, 3, 100, b.len() / 2] {
            assert!(from_bytes(&b[..b.len() - cut]).is_err());
        }
        assert!(from_bytes(b"VANILLA\x1a").is_err());
        assert!(from_bytes(&[0u8; 64]).is_err());
    }

    /// `b` with one more chunk at its end (as other programs add theirs: lower-case tags are optional).
    fn with_chunk(b: &[u8], tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = b.to_vec();
        out.resize(chunk_start(out.len()), 0);
        out.extend_from_slice(tag);
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&crc32(payload).to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(payload);
        let n = u32::from_le_bytes(out[12..16].try_into().unwrap()) + 1;
        out[12..16].copy_from_slice(&n.to_le_bytes());
        let len = out.len() as u64;
        out[16..24].copy_from_slice(&len.to_le_bytes());
        let c = crc32(&out[..28]);
        out[28..32].copy_from_slice(&c.to_le_bytes());
        out
    }

    fn same(g: &Graph, h: &Graph) -> bool {
        g.nodes == h.nodes && g.weights.len() == h.weights.len() && g.weights.iter().zip(&h.weights).all(|(x, y)| x.0 == y.0 && x.1.dims() == y.1.dims() && x.1.data().iter().zip(y.1.data()).all(|(a, b)| a.to_bits() == b.to_bits()))
    }

    /// Reading from a file (weights read at their offsets, in parallel) checks exactly what reading bytes does.
    #[test]
    fn file_reader_checks_every_byte() {
        let payload: Vec<u8> = (0..9000u32).map(|i| (i * 7 + 3) as u8).collect();
        let b = with_chunk(&to_bytes(&sample()).unwrap(), b"xtra", &payload);
        let path = std::env::temp_dir().join(format!("vanilla-vn-test-{}.vn", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let (g, h) = (load(&path).unwrap(), from_bytes(&b).unwrap());
        assert!(same(&g, &h));
        assert!(same(&g, &from_bytes(&to_bytes(&sample()).unwrap()).unwrap()), "an optional chunk changes nothing");
        // an unknown required (upper-case) chunk is refused
        assert!(from_bytes(&with_chunk(&to_bytes(&sample()).unwrap(), b"XTRA", &payload)).is_err());
        // the optional chunk's tag: a flip makes it another optional chunk, which the engine skips as it skips this
        // one (its owner finds its own chunk missing); a required chunk's tag is caught as a missing chunk
        let tag_at = chunk_start(to_bytes(&sample()).unwrap().len());
        // the optional chunk's payload is its owner's to check (the engine does not read it)
        let payload_at = tag_at + CHUNK_HDR;
        for at in 0..b.len() {
            let mut c = b.clone();
            c[at] ^= 0x10;
            std::fs::write(&path, &c).unwrap();
            // its tag, its checksum field and its payload are the owner's (its length is the file's structure)
            if (tag_at..tag_at + 4).contains(&at) || (tag_at + 16..tag_at + 20).contains(&at) || at >= payload_at {
                assert!(same(&load(&path).unwrap(), &h), "flip at {at} in the optional chunk changed the graph");
            } else {
                assert!(load(&path).is_err(), "flip at {at} of {} was accepted from the file", b.len());
            }
        }
        std::fs::write(&path, &b[..b.len() - 5]).unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }

    /// A weight larger than a read piece (4 MiB) is split across threads; its pieces' checksums combine.
    #[test]
    fn large_weights_are_read_in_pieces() {
        let mut r = Rng::new(9);
        let node = Node { name: "g".into(), op: Op::Gemm { alpha: 1.0, beta: 1.0, trans_a: false, trans_b: true }, inputs: vec!["x".into(), "w".into(), "b".into()], outputs: vec!["y".into()] };
        let g = Graph {
            inputs: vec![("x".into(), vec![-1, 1000])],
            outputs: vec!["y".into()],
            nodes: vec![node],
            weights: vec![("w".into(), Tensor::randn([1100, 1000], &mut r)), ("b".into(), Tensor::randn([1100], &mut r))],
            meta: vec![],
            quant: vec![],
        };
        let b = to_bytes(&g).unwrap();
        assert!(1100 * 1000 * 4 > PIECE, "the weight spans two pieces");
        let path = std::env::temp_dir().join(format!("vanilla-vn-big-{}.vn", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let (x, y) = (from_bytes(&b).unwrap(), load(&path).unwrap());
        assert!(same(&x, &y));
        let w = &x.weights.iter().find(|(n, _)| n == "w").unwrap().1;
        assert!(w.data().iter().zip(g.weights[0].1.data()).all(|(a, b)| a.to_bits() == b.to_bits()));
        // a flip in the second piece of the weight, and one in its last bytes
        for off in [PIECE + 12345, 1100 * 1000 * 4 - 2] {
            let at = (0..b.len() - 4).find(|&i| b[i..i + 4] == g.weights[0].1.data()[off / 4].to_le_bytes()).unwrap() + off % 4;
            let mut c = b.clone();
            c[at] ^= 0x04;
            assert!(from_bytes(&c).is_err());
            std::fs::write(&path, &c).unwrap();
            assert!(load(&path).is_err());
        }
        std::fs::remove_file(&path).unwrap();
    }
}
