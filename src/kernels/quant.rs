//! Low-precision weight formats and kernels that read them directly.
//!
//! A quantized tensor is a matrix of `rows = dims[0]` rows and `k = numel / rows` columns (a
//! linear weight `[out, in]`, or a conv weight `[cout, cin * kh * kw]`). Each row is stored as
//! blocks of [`BLOCK`] values along `k` (the last block zero-padded), so a row decodes on its
//! own and a matrix-vector product streams every byte once.
//!
//! | type | block bytes | bits/weight | value                                   |
//! |------|------------:|------------:|-----------------------------------------|
//! | F16  | 64          | 16          | IEEE half                               |
//! | Q8   | 34          | 8.5         | `d * q`, `q: i8`, `d = absmax / 127`    |
//! | Q4   | 20          | 5           | `d * q + m`, `q: 0..16`                 |
//! | Q2   | 12          | 3           | `d * q + m`, `q: 0..4`                  |
//! | Q1   | 8           | 2           | `m - d` or `m + d`                      |
//!
//! Scales `d` and offsets `m` are halves. Q4 and Q2 pick their range by a small search that
//! minimises the squared error of each block, not just min/max.
//!
//! Q4 packs value `j` in the low nibble of byte `j` and value `j + 16` in its high nibble; Q2
//! puts value `8 s + j` in bits `2s..2s+2` of byte `j`; Q1 puts value `j` in bit `j % 8` of
//! byte `j / 8`.

use crate::kernels::gemm::Act;
use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::Tensor;

pub const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QType {
    F16,
    Q8,
    Q4,
    Q2,
    Q1,
}

impl QType {
    pub const ALL: [QType; 5] = [QType::F16, QType::Q8, QType::Q4, QType::Q2, QType::Q1];

    pub fn block_bytes(self) -> usize {
        match self {
            QType::F16 => 2 * BLOCK,
            QType::Q8 => 2 + BLOCK,
            QType::Q4 => 4 + BLOCK / 2,
            QType::Q2 => 4 + BLOCK / 4,
            QType::Q1 => 4 + BLOCK / 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            QType::F16 => "f16",
            QType::Q8 => "q8",
            QType::Q4 => "q4",
            QType::Q2 => "q2",
            QType::Q1 => "q1",
        }
    }

    pub fn parse(s: &str) -> Option<QType> {
        QType::ALL.into_iter().find(|q| q.name() == s)
    }

    /// Code in the `.vn` weight table (0 is plain f32).
    pub fn code(self) -> u8 {
        match self {
            QType::F16 => 1,
            QType::Q8 => 2,
            QType::Q4 => 3,
            QType::Q2 => 4,
            QType::Q1 => 5,
        }
    }

    pub fn from_code(c: u8) -> Option<QType> {
        QType::ALL.into_iter().find(|q| q.code() == c)
    }
}

/// A quantized matrix: `rows` rows of `k` values, each row `k.div_ceil(BLOCK)` blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct QTensor {
    pub qt: QType,
    pub dims: Vec<usize>,
    pub rows: usize,
    pub k: usize,
    pub data: Vec<u8>,
}

impl QTensor {
    pub fn row_bytes(qt: QType, k: usize) -> usize {
        k.div_ceil(BLOCK) * qt.block_bytes()
    }

    /// Byte size of a tensor with these dims (`None` for a scalar or empty tensor).
    pub fn bytes_for(qt: QType, dims: &[usize]) -> Option<usize> {
        let rows = *dims.first()?;
        let n: usize = dims.iter().product();
        if rows == 0 || n == 0 {
            return None;
        }
        Some(rows * Self::row_bytes(qt, n / rows))
    }

    pub fn quantize(t: &Tensor, qt: QType) -> QTensor {
        let dims = t.dims().to_vec();
        let rows = dims.first().copied().unwrap_or(1).max(1);
        let k = t.numel() / rows;
        let rb = Self::row_bytes(qt, k);
        let mut data = vec![0u8; rows * rb];
        let src = t.data();
        let dp = SyncPtr(data.as_mut_ptr());
        parallel_for(rows, |r| {
            // SAFETY: each task writes its own row.
            let out = unsafe { std::slice::from_raw_parts_mut(dp.get().add(r * rb), rb) };
            let row = &src[r * k..(r + 1) * k];
            for (b, blk) in out.chunks_exact_mut(qt.block_bytes()).enumerate() {
                let mut v = [0.0f32; BLOCK];
                let s = &row[b * BLOCK..((b + 1) * BLOCK).min(k)];
                v[..s.len()].copy_from_slice(s);
                encode_block(qt, &v, s.len(), blk);
            }
        });
        QTensor { qt, dims, rows, k, data }
    }

    pub fn from_bytes(qt: QType, dims: Vec<usize>, data: Vec<u8>) -> Result<QTensor, String> {
        let want = Self::bytes_for(qt, &dims).ok_or("quantized tensor must be non-empty with a leading dim")?;
        if data.len() != want {
            return Err(format!("{} bytes for a {} tensor of dims {dims:?} (want {want})", data.len(), qt.name()));
        }
        let rows = dims[0];
        let k = dims.iter().product::<usize>() / rows;
        let q = QTensor { qt, dims, rows, k, data };
        let mut row = vec![0.0f32; q.k.div_ceil(BLOCK) * BLOCK];
        for r in 0..q.rows {
            q.decode_row(r, &mut row);
            if row.iter().any(|v| !v.is_finite()) {
                return Err(format!("{} tensor holds non-finite values", qt.name()));
            }
        }
        Ok(q)
    }

    fn row(&self, r: usize) -> &[u8] {
        let rb = Self::row_bytes(self.qt, self.k);
        &self.data[r * rb..(r + 1) * rb]
    }

    /// Decode row `r` into `out` (at least `k` rounded up to a block).
    pub fn decode_row(&self, r: usize, out: &mut [f32]) {
        for (b, blk) in self.row(r).chunks_exact(self.qt.block_bytes()).enumerate() {
            decode_block(self.qt, blk, (&mut out[b * BLOCK..(b + 1) * BLOCK]).try_into().unwrap());
        }
    }

    pub fn dequantize(&self) -> Tensor {
        let mut t = Tensor::empty(self.dims.clone());
        let k = self.k;
        let tp = SyncPtr(t.data_mut().as_mut_ptr());
        parallel_for(self.rows, |r| {
            let mut row = vec![0.0f32; k.div_ceil(BLOCK) * BLOCK];
            self.decode_row(r, &mut row);
            // SAFETY: each task writes its own row.
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), tp.get().add(r * k), k) };
        });
        t
    }
}

// ---------------------------------------------------------------------------
// half precision
// ---------------------------------------------------------------------------

/// f32 -> IEEE half, round to nearest even (overflow to inf, NaN kept).
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rest = m & ((1 << shift) - 1);
        let mut h = m >> shift;
        if rest > half || (rest == half && h & 1 == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rest = man & 0x1FFF;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1; // may carry into the exponent, which is still correct (up to inf)
    }
    sign | h as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: value = man * 2^-24
            return f32::from_bits(sign) + (if sign != 0 { -1.0 } else { 1.0 }) * man as f32 * (1.0 / 16_777_216.0);
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn rd16(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

fn wr16(b: &mut [u8], i: usize, v: f32) {
    b[i..i + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
}

// ---------------------------------------------------------------------------
// blocks
// ---------------------------------------------------------------------------

/// Pick `d`, `m` for `levels` uniform levels minimising the squared error of `v`, searching
/// ranges narrower than min..max (clipping a few outliers often lowers the total error).
fn fit_affine(v: &[f32], levels: usize) -> (f32, f32) {
    let (lo, hi) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    if hi <= lo {
        return (0.0, lo);
    }
    let n = (levels - 1) as f32;
    let err = |d: f32, m: f32| -> f32 {
        // the stored values are what decode will see
        let (d, m) = (f16_to_f32(f32_to_f16(d)), f16_to_f32(f32_to_f16(m)));
        v.iter()
            .map(|&x| {
                let q = if d > 0.0 { ((x - m) / d).round().clamp(0.0, n) } else { 0.0 };
                let e = d * q + m - x;
                e * e
            })
            .sum()
    };
    let mut best = ((hi - lo) / n, lo);
    let mut be = err(best.0, best.1);
    let r = hi - lo;
    const STEPS: usize = 8;
    for a in 0..=STEPS {
        for b in 0..=STEPS {
            let (l, h) = (lo + r * a as f32 * 0.03, hi - r * b as f32 * 0.03);
            if h <= l {
                continue;
            }
            let d = (h - l) / n;
            let e = err(d, l);
            if e < be {
                be = e;
                best = (d, l);
            }
        }
    }
    // refine m by least squares for the chosen grid
    let (d, m) = best;
    let mut s = 0.0;
    for &x in v {
        let q = ((x - m) / d).round().clamp(0.0, n);
        s += x - d * q;
    }
    let m2 = s / v.len() as f32;
    if err(d, m2) < be {
        (d, m2)
    } else {
        (d, m)
    }
}

/// `n` of the values are real; the rest are padding (decoded values there are never used).
fn encode_block(qt: QType, v: &[f32; BLOCK], n: usize, out: &mut [u8]) {
    if qt == QType::F16 {
        for (j, &x) in v.iter().enumerate() {
            wr16(out, 2 * j, x);
        }
        return;
    }
    let h = block_header(qt, &v[..n.max(1)]);
    encode_with(qt, &h, v, out);
}

/// The scale/offset header the encoder picks for these (real) values. Unused for F16.
pub(crate) fn block_header(qt: QType, real: &[f32]) -> [u8; 4] {
    let mut h = [0u8; 4];
    match qt {
        QType::F16 => {}
        QType::Q8 => {
            let amax = real.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
            wr16(&mut h, 0, amax / 127.0);
        }
        QType::Q4 | QType::Q2 => {
            let (d, m) = fit_affine(real, if qt == QType::Q4 { 16 } else { 4 });
            wr16(&mut h, 0, d);
            wr16(&mut h, 2, m);
        }
        QType::Q1 => {
            let m = real.iter().sum::<f32>() / real.len() as f32;
            let d = real.iter().map(|&x| (x - m).abs()).sum::<f32>() / real.len() as f32;
            wr16(&mut h, 0, d);
            wr16(&mut h, 2, m);
        }
    }
    h
}

/// Level code of `x` under header `h` (nearest representable value).
#[inline]
fn level(qt: QType, h: &[u8; 4], x: f32) -> i32 {
    match qt {
        QType::F16 => 0,
        QType::Q8 => {
            let d = rd16(h, 0);
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            (x * inv).round().clamp(-127.0, 127.0) as i32
        }
        QType::Q4 | QType::Q2 => {
            let (d, m) = (rd16(h, 0), rd16(h, 2));
            let top = if qt == QType::Q4 { 15.0 } else { 3.0 };
            if d > 0.0 {
                ((x - m) / d).round().clamp(0.0, top) as i32
            } else {
                0
            }
        }
        QType::Q1 => (x > rd16(h, 2)) as i32,
    }
}

/// The representable value nearest to `x` under header `h`.
pub(crate) fn nearest(qt: QType, h: &[u8; 4], x: f32) -> f32 {
    let q = level(qt, h, x) as f32;
    match qt {
        QType::F16 => f16_to_f32(f32_to_f16(x)),
        QType::Q8 => rd16(h, 0) * q,
        QType::Q4 | QType::Q2 => rd16(h, 0) * q + rd16(h, 2),
        QType::Q1 => rd16(h, 2) + if q > 0.0 { rd16(h, 0) } else { -rd16(h, 0) },
    }
}

/// Encode a block with a fixed header (values already on its grid keep their exact value).
pub(crate) fn encode_with(qt: QType, h: &[u8; 4], v: &[f32; BLOCK], out: &mut [u8]) {
    let q = |x: f32| level(qt, h, x) as u8;
    match qt {
        QType::F16 => {
            for (j, &x) in v.iter().enumerate() {
                wr16(out, 2 * j, x);
            }
        }
        QType::Q8 => {
            out[..2].copy_from_slice(&h[..2]);
            for (j, &x) in v.iter().enumerate() {
                out[2 + j] = level(qt, h, x) as i8 as u8;
            }
        }
        QType::Q4 => {
            out[..4].copy_from_slice(h);
            for j in 0..16 {
                out[4 + j] = q(v[j]) | (q(v[j + 16]) << 4);
            }
        }
        QType::Q2 => {
            out[..4].copy_from_slice(h);
            for j in 0..8 {
                out[4 + j] = (0..4).fold(0u8, |a, s| a | (q(v[8 * s + j]) << (2 * s)));
            }
        }
        QType::Q1 => {
            out[..4].copy_from_slice(h);
            for j in 0..BLOCK / 8 {
                out[4 + j] = (0..8).fold(0u8, |a, b| a | (q(v[8 * j + b]) << b));
            }
        }
    }
}

#[inline(always)]
fn decode_block(qt: QType, b: &[u8], out: &mut [f32; BLOCK]) {
    match qt {
        QType::F16 => {
            for (j, o) in out.iter_mut().enumerate() {
                *o = rd16(b, 2 * j);
            }
        }
        QType::Q8 => {
            let d = rd16(b, 0);
            let q: &[u8; BLOCK] = b[2..2 + BLOCK].try_into().unwrap();
            for j in 0..BLOCK {
                out[j] = d * q[j] as i8 as f32;
            }
        }
        QType::Q4 => {
            let (d, m) = (rd16(b, 0), rd16(b, 2));
            let q: &[u8; 16] = b[4..20].try_into().unwrap();
            for j in 0..16 {
                out[j] = d * (q[j] & 15) as f32 + m;
                out[j + 16] = d * (q[j] >> 4) as f32 + m;
            }
        }
        QType::Q2 => {
            let (d, m) = (rd16(b, 0), rd16(b, 2));
            let q: &[u8; 8] = b[4..12].try_into().unwrap();
            for s in 0..4 {
                for j in 0..8 {
                    out[8 * s + j] = d * ((q[j] >> (2 * s)) & 3) as f32 + m;
                }
            }
        }
        QType::Q1 => {
            let (d, m) = (rd16(b, 0), rd16(b, 2));
            let q: &[u8; 4] = b[4..8].try_into().unwrap();
            let (lo, hi) = (m - d, m + d);
            // select per bit (vectorises to and + compare + blend)
            for (j, &byte) in q.iter().enumerate() {
                for bit in 0..8 {
                    out[8 * j + bit] = if byte & (1 << bit) != 0 { hi } else { lo };
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// quantized matrix-vector products
// ---------------------------------------------------------------------------

/// `y[r] += <x[r], row>` for `R` input rows against one quantized weight row; each block is
/// decoded once into registers and used for every input row.
#[inline(always)]
fn qdot<const R: usize>(qt: QType, row: &[u8], x: &[f32], k: usize, kp: usize) -> [f32; R] {
    let mut acc = [[0.0f32; 16]; R];
    let mut w = [0.0f32; BLOCK];
    let bb = qt.block_bytes();
    for (b, blk) in row.chunks_exact(bb).enumerate() {
        decode_block(qt, blk, &mut w);
        let o = b * BLOCK;
        for (r, a) in acc.iter_mut().enumerate() {
            let xs: &[f32; BLOCK] = x[r * kp + o..r * kp + o + BLOCK].try_into().unwrap();
            for j in 0..16 {
                a[j] += w[j] * xs[j] + w[j + 16] * xs[j + 16];
            }
        }
    }
    let _ = k;
    acc.map(|mut a| {
        let mut n = 8;
        while n > 0 {
            for j in 0..n {
                a[j] += a[j + n];
            }
            n /= 2;
        }
        a[0]
    })
}

crate::multiversion! {
    fn qgemv_range(qt: QType, q: &[u8], rb: usize, x: &[f32], rows: usize, k: usize, kp: usize, o0: usize, o1: usize, out: &mut [f32]) {
        // out: [rows][o1 - o0]
        let n = o1 - o0;
        for o in o0..o1 {
            let row = &q[o * rb..(o + 1) * rb];
            macro_rules! go {
                ($r:literal) => {{
                    let v = qdot::<$r>(qt, row, x, k, kp);
                    for r in 0..$r {
                        out[r * n + o - o0] = v[r];
                    }
                }};
            }
            match rows {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                _ => go!(4),
            }
        }
    }
}

/// x86 kernels: every format decodes to `d * q + m` with float codes `q` built in registers
/// (F16C for halves, SSE4.1 widening for bytes, a bit-mask table for Q1), so the inner loop
/// is two vector ops per weight and a block costs a few cycles; `m * sum(x)` per block is
/// precomputed.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{QType, BLOCK};
    use std::arch::x86_64::*;

    const fn bit_table() -> [[f32; 8]; 256] {
        let mut t = [[0.0f32; 8]; 256];
        let mut b = 0;
        while b < 256 {
            let mut j = 0;
            while j < 8 {
                if (b >> j) & 1 == 1 {
                    t[b][j] = 1.0;
                }
                j += 1;
            }
            b += 1;
        }
        t
    }
    static BITS: [[f32; 8]; 256] = bit_table();

    pub fn available() -> bool {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| is_x86_feature_detected!("avx") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("sse4.1"))
    }

    #[inline(always)]
    unsafe fn widen8(v: __m128i) -> __m256 {
        // bytes 0..8 (unsigned) -> 8 floats
        let a = _mm_cvtepu8_epi32(v);
        let b = _mm_cvtepu8_epi32(_mm_srli_si128::<4>(v));
        _mm256_cvtepi32_ps(_mm256_insertf128_si256::<1>(_mm256_castsi128_si256(a), b))
    }

    #[inline(always)]
    unsafe fn widen8_signed(p: *const u8) -> __m256 {
        let a = _mm_cvtepi8_epi32(_mm_cvtsi32_si128((p as *const i32).read_unaligned()));
        let b = _mm_cvtepi8_epi32(_mm_cvtsi32_si128((p.add(4) as *const i32).read_unaligned()));
        _mm256_cvtepi32_ps(_mm256_insertf128_si256::<1>(_mm256_castsi128_si256(a), b))
    }

    /// Codes and (d, m) of one block.
    #[inline(always)]
    unsafe fn decode(qt: QType, b: *const u8, c: &mut [__m256; 4]) -> (f32, f32) {
        let hdr = || {
            let h = _mm_cvtph_ps(_mm_cvtsi32_si128((b as *const i32).read_unaligned()));
            (_mm_cvtss_f32(h), _mm_cvtss_f32(_mm_shuffle_ps::<1>(h, h)))
        };
        match qt {
            QType::F16 => {
                for (k, v) in c.iter_mut().enumerate() {
                    *v = _mm256_cvtph_ps(_mm_loadu_si128(b.add(16 * k) as *const __m128i));
                }
                (1.0, 0.0)
            }
            QType::Q8 => {
                let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((b as *const u16).read_unaligned() as i32)));
                for (k, v) in c.iter_mut().enumerate() {
                    *v = widen8_signed(b.add(2 + 8 * k));
                }
                (d, 0.0)
            }
            QType::Q4 => {
                let v = _mm_loadu_si128(b.add(4) as *const __m128i);
                let mask = _mm_set1_epi8(15);
                let lo = _mm_and_si128(v, mask);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v), mask);
                c[0] = widen8(lo);
                c[1] = widen8(_mm_srli_si128::<8>(lo));
                c[2] = widen8(hi);
                c[3] = widen8(_mm_srli_si128::<8>(hi));
                hdr()
            }
            QType::Q2 => {
                let v = _mm_loadl_epi64(b.add(4) as *const __m128i);
                let mask = _mm_set1_epi8(3);
                c[0] = widen8(_mm_and_si128(v, mask));
                c[1] = widen8(_mm_and_si128(_mm_srli_epi16::<2>(v), mask));
                c[2] = widen8(_mm_and_si128(_mm_srli_epi16::<4>(v), mask));
                c[3] = widen8(_mm_and_si128(_mm_srli_epi16::<6>(v), mask));
                hdr()
            }
            QType::Q1 => {
                for (k, v) in c.iter_mut().enumerate() {
                    *v = _mm256_loadu_ps(BITS[*b.add(4 + k) as usize].as_ptr());
                }
                // m - d + 2d * bit
                let (d, m) = hdr();
                (2.0 * d, m - d)
            }
        }
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    }

    #[inline(always)]
    unsafe fn row_dot<const R: usize>(qt: QType, q: *const u8, nblk: usize, x: *const f32, kp: usize, xsum: &[f32]) -> [f32; R] {
        let bb = qt.block_bytes();
        let mut acc = [_mm256_setzero_ps(); R];
        let mut msum = [0.0f32; R];
        let mut c = [_mm256_setzero_ps(); 4];
        for b in 0..nblk {
            let (d, m) = decode(qt, q.add(b * bb), &mut c);
            let dv = _mm256_set1_ps(d);
            for r in 0..R {
                let xr = x.add(r * kp + b * BLOCK);
                let s01 = _mm256_add_ps(_mm256_mul_ps(c[0], _mm256_loadu_ps(xr)), _mm256_mul_ps(c[1], _mm256_loadu_ps(xr.add(8))));
                let s23 = _mm256_add_ps(_mm256_mul_ps(c[2], _mm256_loadu_ps(xr.add(16))), _mm256_mul_ps(c[3], _mm256_loadu_ps(xr.add(24))));
                acc[r] = _mm256_add_ps(acc[r], _mm256_mul_ps(dv, _mm256_add_ps(s01, s23)));
                msum[r] += m * xsum[r * nblk + b];
            }
        }
        let mut out = [0.0f32; R];
        for r in 0..R {
            out[r] = hsum(acc[r]) + msum[r];
        }
        out
    }

    /// Output columns `o0..o1` for `rows` padded input rows; `out: [rows][o1 - o0]`.
    #[target_feature(enable = "avx,f16c,sse4.1")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn qgemv_range(qt: QType, q: &[u8], rb: usize, x: &[f32], xsum: &[f32], rows: usize, kp: usize, o0: usize, o1: usize, out: &mut [f32]) {
        let nblk = kp / BLOCK;
        let n = o1 - o0;
        for o in o0..o1 {
            let row = q.as_ptr().add(o * rb);
            macro_rules! go {
                ($r:literal) => {{
                    let v = row_dot::<$r>(qt, row, nblk, x.as_ptr(), kp, xsum);
                    for r in 0..$r {
                        out[r * n + o - o0] = v[r];
                    }
                }};
            }
            match rows {
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                _ => go!(4),
            }
        }
    }
}

/// AArch64 kernels, same scheme as the x86 ones: float codes built in NEON registers
/// (`fcvtl` for half blocks; block scales use the exact `bits << 13` then `x 2^112`
/// conversion, valid for every finite half, which is all a loaded tensor can hold), fused
/// multiply-adds per block.
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{QType, BLOCK};
    use std::arch::aarch64::*;

    const fn bit_table() -> [[f32; 8]; 256] {
        let mut t = [[0.0f32; 8]; 256];
        let mut b = 0;
        while b < 256 {
            let mut j = 0;
            while j < 8 {
                if (b >> j) & 1 == 1 {
                    t[b][j] = 1.0;
                }
                j += 1;
            }
            b += 1;
        }
        t
    }
    static BITS: [[f32; 8]; 256] = bit_table();
    const TWO_112: f32 = 5.192_297e33; // 2^112

    #[inline(always)]
    fn half(h: u16) -> f32 {
        let v = f32::from_bits(((h & 0x7FFF) as u32) << 13) * TWO_112;
        if h & 0x8000 != 0 {
            -v
        } else {
            v
        }
    }

    #[inline(always)]
    unsafe fn u8x8_to_f32(v: uint8x8_t) -> [float32x4_t; 2] {
        let w = vmovl_u8(v);
        [vcvtq_f32_u32(vmovl_u16(vget_low_u16(w))), vcvtq_f32_u32(vmovl_u16(vget_high_u16(w)))]
    }

    #[inline(always)]
    unsafe fn decode(qt: QType, b: *const u8, c: &mut [float32x4_t; 8]) -> (f32, f32) {
        let hdr = || (half((b as *const u16).read_unaligned()), half((b.add(2) as *const u16).read_unaligned()));
        match qt {
            QType::F16 => {
                // fcvtl / fcvtl2: hardware half -> single (AArch64 baseline FP)
                for k in 0..4 {
                    let v = vld1q_u16(b.add(16 * k) as *const u16);
                    let (lo, hi): (float32x4_t, float32x4_t);
                    std::arch::asm!("fcvtl {lo:v}.4s, {v:v}.4h", "fcvtl2 {hi:v}.4s, {v:v}.8h", v = in(vreg) v, lo = out(vreg) lo, hi = out(vreg) hi, options(pure, nomem, nostack));
                    c[2 * k] = lo;
                    c[2 * k + 1] = hi;
                }
                (1.0, 0.0)
            }
            QType::Q8 => {
                let d = half((b as *const u16).read_unaligned());
                for k in 0..2 {
                    let v = vld1q_s8(b.add(2 + 16 * k) as *const i8);
                    let (lo, hi) = (vmovl_s8(vget_low_s8(v)), vmovl_s8(vget_high_s8(v)));
                    c[4 * k] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
                    c[4 * k + 1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
                    c[4 * k + 2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
                    c[4 * k + 3] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
                }
                (d, 0.0)
            }
            QType::Q4 => {
                let v = vld1q_u8(b.add(4));
                let lo = vandq_u8(v, vdupq_n_u8(15));
                let hi = vshrq_n_u8::<4>(v);
                [c[0], c[1]] = u8x8_to_f32(vget_low_u8(lo));
                [c[2], c[3]] = u8x8_to_f32(vget_high_u8(lo));
                [c[4], c[5]] = u8x8_to_f32(vget_low_u8(hi));
                [c[6], c[7]] = u8x8_to_f32(vget_high_u8(hi));
                hdr()
            }
            QType::Q2 => {
                let v = vld1_u8(b.add(4));
                let m = vdup_n_u8(3);
                [c[0], c[1]] = u8x8_to_f32(vand_u8(v, m));
                [c[2], c[3]] = u8x8_to_f32(vand_u8(vshr_n_u8::<2>(v), m));
                [c[4], c[5]] = u8x8_to_f32(vand_u8(vshr_n_u8::<4>(v), m));
                [c[6], c[7]] = u8x8_to_f32(vshr_n_u8::<6>(v));
                hdr()
            }
            QType::Q1 => {
                for k in 0..4 {
                    let t = BITS[*b.add(4 + k) as usize].as_ptr();
                    c[2 * k] = vld1q_f32(t);
                    c[2 * k + 1] = vld1q_f32(t.add(4));
                }
                let (d, m) = hdr();
                (2.0 * d, m - d)
            }
        }
    }

    #[inline(always)]
    unsafe fn row_dot<const R: usize>(qt: QType, q: *const u8, nblk: usize, x: *const f32, kp: usize, xsum: &[f32]) -> [f32; R] {
        let bb = qt.block_bytes();
        let mut acc = [vdupq_n_f32(0.0); R];
        let mut msum = [0.0f32; R];
        let mut c = [vdupq_n_f32(0.0); 8];
        for b in 0..nblk {
            let (d, m) = decode(qt, q.add(b * bb), &mut c);
            for r in 0..R {
                let xr = x.add(r * kp + b * BLOCK);
                let mut s0 = vmulq_f32(c[0], vld1q_f32(xr));
                let mut s1 = vmulq_f32(c[1], vld1q_f32(xr.add(4)));
                for k in (2..8).step_by(2) {
                    s0 = vfmaq_f32(s0, c[k], vld1q_f32(xr.add(4 * k)));
                    s1 = vfmaq_f32(s1, c[k + 1], vld1q_f32(xr.add(4 * k + 4)));
                }
                acc[r] = vfmaq_n_f32(acc[r], vaddq_f32(s0, s1), d);
                msum[r] += m * xsum[r * nblk + b];
            }
        }
        let mut out = [0.0f32; R];
        for r in 0..R {
            out[r] = vaddvq_f32(acc[r]) + msum[r];
        }
        out
    }

    /// Output columns `o0..o1` for `rows` padded input rows; `out: [rows][o1 - o0]`.
    #[allow(clippy::too_many_arguments)]
    pub fn qgemv_range(qt: QType, q: &[u8], rb: usize, x: &[f32], xsum: &[f32], rows: usize, kp: usize, o0: usize, o1: usize, out: &mut [f32]) {
        let nblk = kp / BLOCK;
        let n = o1 - o0;
        assert!(q.len() >= o1 * rb && x.len() >= rows * kp && xsum.len() >= rows * nblk);
        for o in o0..o1 {
            // SAFETY: bounds checked above; NEON is part of the AArch64 baseline.
            unsafe {
                let row = q.as_ptr().add(o * rb);
                macro_rules! go {
                    ($r:literal) => {{
                        let v = row_dot::<$r>(qt, row, nblk, x.as_ptr(), kp, xsum);
                        for r in 0..$r {
                            out[r * n + o - o0] = v[r];
                        }
                    }};
                }
                match rows {
                    1 => go!(1),
                    2 => go!(2),
                    3 => go!(3),
                    _ => go!(4),
                }
            }
        }
    }
}

/// `y = act(x @ w^T + b)` with `x: [rows, k]` (rows <= 4) and a quantized `w: [out, k]`,
/// reading the weights in their stored format.
pub fn linear_q(x: &Tensor, w: &QTensor, b: Option<&Tensor>, act: Act) -> Tensor {
    let k = w.k;
    assert_eq!(x.dim(-1), k, "linear_q: input features {} != weight {}", x.dim(-1), k);
    let rows = x.numel() / k;
    assert!(rows <= 4, "linear_q handles at most 4 rows");
    let outf = w.rows;
    let mut od = x.dims().to_vec();
    *od.last_mut().unwrap() = outf;
    let mut y = Tensor::empty(od);
    let kp = k.div_ceil(BLOCK) * BLOCK;
    // inputs padded to whole blocks (padded weights are zero, padded inputs too)
    let mut xp = vec![0.0f32; rows * kp];
    for r in 0..rows {
        xp[r * kp..r * kp + k].copy_from_slice(&x.data()[r * k..(r + 1) * k]);
    }
    let rb = QTensor::row_bytes(w.qt, k);
    let nblk = kp / BLOCK;
    let xsum: Vec<f32> = xp.chunks_exact(BLOCK).map(|c| c.iter().sum()).collect();
    #[cfg(target_arch = "x86_64")]
    let simd = x86::available();
    #[cfg(target_arch = "aarch64")]
    let simd = true;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let simd = false;
    let _ = (&xsum, nblk);
    let per = ((64 * 1024) / rb.max(1)).clamp(1, 256);
    let yp = SyncPtr(y.data_mut().as_mut_ptr());
    let bias = b.map(|b| b.data());
    parallel_for(outf.div_ceil(per), |t| {
        let (o0, o1) = (t * per, ((t + 1) * per).min(outf));
        let mut tmp = vec![0.0f32; rows * (o1 - o0)];
        if simd {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the CPU features were detected at run time.
            unsafe {
                x86::qgemv_range(w.qt, &w.data, rb, &xp, &xsum, rows, kp, o0, o1, &mut tmp)
            };
            #[cfg(target_arch = "aarch64")]
            arm::qgemv_range(w.qt, &w.data, rb, &xp, &xsum, rows, kp, o0, o1, &mut tmp);
        } else {
            qgemv_range(w.qt, &w.data, rb, &xp, rows, k, kp, o0, o1, &mut tmp);
        }
        for r in 0..rows {
            for o in o0..o1 {
                let v = act.apply(tmp[r * (o1 - o0) + o - o0] + bias.map_or(0.0, |b| b[o]));
                // SAFETY: each task writes its own columns o0..o1.
                unsafe { *yp.get().add(r * outf + o) = v };
            }
        }
    });
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    #[test]
    fn half_conversion() {
        for &x in &[0.0f32, -0.0, 1.0, -2.5, 65504.0, 6.1e-5, 5.96e-8, 1e-9, 1.2345, -1234.5, 1e6] {
            let h = f16_to_f32(f32_to_f16(x));
            let want = if x.abs() > 65520.0 { f32::INFINITY.copysign(x) } else { x };
            if want.is_infinite() {
                assert_eq!(h, want);
            } else {
                assert!((h - want).abs() <= want.abs() * 1e-3 + 6e-8, "{x} -> {h}");
            }
        }
        // every half survives the round trip exactly
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(f), h, "{h:#x} {f}");
        }
    }

    /// Relative RMS error per format on Gaussian weights; also checks every row length,
    /// including ones that are not a multiple of the block.
    #[test]
    fn roundtrip_error_is_bounded() {
        let mut rng = Rng::new(5);
        for k in [1, 7, 32, 33, 100, 1000] {
            let t = Tensor::randn([9, k], &mut rng);
            for qt in QType::ALL {
                let q = QTensor::quantize(&t, qt);
                assert_eq!(q.data.len(), QTensor::bytes_for(qt, &[9, k]).unwrap());
                let back = q.dequantize();
                let (mut e, mut s) = (0.0f64, 0.0f64);
                for (a, b) in t.data().iter().zip(back.data()) {
                    e += ((a - b) as f64).powi(2);
                    s += (*a as f64).powi(2);
                }
                let rel = (e / s).sqrt();
                let bound = match qt {
                    QType::F16 => 1e-3,
                    QType::Q8 => 0.012,
                    QType::Q4 => 0.12,
                    QType::Q2 => 0.45,
                    QType::Q1 => 0.75,
                };
                assert!(rel < bound, "{qt:?} k={k}: rel rms {rel}");
                let q2 = QTensor::from_bytes(qt, q.dims.clone(), q.data.clone()).unwrap();
                assert_eq!(q2.dequantize().data(), back.data());
            }
        }
    }

    #[test]
    fn linear_q_matches_dequantized() {
        let mut rng = Rng::new(6);
        for (rows, k, n) in [(1, 4096, 100), (2, 77, 33), (3, 32, 5), (4, 1000, 257)] {
            let x = Tensor::randn([rows, k], &mut rng);
            let w = Tensor::randn([n, k], &mut rng);
            let b = Tensor::randn([n], &mut rng);
            for qt in QType::ALL {
                let q = QTensor::quantize(&w, qt);
                let got = linear_q(&x, &q, Some(&b), Act::Relu);
                let want = crate::kernels::linalg::linear(&x, &q.dequantize(), Some(&b), Act::Relu);
                assert!(got.allclose(&want, 1e-4, 1e-3), "{qt:?} {rows}x{k}x{n}: {}", got.max_abs_diff(&want));
            }
        }
    }

    #[test]
    fn rejects_bad_payloads() {
        assert!(QTensor::from_bytes(QType::Q4, vec![2, 3], vec![0; 39]).is_err());
        assert!(QTensor::from_bytes(QType::Q8, vec![], vec![]).is_err());
        // a NaN scale
        let mut b = vec![0u8; 34];
        b[..2].copy_from_slice(&0x7E00u16.to_le_bytes());
        b[2] = 1;
        assert!(QTensor::from_bytes(QType::Q8, vec![1, 32], b).is_err());
    }
}
