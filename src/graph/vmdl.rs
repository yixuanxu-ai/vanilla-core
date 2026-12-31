//! vanilla's model chunk (`vmdl`) of a `.vn` file: read and written here, by the engine, for the vanilla Python
//! package (which keeps only the meaning of the header: layers, flow, training state).
//!
//! ```text
//! payload   "VNL1" | u32 header length | u32 header CRC-32 | header (JSON) | zeros to 64 | tensors
//! header    {..., "tensors": [{"name", "shape", "dtype", "offset", "bytes", "crc", "axis"?}, ...]}
//!           offsets from the start of the tensors, 64-byte aligned; dtype f32 | fp16 | bf16 | int8 | int4
//! int8/int4 f32 scale per index of `axis`, then the codes (int4: two per byte, low nibble first); value = code * scale
//! bf16      the high 16 bits of the f32 (written by truncation)
//! ```
//!
//! A file from vanilla 0.1 (`.vnl`) is this payload alone. Reading checks the header's checksum, every tensor's,
//! and the chunk's own (built from those and the zero gaps); tensors are read straight from the file into their
//! buffers and decoded in parallel pieces. Writing encodes and checksums in parallel and writes the file atomically.

use super::json::{quote, Json};
use super::vn::{self, crc32, crc32_combine, FileSource, SliceSource, Source, PIECE};
use crate::kernels::quant::{f16_to_f32, f32_to_f16};
use crate::runtime::parallel::{parallel_for, SyncPtr};
use crate::tensor::Tensor;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;

const MAGIC: &[u8; 4] = b"VNL1";
const TAG: &[u8; 4] = b"vmdl";

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

/// How a tensor is stored.
#[derive(Clone, Debug, PartialEq)]
pub enum Store {
    F32,
    Fp16,
    Bf16,
    /// int8 codes with one scale per index of `axis` (the tensor's values are already on that grid)
    Int8 { axis: usize, scales: Vec<f32> },
    /// int4 codes (-8..7, two per byte), as int8
    Int4 { axis: usize, scales: Vec<f32> },
}

impl Store {
    fn name(&self) -> &'static str {
        match self {
            Store::F32 => "f32",
            Store::Fp16 => "fp16",
            Store::Bf16 => "bf16",
            Store::Int8 { .. } => "int8",
            Store::Int4 { .. } => "int4",
        }
    }
}

/// A model chunk as read: its header (JSON text, as written) and every tensor, decoded to f32, in table order.
pub struct ModelFile {
    pub header: String,
    pub tensors: Vec<(String, Tensor)>,
}

struct Entry {
    name: String,
    dims: Vec<usize>,
    dtype: String,
    axis: usize,
    off: usize,
    len: usize,
    crc: u32,
}

fn expected_bytes(dtype: &str, dims: &[usize], axis: usize) -> Option<usize> {
    let n = dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d))?;
    match dtype {
        "f32" => n.checked_mul(4),
        "fp16" | "bf16" => n.checked_mul(2),
        "int8" => dims.get(axis)?.checked_mul(4)?.checked_add(n),
        "int4" => dims.get(axis)?.checked_mul(4)?.checked_add(n.div_ceil(2)),
        _ => None,
    }
}

/// Read the model chunk of a `.vn` file (or a whole `.vnl` file from vanilla 0.1).
pub fn read(path: impl AsRef<Path>) -> io::Result<ModelFile> {
    read_src(&FileSource::open(path)?)
}

pub fn from_bytes(b: &[u8]) -> io::Result<ModelFile> {
    read_src(&SliceSource(b))
}

fn read_src(src: &dyn Source) -> io::Result<ModelFile> {
    let head = src.bytes(0, src.len().min(8) as usize)?;
    // (payload offset, length, chunk checksum: none for a bare .vnl)
    let (base, plen, chunk_crc) = if head.starts_with(b"VANILLA\x1a") {
        let c = vn::walk(src)?;
        let mut m = c.iter().filter(|c| &c.tag == TAG);
        match (m.next(), m.next()) {
            (Some(c), None) => (c.start, c.len, Some(c.crc)),
            (None, _) => return Err(bad("an engine graph without a vanilla model in it (written by vanilla-core itself or export_engine)")),
            _ => return Err(bad("two vanilla models in one file")),
        }
    } else {
        (0, usize::try_from(src.len()).map_err(|_| bad("file too large"))?, None)
    };
    if plen < 12 {
        return Err(bad("not a vanilla model"));
    }
    let pre = src.bytes(base, 12)?;
    if &pre[..4] != MAGIC {
        return Err(bad("not a vanilla model"));
    }
    let hlen = u32::from_le_bytes(pre[4..8].try_into().unwrap()) as usize;
    let hcrc = u32::from_le_bytes(pre[8..12].try_into().unwrap());
    if 12 + hlen > plen {
        return Err(bad("the model's header is cut short"));
    }
    let hbytes = src.bytes(base + 12, hlen)?;
    if crc32(&hbytes) != hcrc {
        return Err(bad("the model's header does not match its checksum"));
    }
    let header = String::from_utf8(hbytes).map_err(|_| bad("the model's header is not UTF-8"))?;
    let h = Json::parse(&header).map_err(bad)?;
    let tstart = (12 + hlen).next_multiple_of(64);
    let tlen = plen.checked_sub(tstart).ok_or_else(|| bad("the model's header runs past its tensors"))?;
    let table = h.get("tensors").and_then(Json::as_arr).ok_or_else(|| bad("the model's header has no tensor table"))?;
    let mut entries = Vec::with_capacity(table.len());
    for r in table {
        let s = |k: &str| r.get(k).and_then(Json::as_str).ok_or_else(|| bad(format!("tensor table: {k} missing")));
        let u = |k: &str| r.get(k).and_then(Json::as_u64).ok_or_else(|| bad(format!("tensor table: {k} missing")));
        let name = s("name")?.to_string();
        let dims: Vec<usize> = r.get("shape").and_then(Json::as_arr).ok_or_else(|| bad(format!("{name}: no shape")))?.iter().map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok())).collect::<Option<_>>().ok_or_else(|| bad(format!("{name}: bad shape")))?;
        let dtype = s("dtype")?.to_string();
        let axis = match dtype.as_str() {
            "int8" | "int4" => u("axis")? as usize,
            _ => 0,
        };
        let (off, len, crc) = (u("offset")? as usize, u("bytes")? as usize, u("crc")?);
        if expected_bytes(&dtype, &dims, axis) != Some(len) {
            return Err(bad(format!("{name}: {len} bytes do not fit a {dtype} tensor of shape {dims:?}")));
        }
        if off.checked_add(len).is_none_or(|e| e > tlen) {
            return Err(bad(format!("{name} runs past the end of the file")));
        }
        let crc = u32::try_from(crc).map_err(|_| bad(format!("{name}: bad checksum")))?;
        entries.push(Entry { name, dims, dtype, axis, off, len, crc });
    }
    let at = |e: &Entry, a: usize| base + (tstart + e.off + a) as u64;

    // f32 tensors in pieces read straight into their buffers; the others whole (they are small: 2 bytes or less
    // per value), read and decoded by one task each
    let mut pieces = Vec::new();
    let mut tensors: Vec<Tensor> = Vec::with_capacity(entries.len());
    for (i, e) in entries.iter().enumerate() {
        if e.dtype == "f32" && e.len > 0 {
            pieces.extend((0..e.len.div_ceil(PIECE)).map(|k| (i, k * PIECE, ((k + 1) * PIECE).min(e.len))));
        } else {
            pieces.push((i, 0, e.len));
        }
        tensors.push(Tensor::empty(e.dims.clone()));
    }
    let ptrs: Vec<SyncPtr<f32>> = tensors.iter_mut().map(|t| SyncPtr(t.data_mut().as_mut_ptr())).collect();
    let results: Vec<Mutex<Option<Result<u32, String>>>> = (0..pieces.len()).map(|_| Mutex::new(None)).collect();
    parallel_for(pieces.len(), |p| {
        let (i, a, b) = pieces[p];
        let e = &entries[i];
        let n: usize = e.dims.iter().product();
        let r = (|| -> Result<u32, String> {
            if e.dtype == "f32" {
                // SAFETY: piece p owns values a/4..b/4 of tensor i (allocated above with n = len / 4 values); the
                // buffer outlives the loop. Any bytes are valid f32.
                let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[i].get().add(a / 4), (b - a) / 4) };
                let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, b - a) };
                src.read_at(at(e, a), bytes).map_err(|er| er.to_string())?;
                let crc = crc32(bytes);
                for v in dst.iter_mut() {
                    *v = f32::from_bits(u32::from_le(v.to_bits()));
                }
                return Ok(crc);
            }
            let raw = src.bytes(at(e, 0), e.len).map_err(|er| er.to_string())?;
            let crc = crc32(&raw);
            if crc != e.crc {
                // decoding damaged codes would be wasted work
                return Ok(crc);
            }
            // SAFETY: this task alone writes tensor i, which has n values
            let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[i].get(), n) };
            match e.dtype.as_str() {
                "fp16" => {
                    for (v, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                        *v = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                    }
                }
                "bf16" => {
                    for (v, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                        *v = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                    }
                }
                _ => {
                    let ch = e.dims[e.axis];
                    let inner: usize = e.dims[e.axis + 1..].iter().product();
                    let (sc, codes) = raw.split_at(4 * ch);
                    let scales: Vec<f32> = sc.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    let code = |k: usize| -> i32 {
                        if e.dtype == "int8" {
                            codes[k] as i8 as i32
                        } else {
                            let q = (codes[k / 2] >> (4 * (k % 2))) & 15;
                            if q > 7 {
                                q as i32 - 16
                            } else {
                                q as i32
                            }
                        }
                    };
                    for (k, v) in dst.iter_mut().enumerate() {
                        // as vanilla 0.1 decoded: the product in double, rounded once to f32 (here exact either way)
                        *v = (code(k) as f64 * scales[k / inner.max(1) % ch] as f64) as f32;
                    }
                }
            }
            Ok(crc)
        })();
        *results[p].lock().unwrap_or_else(|x| x.into_inner()) = Some(r);
    });
    let mut crcs: Vec<Option<u32>> = vec![None; entries.len()];
    for (&(i, a, b), r) in pieces.iter().zip(results) {
        let c = r.into_inner().unwrap_or_else(|x| x.into_inner()).expect("read").map_err(|er| bad(format!("{}: {er}", entries[i].name)))?;
        crcs[i] = Some(match crcs[i] {
            None => c,
            Some(prev) => crc32_combine(prev, c, (b - a) as u64),
        });
    }
    for (i, e) in entries.iter().enumerate() {
        if crcs[i].unwrap_or(0) != e.crc {
            return Err(bad(format!("the data of {} does not match its checksum", e.name)));
        }
    }
    if let Some(cc) = chunk_crc {
        // the chunk's own checksum: the prefix and header (checked above), the tensors, the zero gaps
        let mut prefix = pre.clone();
        prefix.extend_from_slice(header.as_bytes());
        let mut spans = vec![(0usize, prefix.len(), crc32(&prefix))];
        spans.extend(entries.iter().map(|e| (tstart + e.off, e.len, e.crc)));
        vn::check_chunk(src, base, plen, cc, spans, "vmdl")?;
    }
    Ok(ModelFile { header, tensors: entries.into_iter().zip(tensors).map(|(e, t)| (e.name, t)).collect() })
}

/// One tensor's bytes in the file: borrowed from the tensor (f32 on a little-endian machine) or encoded.
enum Bytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl Bytes<'_> {
    fn get(&self) -> &[u8] {
        match self {
            Bytes::Borrowed(b) => b,
            Bytes::Owned(v) => v,
        }
    }
}

fn encode<'a>(name: &str, t: &'a Tensor, st: &Store) -> Result<Bytes<'a>, String> {
    let d = t.data();
    let axis_ok = |axis: usize, scales: &[f32]| t.dims().get(axis).is_some_and(|&c| c == scales.len());
    Ok(match st {
        Store::F32 => {
            if cfg!(target_endian = "little") {
                // SAFETY: f32 has no padding; the bytes live as long as the tensor
                Bytes::Borrowed(unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, d.len() * 4) })
            } else {
                Bytes::Owned(d.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
        }
        Store::Fp16 => {
            let mut o = Vec::with_capacity(d.len() * 2);
            for &v in d {
                let h = f32_to_f16(v);
                if v.is_finite() && h & 0x7C00 == 0x7C00 {
                    return Err(format!("{name}: {v} is too large for fp16"));
                }
                o.extend_from_slice(&h.to_le_bytes());
            }
            Bytes::Owned(o)
        }
        Store::Bf16 => Bytes::Owned(d.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()),
        Store::Int8 { axis, scales } | Store::Int4 { axis, scales } => {
            if !axis_ok(*axis, scales) {
                return Err(format!("{name}: {} scales for axis {axis} of shape {:?}", scales.len(), t.dims()));
            }
            let ch = scales.len();
            let inner: usize = t.dims()[axis + 1..].iter().product();
            let mut codes = Vec::with_capacity(d.len());
            for (k, &v) in d.iter().enumerate() {
                let q = if v == 0.0 { 0.0 } else { (v as f64 / scales[k / inner.max(1) % ch] as f64).round_ties_even() };
                if !(-128.0..=127.0).contains(&q) {
                    return Err(format!("{name}: value {v} is off its scale's grid ({q})"));
                }
                codes.push(q as i8);
            }
            let mut o: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
            if matches!(st, Store::Int8 { .. }) {
                o.extend(codes.iter().map(|&c| c as u8));
            } else {
                if codes.len() % 2 == 1 {
                    codes.push(0);
                }
                o.extend(codes.chunks_exact(2).map(|p| (p[0] as u8 & 15) | (p[1] as u8 & 15) << 4));
            }
            Bytes::Owned(o)
        }
    })
}

/// CRC-32 of `b`, in parallel pieces for large ones.
fn crc_parallel(b: &[u8]) -> u32 {
    if b.len() <= PIECE {
        return crc32(b);
    }
    let n = b.len().div_ceil(PIECE);
    let c: Vec<Mutex<u32>> = (0..n).map(|_| Mutex::new(0)).collect();
    parallel_for(n, |k| *c[k].lock().unwrap_or_else(|x| x.into_inner()) = crc32(&b[k * PIECE..((k + 1) * PIECE).min(b.len())]));
    let mut out = 0u32;
    for (k, m) in c.into_iter().enumerate() {
        let x = m.into_inner().unwrap_or_else(|x| x.into_inner());
        out = if k == 0 { x } else { crc32_combine(out, x, (((k + 1) * PIECE).min(b.len()) - k * PIECE) as u64) };
    }
    out
}

/// The parts of a file in order (borrowed where possible), and its total length.
struct Plan<'a> {
    parts: Vec<Bytes<'a>>,
    len: usize,
}

fn plan<'a>(before: &[([u8; 4], Vec<u8>)], header: &str, tensors: &'a [(String, Tensor, Store)]) -> io::Result<Plan<'a>> {
    let obj = Json::parse(header).map_err(|e| bad(format!("model header: {e}")))?;
    if !matches!(obj, Json::Obj(_)) || obj.get("tensors").is_some() {
        return Err(bad("model header: a JSON object without a tensor table (it is written here)"));
    }
    for (tag, _) in before {
        if tag == TAG {
            return Err(bad("the model chunk is written last, once"));
        }
    }
    // encode and checksum every tensor in parallel (large f32 tensors' checksums in pieces, inside)
    let enc: Vec<Mutex<Option<Result<(Bytes<'a>, u32), String>>>> = (0..tensors.len()).map(|_| Mutex::new(None)).collect();
    parallel_for(tensors.len(), |i| {
        let (name, t, st) = &tensors[i];
        let r = encode(name, t, st).map(|b| {
            let c = crc_parallel(b.get());
            (b, c)
        });
        *enc[i].lock().unwrap_or_else(|x| x.into_inner()) = Some(r);
    });
    let mut blobs = Vec::with_capacity(tensors.len());
    let (mut table, mut at) = (String::from("["), 0usize);
    for (i, ((name, t, st), m)) in tensors.iter().zip(enc).enumerate() {
        let (b, crc) = m.into_inner().unwrap_or_else(|x| x.into_inner()).expect("encoded").map_err(bad)?;
        at = at.next_multiple_of(64);
        let len = b.get().len();
        let shape = t.dims().iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        let axis = match st {
            Store::Int8 { axis, .. } | Store::Int4 { axis, .. } => format!(",\"axis\":{axis}"),
            _ => String::new(),
        };
        table += &format!("{}{{\"name\":{},\"shape\":[{shape}],\"dtype\":\"{}\",\"offset\":{at},\"bytes\":{len},\"crc\":{crc}{axis}}}", if i > 0 { "," } else { "" }, quote(name), st.name());
        blobs.push((at, b, crc));
        at += len;
    }
    table.push(']');
    let body = header.trim_end();
    let body = &body[..body.len() - 1]; // without its closing brace
    let sep = if obj == Json::Obj(vec![]) { "" } else { "," };
    let h = format!("{body}{sep}\"tensors\":{table}}}");
    // the model chunk's payload, as parts
    let mut payload: Vec<Bytes<'a>> = Vec::new();
    let mut pre = MAGIC.to_vec();
    pre.extend_from_slice(&(h.len() as u32).to_le_bytes());
    pre.extend_from_slice(&crc32(h.as_bytes()).to_le_bytes());
    pre.extend_from_slice(h.as_bytes());
    let tstart = pre.len().next_multiple_of(64);
    pre.resize(tstart, 0);
    let mut pcrc = crc32(&pre);
    let mut plen = pre.len();
    payload.push(Bytes::Owned(pre));
    for (off, b, crc) in blobs {
        let gap = tstart + off - plen;
        if gap > 0 {
            pcrc = crc32_combine(pcrc, crc32(&vec![0u8; gap]), gap as u64);
            payload.push(Bytes::Owned(vec![0u8; gap]));
            plen += gap;
        }
        let l = b.get().len();
        pcrc = crc32_combine(pcrc, crc, l as u64);
        payload.push(b);
        plen += l;
    }
    // the .vn container around it: the chunks given first, then the model
    let mut parts: Vec<Bytes<'a>> = vec![Bytes::Owned(vec![0u8; 32])];
    let mut len = 32usize;
    let mut n = 0u32;
    let mut chunk = |tag: &[u8; 4], plen: usize, crc: u32, parts: &mut Vec<Bytes<'a>>, len: &mut usize| {
        let start = vn::chunk_start(*len);
        let mut h = vec![0u8; start - *len];
        h.extend_from_slice(tag);
        h.extend_from_slice(&[0; 4]);
        h.extend_from_slice(&(plen as u64).to_le_bytes());
        h.extend_from_slice(&crc.to_le_bytes());
        h.extend_from_slice(&[0; 4]);
        *len = start + 24;
        parts.push(Bytes::Owned(h));
        n += 1;
    };
    for (tag, p) in before {
        chunk(tag, p.len(), crc32(p), &mut parts, &mut len);
        parts.push(Bytes::Owned(p.clone()));
        len += p.len();
    }
    chunk(TAG, plen, pcrc, &mut parts, &mut len);
    parts.extend(payload);
    len += plen;
    let mut head = Vec::with_capacity(32);
    head.extend_from_slice(b"VANILLA\x1a");
    head.extend_from_slice(&1u16.to_le_bytes());
    head.extend_from_slice(&0u16.to_le_bytes());
    head.extend_from_slice(&n.to_le_bytes());
    head.extend_from_slice(&(len as u64).to_le_bytes());
    head.extend_from_slice(&[0; 4]);
    let c = crc32(&head);
    head.extend_from_slice(&c.to_le_bytes());
    parts[0] = Bytes::Owned(head);
    Ok(Plan { parts, len })
}

/// A `.vn` file: the chunks `before` (META, the engine's program...), then the model chunk with `header` (a JSON
/// object; its tensor table is added here) and `tensors`.
pub fn to_bytes(before: &[([u8; 4], Vec<u8>)], header: &str, tensors: &[(String, Tensor, Store)]) -> io::Result<Vec<u8>> {
    let p = plan(before, header, tensors)?;
    let mut out = Vec::with_capacity(p.len);
    for b in &p.parts {
        out.extend_from_slice(b.get());
    }
    Ok(out)
}

/// Write [`to_bytes`] to `path` atomically: the file is either the old one or the complete new one, never part of
/// it (written to a temporary file beside it, flushed to disk, then renamed over it). The tensors are written from
/// their own memory, without a copy of the whole file.
pub fn write(path: impl AsRef<Path>, before: &[([u8; 4], Vec<u8>)], header: &str, tensors: &[(String, Tensor, Store)]) -> io::Result<()> {
    let p = plan(before, header, tensors)?;
    let path = path.as_ref();
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let base = path.file_name().ok_or_else(|| bad("no file name"))?.to_string_lossy().into_owned();
    let tmp = dir.join(format!(".{base}.{}.tmp", std::process::id()));
    let r = (|| -> io::Result<()> {
        let mut f = io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        for b in &p.parts {
            f.write_all(b.get())?;
        }
        let f = f.into_inner().map_err(|e| e.into_error())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::rng::Rng;

    fn grid(t: &Tensor, axis: usize, levels: f32) -> (Tensor, Vec<f32>) {
        // round t to a per-channel grid, as vanilla's quantizer does (scale = amax / levels)
        let d = t.dims().to_vec();
        let (ch, inner) = (d[axis], d[axis + 1..].iter().product::<usize>());
        let mut s = vec![0f32; ch];
        for (k, v) in t.data().iter().enumerate() {
            let c = k / inner % ch;
            s[c] = s[c].max(v.abs() / levels);
        }
        let mut out = t.clone();
        for (k, v) in out.data_mut().iter_mut().enumerate() {
            let sc = s[k / inner % ch];
            *v = if sc == 0.0 { 0.0 } else { (*v / sc).round() * sc };
        }
        (out, s)
    }

    fn sample() -> Vec<(String, Tensor, Store)> {
        let mut r = Rng::new(3);
        let w = Tensor::randn([6, 5, 3], &mut r);
        let (q8, s8) = grid(&w, 0, 127.0);
        let (q4, s4) = grid(&Tensor::randn([7, 3], &mut r), 1, 7.0);
        let mut h = Tensor::randn([9], &mut r);
        for v in h.data_mut() {
            *v = f16_to_f32(f32_to_f16(*v));
        }
        vec![
            ("a.weight".into(), w, Store::F32),
            ("big".into(), Tensor::randn([1100, 1000], &mut r), Store::F32),
            ("q8".into(), q8, Store::Int8 { axis: 0, scales: s8 }),
            ("q4".into(), q4, Store::Int4 { axis: 1, scales: s4 }),
            ("h".into(), h, Store::Fp16),
            ("bf".into(), Tensor::randn([5], &mut r), Store::Bf16),
            ("train/m/a \"quoted\"".into(), Tensor::zeros([0]), Store::F32),
        ]
    }

    #[test]
    fn round_trips_every_store_through_bytes_and_files() {
        let t = sample();
        let before = vec![(*b"META", b"some meta".to_vec())];
        let header = r#"{"vanilla":"0.3","meta":{"name":"m"},"training":null}"#;
        let b = to_bytes(&before, header, &t).unwrap();
        let path = std::env::temp_dir().join(format!("vanilla-vmdl-{}.vn", std::process::id()));
        write(&path, &before, header, &t).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b, "write == to_bytes");
        for m in [from_bytes(&b).unwrap(), read(&path).unwrap()] {
            let h = Json::parse(&m.header).unwrap();
            assert_eq!(h.get("meta").unwrap().get("name").unwrap().as_str(), Some("m"));
            assert_eq!(m.tensors.len(), t.len());
            for ((n, x), (n0, y, st)) in m.tensors.iter().zip(&t) {
                assert_eq!(n, n0);
                assert_eq!(x.dims(), y.dims());
                for (a, b) in x.data().iter().zip(y.data()) {
                    let want = if *st == Store::Bf16 { f32::from_bits(b.to_bits() & 0xFFFF_0000) } else { *b };
                    assert_eq!(a.to_bits(), want.to_bits(), "{n}");
                }
            }
        }
        // the engine skips the model chunk: META only, so it is not a graph (but the container is valid)
        assert!(vn::walk(&SliceSource(&b)).is_ok());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn every_byte_is_checked() {
        let t: Vec<_> = sample().into_iter().filter(|(n, _, _)| n != "big").collect();
        let b = to_bytes(&[], r#"{"x":1}"#, &t).unwrap();
        for at in 0..b.len() {
            let mut c = b.clone();
            c[at] ^= 0x08;
            // (a flipped tag of the model chunk: the file then has no model chunk, also an error)
            assert!(from_bytes(&c).is_err(), "flip at {at} of {} accepted", b.len());
        }
        for cut in [1, 7, b.len() / 2] {
            assert!(from_bytes(&b[..b.len() - cut]).is_err());
        }
    }

    #[test]
    fn reads_bare_payloads_and_rejects_misuse() {
        let t = sample();
        let b = to_bytes(&[], "{}", &t).unwrap();
        // the payload alone (a vanilla 0.1 .vnl file)
        let c = vn::walk(&SliceSource(&b)).unwrap();
        let p = &b[c[0].start as usize..][..c[0].len];
        let m = from_bytes(p).unwrap();
        assert_eq!(m.tensors.len(), t.len());
        assert!(Json::parse(&m.header).unwrap().get("tensors").is_some());
        assert!(to_bytes(&[], "[]", &t).is_err());
        assert!(to_bytes(&[], r#"{"tensors":[]}"#, &t).is_err());
        assert!(to_bytes(&[(*TAG, vec![])], "{}", &t).is_err());
        let w = Tensor::from_vec(vec![1.0, 2.0], [2]);
        assert!(to_bytes(&[], "{}", &[("w".into(), w.clone(), Store::Int8 { axis: 0, scales: vec![0.001, 1.0] })]).is_err(), "off the grid");
        assert!(to_bytes(&[], "{}", &[("w".into(), w.clone(), Store::Int8 { axis: 0, scales: vec![1.0] })]).is_err(), "scale count");
        assert!(to_bytes(&[], "{}", &[("w".into(), Tensor::from_vec(vec![1e6], [1]), Store::Fp16)]).is_err(), "fp16 overflow");
        assert!(from_bytes(b"VNL1").is_err());
        assert!(from_bytes(&vn::to_bytes(&crate::graph::Graph::default()).unwrap_or_default()).is_err());
    }
}
