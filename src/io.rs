//! A tiny named-tensor file format (`.vt`), trivially writable from Python with `struct`.
//!
//! ```text
//! magic  b"VTNS"  | u32 version (=1) | u32 count
//! count x { u32 name_len | name (utf-8) | u32 ndim | ndim x u64 dim | f32 data (little-endian) }
//! ```

use crate::tensor::Tensor;
use std::io::{self, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 4] = b"VTNS";

pub fn save(path: impl AsRef<Path>, tensors: &[(String, Tensor)]) -> io::Result<()> {
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(MAGIC)?;
    f.write_all(&1u32.to_le_bytes())?;
    f.write_all(&(tensors.len() as u32).to_le_bytes())?;
    for (name, t) in tensors {
        f.write_all(&(name.len() as u32).to_le_bytes())?;
        f.write_all(name.as_bytes())?;
        f.write_all(&(t.ndim() as u32).to_le_bytes())?;
        for &d in t.dims() {
            f.write_all(&(d as u64).to_le_bytes())?;
        }
        for v in t.data() {
            f.write_all(&v.to_le_bytes())?;
        }
    }
    f.flush()
}

pub fn load(path: impl AsRef<Path>) -> io::Result<Vec<(String, Tensor)>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    parse(&bytes)
}

pub fn parse(b: &[u8]) -> io::Result<Vec<(String, Tensor)>> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let mut pos = 0usize;
    let mut take = |n: usize| -> io::Result<&[u8]> {
        let s = b.get(pos..pos + n).ok_or_else(|| bad("truncated .vt file"))?;
        pos += n;
        Ok(s)
    };
    if take(4)? != MAGIC {
        return Err(bad("not a .vt file"));
    }
    let u32_ = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    let ver = u32_(take(4)?);
    if ver != 1 {
        return Err(bad("unsupported .vt version"));
    }
    let count = u32_(take(4)?) as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let nl = u32_(take(4)?) as usize;
        let name = String::from_utf8(take(nl)?.to_vec()).map_err(|_| bad("bad name"))?;
        let nd = u32_(take(4)?) as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(u64::from_le_bytes(take(8)?.try_into().unwrap()) as usize);
        }
        let n: usize = dims.iter().product();
        let raw = take(n * 4)?;
        let mut t = Tensor::empty(dims);
        for (v, c) in t.data_mut().iter_mut().zip(raw.chunks_exact(4)) {
            *v = f32::from_le_bytes(c.try_into().unwrap());
        }
        out.push((name, t));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let p = std::env::temp_dir().join(format!("vanilla_io_test_{}.vt", std::process::id()));
        let ts = vec![("a.weight".to_string(), Tensor::arange([2, 3])), ("b".to_string(), Tensor::scalar(7.0))];
        save(&p, &ts).unwrap();
        let back = load(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].0, "a.weight");
        assert_eq!(back[0].1.data(), ts[0].1.data());
        assert_eq!(back[1].1.item(), 7.0);
    }
}
