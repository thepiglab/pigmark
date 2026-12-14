//! Pure-Rust NumPy `.npy` (v1.0/v2.0) reader and writer for C-contiguous float32/float64 arrays.

use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 6] = b"\x93NUMPY";

fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let key = "'shape':";
    let start = header
        .find(key)
        .context("missing 'shape' in .npy header")?
        + key.len();
    let rest = &header[start..];
    let lparen = rest.find('(').context("missing '(' in .npy shape")?;
    let rparen = rest.find(')').context("missing ')' in .npy shape")?;
    let inner = rest[lparen + 1..rparen].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            dims.push(
                trimmed
                    .parse::<usize>()
                    .with_context(|| format!("invalid dimension {trimmed:?} in .npy shape"))?,
            );
        }
    }
    Ok(dims)
}

fn parse_descr(header: &str) -> Result<String> {
    let key = "'descr':";
    let start = header
        .find(key)
        .context("missing 'descr' in .npy header")?
        + key.len();
    let rest = header[start..].trim_start();
    let quote = rest.as_bytes().first().copied().context("empty descr")?;
    ensure!(quote == b'\'' || quote == b'"', "invalid descr quoting");
    let after = &rest[1..];
    let end = after
        .find(quote as char)
        .context("unterminated descr string")?;
    Ok(after[..end].to_owned())
}

/// Read a C-order `.npy` file (`<f4` or `<f8`) into `(shape, Vec<f32>)`.
pub fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut preamble = [0u8; 8];
    reader.read_exact(&mut preamble)?;
    ensure!(&preamble[..6] == MAGIC, "not a .npy file: {}", path.display());
    let major = preamble[6];
    let header_len = match major {
        1 => {
            let mut len = [0u8; 2];
            reader.read_exact(&mut len)?;
            u16::from_le_bytes(len) as usize
        }
        2 | 3 => {
            let mut len = [0u8; 4];
            reader.read_exact(&mut len)?;
            u32::from_le_bytes(len) as usize
        }
        _ => bail!("unsupported .npy format version {major}"),
    };
    let mut hdr_bytes = vec![0u8; header_len];
    reader.read_exact(&mut hdr_bytes)?;
    let header = std::str::from_utf8(&hdr_bytes).context("invalid UTF-8 in .npy header")?;
    ensure!(
        header.contains("'fortran_order': False"),
        "Fortran-order .npy arrays are unsupported: {}",
        path.display()
    );
    let descr = parse_descr(header)?;
    let shape = parse_shape(header)?;
    let total: usize = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .context(".npy dimensions overflow")?;

    match descr.as_str() {
        "<f4" | "f4" | "=f4" => {
            let mut raw = vec![0u8; total * 4];
            reader.read_exact(&mut raw)?;
            let values = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            Ok((shape, values))
        }
        "<f8" | "f8" | "=f8" => {
            let mut raw = vec![0u8; total * 8];
            reader.read_exact(&mut raw)?;
            let values = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c) as f32)
                .collect();
            Ok((shape, values))
        }
        other => bail!("unsupported .npy dtype {other:?} (expected <f4 or <f8)"),
    }
}

/// Read a C-order `.npy` file (`<f4` or `<f8`) into `(shape, Vec<f64>)`.
pub fn read_npy_f64(path: &Path) -> Result<(Vec<usize>, Vec<f64>)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut preamble = [0u8; 8];
    reader.read_exact(&mut preamble)?;
    ensure!(&preamble[..6] == MAGIC, "not a .npy file: {}", path.display());
    let major = preamble[6];
    let header_len = match major {
        1 => {
            let mut len = [0u8; 2];
            reader.read_exact(&mut len)?;
            u16::from_le_bytes(len) as usize
        }
        2 | 3 => {
            let mut len = [0u8; 4];
            reader.read_exact(&mut len)?;
            u32::from_le_bytes(len) as usize
        }
        _ => bail!("unsupported .npy format version {major}"),
    };
    let mut hdr_bytes = vec![0u8; header_len];
    reader.read_exact(&mut hdr_bytes)?;
    let header = std::str::from_utf8(&hdr_bytes).context("invalid UTF-8 in .npy header")?;
    ensure!(
        header.contains("'fortran_order': False"),
        "Fortran-order .npy arrays are unsupported"
    );
    let descr = parse_descr(header)?;
    let shape = parse_shape(header)?;
    let total: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .context(".npy dimensions overflow")?;

    match descr.as_str() {
        "<f4" | "f4" | "=f4" => {
            let mut raw = vec![0u8; total * 4];
            reader.read_exact(&mut raw)?;
            let values = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c) as f64)
                .collect();
            Ok((shape, values))
        }
        "<f8" | "f8" | "=f8" => {
            let mut raw = vec![0u8; total * 8];
            reader.read_exact(&mut raw)?;
            let values = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect();
            Ok((shape, values))
        }
        other => bail!("unsupported .npy dtype {other:?} (expected <f4 or <f8)"),
    }
}

/// Write a 64-byte-aligned C-order `<f4` `.npy` file compatible with `np.load(mmap_mode="r")`.
pub fn write_npy_f32(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    let total: usize = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .context(".npy dimensions overflow")?;
    ensure!(
        data.len() == total,
        "data length {} does not match shape {:?}",
        data.len(),
        shape
    );
    let shape_str = match shape.len() {
        0 => "()".to_owned(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let header_body = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    );
    let unpadded = 10 + header_body.len() + 1;
    let total_hdr = unpadded.div_ceil(64) * 64;
    let header_len = total_hdr - 10;
    ensure!(
        header_len <= u16::MAX as usize,
        ".npy v1.0 header exceeds 65535 bytes"
    );

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    writer.write_all(MAGIC)?;
    writer.write_all(&[1u8, 0u8])?;
    writer.write_all(&(header_len as u16).to_le_bytes())?;
    writer.write_all(header_body.as_bytes())?;
    let padding = header_len - header_body.len() - 1;
    for _ in 0..padding {
        writer.write_all(b" ")?;
    }
    writer.write_all(b"\n")?;
    for &v in data {
        writer.write_all(&v.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}
