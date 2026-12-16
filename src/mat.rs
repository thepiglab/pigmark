//! Zero-dependency pure-Rust MATLAB Level 5 (`.mat`) and ZIP streaming reader.
//!
//! Designed for high-throughput, zero-MATLAB ingestion of EEG corpora such as
//! `g.Pangolin` 256-channel uHD EEG (`S1.zip`..`S5.zip` containing `Sx_meta_data.mat`
//! and `Sx_run01.mat`..`Sx_run10.mat`).
//!
//! Supports:
//! - RFC 1951 raw DEFLATE decompression (stored, fixed Huffman, dynamic Huffman)
//! - RFC 1950 zlib stream decompression with Adler-32 integrity verification
//! - ZIP archive Central Directory parsing (`STORE` + `DEFLATE`, ZIP64 aware) for
//!   streaming single `.mat` members out of multi-GB archives without unpacking to disk
//! - MATLAB Level 5 `.mat` files (little-endian `IM` and big-endian `MI`, `miCOMPRESSED`,
//!   standard and 4-byte small data elements, numeric arrays, `mxCHAR_CLASS`, `mxCELL_CLASS`)
//!   with MATLAB column-major -> row-major conversion.

use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

// ---------------------------------------------------------------------------
// 1. Pure-Rust RFC 1951 DEFLATE & RFC 1950 zlib inflater
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    #[inline(always)]
    fn fill(&mut self) {
        while self.bit_cnt <= 56 && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u64) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    #[inline(always)]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_cnt < n {
            self.fill();
            ensure!(self.bit_cnt >= n, "unexpected EOF in DEFLATE stream");
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        self.align_byte();
        let mut out = Vec::with_capacity(n);
        while out.len() < n && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xff) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
        let rem = n - out.len();
        ensure!(
            self.byte_pos + rem <= self.data.len(),
            "unexpected EOF reading stored DEFLATE block"
        );
        out.extend_from_slice(&self.data[self.byte_pos..self.byte_pos + rem]);
        self.byte_pos += rem;
        Ok(out)
    }
}

const MAX_BITS: usize = 15;
const FAST_BITS: u32 = 9;
const FAST_MASK: usize = (1 << FAST_BITS) - 1;

struct HuffTable {
    /// Fast lookup table for codes up to `FAST_BITS`: `(symbol << 5) | bit_len`, or `0` if slow path.
    fast: Vec<u32>,
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            ensure!(
                (len as usize) <= MAX_BITS,
                "invalid Huffman code length {len}"
            );
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0usize; MAX_BITS + 1];
        let mut total = 0usize;
        for bits in 1..=MAX_BITS {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        let mut cur_off = offsets;
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let l = len as usize;
                symbols[cur_off[l]] = sym as u16;
                cur_off[l] += 1;
            }
        }

        // Build LSB-first fast table for codes <= FAST_BITS
        let mut fast = vec![0u32; 1 << FAST_BITS];
        let mut code = 0u32;
        for bits in 1..=MAX_BITS {
            code <<= 1;
            let cnt = counts[bits] as usize;
            if bits <= FAST_BITS as usize {
                let step = 1usize << bits;
                let off = offsets[bits];
                for i in 0..cnt {
                    let sym = symbols[off + i] as u32;
                    let rev = reverse_bits(code, bits as u32) as usize;
                    let entry = (sym << 5) | (bits as u32);
                    let mut idx = rev;
                    while idx < fast.len() {
                        fast[idx] = entry;
                        idx += step;
                    }
                    code += 1;
                }
            } else {
                code += cnt as u32;
            }
        }

        Ok(Self {
            fast,
            counts,
            symbols,
        })
    }

    #[inline(always)]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        if br.bit_cnt < MAX_BITS as u32 {
            br.fill();
        }
        if br.bit_cnt >= FAST_BITS {
            let entry = self.fast[(br.bit_buf as usize) & FAST_MASK];
            if entry != 0 {
                let len = entry & 31;
                br.bit_buf >>= len;
                br.bit_cnt -= len;
                return Ok((entry >> 5) as u16);
            }
        }
        // Fallback bit-by-bit decode for codes > FAST_BITS or near EOF
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=MAX_BITS {
            let bit = br.read_bits(1)? as i32;
            code |= bit;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("invalid Huffman code in DEFLATE stream")
    }
}

#[inline(always)]
fn reverse_bits(mut v: u32, n: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn fixed_tables() -> (HuffTable, HuffTable) {
    let mut lit = vec![0u8; 288];
    for i in 0..=143 {
        lit[i] = 8;
    }
    for i in 144..=255 {
        lit[i] = 9;
    }
    for i in 256..=279 {
        lit[i] = 7;
    }
    for i in 280..=287 {
        lit[i] = 8;
    }
    let dist = vec![5u8; 32];
    (
        HuffTable::from_lengths(&lit).unwrap(),
        HuffTable::from_lengths(&dist).unwrap(),
    )
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

/// Decompress a raw RFC 1951 DEFLATE byte stream.
pub fn inflate_raw(input: &[u8], expected_size: Option<usize>) -> Result<Vec<u8>> {
    let mut br = BitReader::new(input);
    let mut out = Vec::with_capacity(expected_size.unwrap_or(input.len().saturating_mul(2)));
    let (fixed_lit, fixed_dist) = fixed_tables();

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored uncompressed block
                let hdr = br.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                ensure!(
                    len == !nlen,
                    "corrupt stored DEFLATE block length {len} vs !{nlen}"
                );
                let block = br.read_aligned_bytes(len as usize)?;
                out.extend_from_slice(&block);
            }
            1 | 2 => {
                let (dyn_lit, dyn_dist);
                let (lit_tab, dist_tab) = if btype == 1 {
                    (&fixed_lit, &fixed_dist)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tab = HuffTable::from_lengths(&cl_lens)?;
                    let total_lens = hlit + hdist;
                    let mut lens = Vec::with_capacity(total_lens);
                    while lens.len() < total_lens {
                        let sym = cl_tab.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens
                                    .last()
                                    .context("DEFLATE repeat code 16 with no previous length")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                lens.extend(std::iter::repeat_n(prev, rep));
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.extend(std::iter::repeat_n(0u8, rep));
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.extend(std::iter::repeat_n(0u8, rep));
                            }
                            _ => bail!("invalid code-length symbol {sym}"),
                        }
                    }
                    ensure!(
                        lens.len() == total_lens,
                        "DEFLATE code length overflow ({} != {total_lens})",
                        lens.len()
                    );
                    dyn_lit = HuffTable::from_lengths(&lens[..hlit])?;
                    dyn_dist = HuffTable::from_lengths(&lens[hlit..])?;
                    (&dyn_lit, &dyn_dist)
                };

                loop {
                    let sym = lit_tab.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let li = (sym - 257) as usize;
                        ensure!(li < LEN_BASE.len(), "invalid DEFLATE length symbol {sym}");
                        let length = LEN_BASE[li] as usize
                            + br.read_bits(LEN_EXTRA[li] as u32)? as usize;
                        let di = dist_tab.decode(&mut br)? as usize;
                        ensure!(
                            di < DIST_BASE.len(),
                            "invalid DEFLATE distance symbol {di}"
                        );
                        let dist = DIST_BASE[di] as usize
                            + br.read_bits(DIST_EXTRA[di] as u32)? as usize;
                        ensure!(
                            dist > 0 && dist <= out.len(),
                            "DEFLATE distance {dist} exceeds output length {}",
                            out.len()
                        );
                        let start = out.len() - dist;
                        if dist >= length {
                            out.extend_from_within(start..start + length);
                        } else {
                            out.reserve(length);
                            for i in 0..length {
                                let b = out[start + i];
                                out.push(b);
                            }
                        }
                    }
                }
            }
            _ => bail!("invalid DEFLATE block type {btype}"),
        }
        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

/// Decompress an RFC 1950 zlib stream and verify its Adler-32 checksum.
pub fn inflate_zlib(input: &[u8], expected_size: Option<usize>) -> Result<Vec<u8>> {
    ensure!(input.len() >= 6, "zlib stream too short ({} bytes)", input.len());
    let cmf = input[0];
    let flg = input[1];
    ensure!(
        (cmf & 0x0f) == 8,
        "unsupported zlib compression method {}",
        cmf & 0x0f
    );
    ensure!(
        (((cmf as u16) << 8) | (flg as u16)) % 31 == 0,
        "invalid zlib header FCHECK"
    );
    ensure!(
        (flg & 0x20) == 0,
        "preset zlib dictionary (FDICT) is not supported"
    );
    let out = inflate_raw(&input[2..input.len() - 4], expected_size)?;
    let expected_adler = u32::from_be_bytes([
        input[input.len() - 4],
        input[input.len() - 3],
        input[input.len() - 2],
        input[input.len() - 1],
    ]);
    let actual_adler = adler32(&out);
    ensure!(
        actual_adler == expected_adler,
        "zlib Adler-32 mismatch: expected {expected_adler:#010x}, got {actual_adler:#010x}"
    );
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. Pure-Rust Streaming ZIP Reader (STORE + DEFLATE, ZIP64 aware)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ZipEntry {
    pub name: String,
    pub method: u16,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub local_header_offset: u64,
}

pub struct ZipReader {
    file: File,
    pub entries: Vec<ZipEntry>,
}

impl ZipReader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("opening ZIP archive {}", path.display()))?;
        let file_len = file.metadata()?.len();
        ensure!(file_len >= 22, "file {} is too small to be a ZIP", path.display());

        // Search tail up to 65557 bytes for EOCD signature PK\x05\x06
        let tail_len = file_len.min(65557) as usize;
        file.seek(SeekFrom::Start(file_len - tail_len as u64))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)?;

        let eocd_rel = (0..=tail_len - 22)
            .rev()
            .find(|&i| &tail[i..i + 4] == b"PK\x05\x06")
            .context("ZIP End-of-Central-Directory signature not found")?;

        let mut cd_size = u32::from_le_bytes(tail[eocd_rel + 12..eocd_rel + 16].try_into()?) as u64;
        let mut cd_off = u32::from_le_bytes(tail[eocd_rel + 16..eocd_rel + 20].try_into()?) as u64;

        // Check ZIP64 EOCD locator right before EOCD if needed
        if (cd_size == 0xffff_ffff || cd_off == 0xffff_ffff) && eocd_rel >= 20 {
            let loc = eocd_rel - 20;
            if &tail[loc..loc + 4] == b"PK\x06\x07" {
                let z64_off = u64::from_le_bytes(tail[loc + 8..loc + 16].try_into()?);
                file.seek(SeekFrom::Start(z64_off))?;
                let mut z64 = [0u8; 56];
                file.read_exact(&mut z64)?;
                ensure!(&z64[0..4] == b"PK\x06\x06", "invalid ZIP64 EOCD signature");
                cd_size = u64::from_le_bytes(z64[40..48].try_into()?);
                cd_off = u64::from_le_bytes(z64[48..56].try_into()?);
            }
        }

        file.seek(SeekFrom::Start(cd_off))?;
        let mut cd = vec![0u8; cd_size as usize];
        file.read_exact(&mut cd)?;

        let mut entries = Vec::new();
        let mut p = 0usize;
        while p + 46 <= cd.len() && &cd[p..p + 4] == b"PK\x01\x02" {
            let method = u16::from_le_bytes(cd[p + 10..p + 12].try_into()?);
            let mut comp_sz = u32::from_le_bytes(cd[p + 20..p + 24].try_into()?) as u64;
            let mut uncomp_sz = u32::from_le_bytes(cd[p + 24..p + 28].try_into()?) as u64;
            let fn_len = u16::from_le_bytes(cd[p + 28..p + 30].try_into()?) as usize;
            let ex_len = u16::from_le_bytes(cd[p + 30..p + 32].try_into()?) as usize;
            let cm_len = u16::from_le_bytes(cd[p + 32..p + 34].try_into()?) as usize;
            let mut loc_off = u32::from_le_bytes(cd[p + 42..p + 46].try_into()?) as u64;

            ensure!(p + 46 + fn_len + ex_len + cm_len <= cd.len(), "truncated ZIP central dir");
            let name = String::from_utf8_lossy(&cd[p + 46..p + 46 + fn_len]).into_owned();
            let extra = &cd[p + 46 + fn_len..p + 46 + fn_len + ex_len];

            // Parse ZIP64 extra field (header ID 0x0001) if any field is 0xFFFFFFFF
            if comp_sz == 0xffff_ffff || uncomp_sz == 0xffff_ffff || loc_off == 0xffff_ffff {
                let mut ep = 0usize;
                while ep + 4 <= extra.len() {
                    let eid = u16::from_le_bytes(extra[ep..ep + 2].try_into()?);
                    let esz = u16::from_le_bytes(extra[ep + 2..ep + 4].try_into()?) as usize;
                    ep += 4;
                    if eid == 0x0001 && ep + esz <= extra.len() {
                        let mut z = ep;
                        if uncomp_sz == 0xffff_ffff && z + 8 <= ep + esz {
                            uncomp_sz = u64::from_le_bytes(extra[z..z + 8].try_into()?);
                            z += 8;
                        }
                        if comp_sz == 0xffff_ffff && z + 8 <= ep + esz {
                            comp_sz = u64::from_le_bytes(extra[z..z + 8].try_into()?);
                            z += 8;
                        }
                        if loc_off == 0xffff_ffff && z + 8 <= ep + esz {
                            loc_off = u64::from_le_bytes(extra[z..z + 8].try_into()?);
                        }
                        break;
                    }
                    ep += esz;
                }
            }

            entries.push(ZipEntry {
                name,
                method,
                compressed_size: comp_sz,
                uncompressed_size: uncomp_sz,
                local_header_offset: loc_off,
            });
            p += 46 + fn_len + ex_len + cm_len;
        }

        Ok(Self { file, entries })
    }

    pub fn read_entry(&mut self, entry: &ZipEntry) -> Result<Vec<u8>> {
        self.file.seek(SeekFrom::Start(entry.local_header_offset))?;
        let mut lhdr = [0u8; 30];
        self.file.read_exact(&mut lhdr)?;
        ensure!(&lhdr[0..4] == b"PK\x03\x04", "invalid ZIP local file header");
        let fn_len = u16::from_le_bytes([lhdr[26], lhdr[27]]) as u64;
        let ex_len = u16::from_le_bytes([lhdr[28], lhdr[29]]) as u64;
        self.file
            .seek(SeekFrom::Start(entry.local_header_offset + 30 + fn_len + ex_len))?;

        let mut comp = vec![0u8; entry.compressed_size as usize];
        self.file.read_exact(&mut comp)?;

        match entry.method {
            0 => Ok(comp),
            8 => inflate_raw(&comp, Some(entry.uncompressed_size as usize)),
            m => bail!("unsupported ZIP compression method {m} for {}", entry.name),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Pure-Rust MATLAB Level 5 (`.mat`) Reader
// ---------------------------------------------------------------------------

const MI_INT8: u32 = 1;
const MI_UINT8: u32 = 2;
const MI_INT16: u32 = 3;
const MI_UINT16: u32 = 4;
const MI_INT32: u32 = 5;
const MI_UINT32: u32 = 6;
const MI_SINGLE: u32 = 7;
const MI_DOUBLE: u32 = 9;
const MI_INT64: u32 = 12;
const MI_UINT64: u32 = 13;
const MI_MATRIX: u32 = 14;
const MI_COMPRESSED: u32 = 15;
const MI_UTF8: u32 = 16;
const MI_UTF16: u32 = 17;

const MX_CELL_CLASS: u8 = 1;
const MX_CHAR_CLASS: u8 = 4;
const MX_DOUBLE_CLASS: u8 = 6;
const MX_SINGLE_CLASS: u8 = 7;
const MX_INT8_CLASS: u8 = 8;
const MX_UINT8_CLASS: u8 = 9;
const MX_INT16_CLASS: u8 = 10;
const MX_UINT16_CLASS: u8 = 11;
const MX_INT32_CLASS: u8 = 12;
const MX_UINT32_CLASS: u8 = 13;
const MX_INT64_CLASS: u8 = 14;
const MX_UINT64_CLASS: u8 = 15;

#[derive(Clone, Debug)]
pub enum MatValue {
    /// Row-major f64 numeric array with MATLAB dimensions `[dim0, dim1, ...]`.
    Numeric { shape: Vec<usize>, data: Vec<f64> },
    /// Character array / string.
    Text(String),
    /// Cell array of nested MATLAB values.
    Cell(Vec<MatValue>),
}

impl MatValue {
    pub fn as_f64_2d(&self) -> Result<(usize, usize, &[f64])> {
        match self {
            MatValue::Numeric { shape, data } if shape.len() == 2 => Ok((shape[0], shape[1], data)),
            MatValue::Numeric { shape, .. } => {
                bail!("expected 2D numeric MATLAB array, got shape {shape:?}")
            }
            _ => bail!("expected 2D numeric MATLAB array"),
        }
    }

    pub fn as_f64_vec(&self) -> Result<&[f64]> {
        match self {
            MatValue::Numeric { data, .. } => Ok(data),
            _ => bail!("expected numeric MATLAB array"),
        }
    }

    pub fn as_scalar_f64(&self) -> Result<f64> {
        let v = self.as_f64_vec()?;
        ensure!(!v.is_empty(), "empty MATLAB scalar");
        Ok(v[0])
    }

    pub fn as_string_list(&self) -> Result<Vec<String>> {
        match self {
            MatValue::Cell(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        MatValue::Text(s) => out.push(s.clone()),
                        _ => bail!("expected text element in MATLAB cell array"),
                    }
                }
                Ok(out)
            }
            MatValue::Text(s) => Ok(vec![s.clone()]),
            _ => bail!("expected MATLAB cell array of strings"),
        }
    }
}

#[inline]
fn r_u16(b: &[u8], be: bool) -> u16 {
    if be {
        u16::from_be_bytes([b[0], b[1]])
    } else {
        u16::from_le_bytes([b[0], b[1]])
    }
}

#[inline]
fn r_u32(b: &[u8], be: bool) -> u32 {
    if be {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn r_i32(b: &[u8], be: bool) -> i32 {
    if be {
        i32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn r_f32(b: &[u8], be: bool) -> f32 {
    if be {
        f32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        f32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn r_f64(b: &[u8], be: bool) -> f64 {
    if be {
        f64::from_be_bytes(b[0..8].try_into().unwrap())
    } else {
        f64::from_le_bytes(b[0..8].try_into().unwrap())
    }
}

#[inline]
fn r_i64(b: &[u8], be: bool) -> i64 {
    if be {
        i64::from_be_bytes(b[0..8].try_into().unwrap())
    } else {
        i64::from_le_bytes(b[0..8].try_into().unwrap())
    }
}

#[inline]
fn r_u64(b: &[u8], be: bool) -> u64 {
    if be {
        u64::from_be_bytes(b[0..8].try_into().unwrap())
    } else {
        u64::from_le_bytes(b[0..8].try_into().unwrap())
    }
}

fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// Read one MATLAB v5 data element tag + payload slice, advancing `pos` past 8-byte alignment.
fn read_element<'a>(buf: &'a [u8], pos: &mut usize, be: bool) -> Result<(u32, &'a [u8])> {
    ensure!(*pos + 8 <= buf.len(), "truncated MATLAB v5 element tag at {}", *pos);
    let w0 = r_u32(&buf[*pos..*pos + 4], be);
    let small_len = (w0 >> 16) as usize;
    if small_len != 0 {
        // Small data element format: 2-byte type, 2-byte len (1..=4), 4-byte inline payload
        let dtype = w0 & 0xffff;
        ensure!(small_len <= 4, "invalid small MAT element length {small_len}");
        let payload = &buf[*pos + 4..*pos + 4 + small_len];
        *pos += 8;
        Ok((dtype, payload))
    } else {
        let dtype = w0;
        let len = r_u32(&buf[*pos + 4..*pos + 8], be) as usize;
        let start = *pos + 8;
        ensure!(
            start + len <= buf.len(),
            "truncated MATLAB v5 element payload (type={dtype}, len={len}, avail={})",
            buf.len() - start
        );
        let payload = &buf[start..start + len];
        // Note: miCOMPRESSED elements are NOT padded to 8 bytes in some MATLAB writers,
        // while standard elements inside miMATRIX ARE 8-byte aligned.
        *pos = if dtype == MI_COMPRESSED {
            start + len
        } else {
            (start + align8(len)).min(buf.len())
        };
        Ok((dtype, payload))
    }
}

fn decode_numeric_raw(dtype: u32, payload: &[u8], n: usize, be: bool) -> Result<Vec<f64>> {
    let mut out = Vec::with_capacity(n);
    match dtype {
        MI_DOUBLE => {
            ensure!(payload.len() >= n * 8, "truncated miDOUBLE payload");
            for i in 0..n {
                out.push(r_f64(&payload[i * 8..(i + 1) * 8], be));
            }
        }
        MI_SINGLE => {
            ensure!(payload.len() >= n * 4, "truncated miSINGLE payload");
            for i in 0..n {
                out.push(r_f32(&payload[i * 4..(i + 1) * 4], be) as f64);
            }
        }
        MI_INT8 => {
            ensure!(payload.len() >= n, "truncated miINT8 payload");
            for &b in &payload[..n] {
                out.push((b as i8) as f64);
            }
        }
        MI_UINT8 => {
            ensure!(payload.len() >= n, "truncated miUINT8 payload");
            for &b in &payload[..n] {
                out.push(b as f64);
            }
        }
        MI_INT16 => {
            ensure!(payload.len() >= n * 2, "truncated miINT16 payload");
            for i in 0..n {
                out.push((r_u16(&payload[i * 2..(i + 1) * 2], be) as i16) as f64);
            }
        }
        MI_UINT16 => {
            ensure!(payload.len() >= n * 2, "truncated miUINT16 payload");
            for i in 0..n {
                out.push(r_u16(&payload[i * 2..(i + 1) * 2], be) as f64);
            }
        }
        MI_INT32 => {
            ensure!(payload.len() >= n * 4, "truncated miINT32 payload");
            for i in 0..n {
                out.push(r_i32(&payload[i * 4..(i + 1) * 4], be) as f64);
            }
        }
        MI_UINT32 => {
            ensure!(payload.len() >= n * 4, "truncated miUINT32 payload");
            for i in 0..n {
                out.push(r_u32(&payload[i * 4..(i + 1) * 4], be) as f64);
            }
        }
        MI_INT64 => {
            ensure!(payload.len() >= n * 8, "truncated miINT64 payload");
            for i in 0..n {
                out.push(r_i64(&payload[i * 8..(i + 1) * 8], be) as f64);
            }
        }
        MI_UINT64 => {
            ensure!(payload.len() >= n * 8, "truncated miUINT64 payload");
            for i in 0..n {
                out.push(r_u64(&payload[i * 8..(i + 1) * 8], be) as f64);
            }
        }
        other => bail!("unsupported MATLAB numeric storage type {other}"),
    }
    Ok(out)
}

/// Convert MATLAB column-major buffer into C row-major order.
fn col_major_to_row_major(col_data: &[f64], shape: &[usize]) -> Vec<f64> {
    if shape.len() <= 1 || shape.contains(&0) {
        return col_data.to_vec();
    }
    if shape.len() == 2 {
        let rows = shape[0];
        let cols = shape[1];
        let mut out = vec![0.0f64; rows * cols];
        for c in 0..cols {
            let src_col = &col_data[c * rows..(c + 1) * rows];
            for r in 0..rows {
                out[r * cols + c] = src_col[r];
            }
        }
        return out;
    }
    let total: usize = shape.iter().product();
    let mut out = vec![0.0f64; total];
    let nd = shape.len();
    let mut row_strides = vec![1usize; nd];
    for d in (0..nd - 1).rev() {
        row_strides[d] = row_strides[d + 1] * shape[d + 1];
    }
    let mut coords = vec![0usize; nd];
    for &val in col_data.iter().take(total) {
        let mut dst = 0usize;
        for d in 0..nd {
            dst += coords[d] * row_strides[d];
        }
        out[dst] = val;
        // Increment in Fortran (column-major) order
        for d in 0..nd {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    out
}

fn parse_matrix(payload: &[u8], be: bool) -> Result<(String, MatValue)> {
    let mut p = 0usize;
    // 1. Array flags (miUINT32, 8 bytes)
    let (ft, fdata) = read_element(payload, &mut p, be)?;
    ensure!(ft == MI_UINT32 && fdata.len() >= 8, "invalid MATLAB array flags");
    let flags0 = r_u32(&fdata[0..4], be);
    let mx_class = (flags0 & 0xff) as u8;
    let is_complex = (flags0 & 0x0800) != 0;

    // 2. Dimensions array (miINT32)
    let (dt, ddata) = read_element(payload, &mut p, be)?;
    ensure!(dt == MI_INT32 && ddata.len() % 4 == 0, "invalid MATLAB dimensions");
    let mut shape = Vec::with_capacity(ddata.len() / 4);
    for c in ddata.chunks_exact(4) {
        let dim = r_i32(c, be);
        ensure!(dim >= 0, "negative MATLAB dimension {dim}");
        shape.push(dim as usize);
    }

    // 3. Array name (miINT8)
    let (_, ndata) = read_element(payload, &mut p, be)?;
    let name = String::from_utf8_lossy(ndata)
        .trim_end_matches('\0')
        .to_owned();

    let total: usize = shape.iter().product();

    let val = match mx_class {
        MX_DOUBLE_CLASS
        | MX_SINGLE_CLASS
        | MX_INT8_CLASS
        | MX_UINT8_CLASS
        | MX_INT16_CLASS
        | MX_UINT16_CLASS
        | MX_INT32_CLASS
        | MX_UINT32_CLASS
        | MX_INT64_CLASS
        | MX_UINT64_CLASS => {
            if total == 0 {
                MatValue::Numeric {
                    shape,
                    data: Vec::new(),
                }
            } else {
                let (rt, rdata) = read_element(payload, &mut p, be)?;
                let col_data = decode_numeric_raw(rt, rdata, total, be)?;
                if is_complex && p < payload.len() {
                    let _ = read_element(payload, &mut p, be)?;
                }
                let data = col_major_to_row_major(&col_data, &shape);
                MatValue::Numeric { shape, data }
            }
        }
        MX_CHAR_CLASS => {
            if total == 0 {
                MatValue::Text(String::new())
            } else {
                let (ct, cdata) = read_element(payload, &mut p, be)?;
                let s = match ct {
                    MI_UTF8 | MI_UINT8 | MI_INT8 => {
                        String::from_utf8_lossy(&cdata[..total.min(cdata.len())]).into_owned()
                    }
                    MI_UTF16 | MI_UINT16 | MI_INT16 => {
                        let units: Vec<u16> = cdata
                            .chunks_exact(2)
                            .take(total)
                            .map(|c| r_u16(c, be))
                            .collect();
                        String::from_utf16_lossy(&units)
                    }
                    other => bail!("unsupported MATLAB char storage type {other}"),
                };
                MatValue::Text(s)
            }
        }
        MX_CELL_CLASS => {
            let mut items = Vec::with_capacity(total);
            for _ in 0..total {
                let (et, edata) = read_element(payload, &mut p, be)?;
                ensure!(et == MI_MATRIX, "expected miMATRIX inside MATLAB cell array, got {et}");
                let (_, item) = parse_matrix(edata, be)?;
                items.push(item);
            }
            MatValue::Cell(items)
        }
        other => bail!("unsupported MATLAB mxClass {other} for variable '{name}'"),
    };

    Ok((name, val))
}

/// Parse a MATLAB Level 5 `.mat` file from memory into a map of variable names -> [`MatValue`].
pub fn read_mat_v5(bytes: &[u8]) -> Result<BTreeMap<String, MatValue>> {
    ensure!(bytes.len() >= 128, "file too short to be a MATLAB v5 .mat file");
    let hdr_txt = String::from_utf8_lossy(&bytes[..116]);
    ensure!(
        !hdr_txt.contains("MATLAB 7.3"),
        "MATLAB 7.3 (HDF5) .mat files are not supported by the Level 5 reader; save with -v7 or use Level 5 .mat"
    );
    let endian = &bytes[126..128];
    let be = match endian {
        b"IM" => false,
        b"MI" => true,
        _ => bail!("invalid MATLAB v5 endian indicator {:?}", endian),
    };
    let version = r_u16(&bytes[124..126], be);
    ensure!(version == 0x0100, "unexpected MATLAB v5 version {version:#06x}");

    let mut vars = BTreeMap::new();
    let mut pos = 128usize;
    while pos + 8 <= bytes.len() {
        let (dtype, payload) = read_element(bytes, &mut pos, be)?;
        match dtype {
            MI_MATRIX => {
                let (name, val) = parse_matrix(payload, be)?;
                vars.insert(name, val);
            }
            MI_COMPRESSED => {
                let raw = inflate_zlib(payload, None)
                    .context("decompressing MATLAB miCOMPRESSED element")?;
                let mut inner_pos = 0usize;
                let (inner_type, inner_payload) = read_element(&raw, &mut inner_pos, be)?;
                ensure!(
                    inner_type == MI_MATRIX,
                    "expected miMATRIX inside miCOMPRESSED, got {inner_type}"
                );
                let (name, val) = parse_matrix(inner_payload, be)?;
                vars.insert(name, val);
            }
            other => bail!("unexpected top-level MATLAB element type {other} at offset {pos}"),
        }
    }
    Ok(vars)
}

/// Read a MATLAB Level 5 `.mat` file from disk.
pub fn read_mat_file(path: &Path) -> Result<BTreeMap<String, MatValue>> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading MAT file {}", path.display()))?;
    read_mat_v5(&bytes).with_context(|| format!("parsing MATLAB v5 file {}", path.display()))
}
