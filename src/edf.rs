//! Pure-Rust EDF / EDF+ / BDF reader and EDF writer.
//!
//! Reads European Data Format (16-bit signed LE) and BioSemi Data Format (24-bit signed LE),
//! skipping annotation channels and converting all EEG channels to physical microvolts (`uV`).

use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct EdfRecording {
    pub channels: Vec<String>,
    pub sfreq: f64,
    /// Row-major `[n_channels][n_times]` in physical microvolts (`uV`).
    pub data_uv: Vec<Vec<f32>>,
    pub duration_sec: f64,
}

fn read_ascii(slice: &[u8]) -> Result<String> {
    Ok(std::str::from_utf8(slice)
        .context("EDF/BDF header contains invalid UTF-8")?
        .trim()
        .to_owned())
}

fn parse_f64_field(slice: &[u8], name: &str) -> Result<f64> {
    let text = read_ascii(slice)?;
    text.parse::<f64>()
        .with_context(|| format!("parsing EDF/BDF field {name}: {text:?}"))
}

fn parse_i64_field(slice: &[u8], name: &str) -> Result<i64> {
    let text = read_ascii(slice)?;
    text.parse::<i64>()
        .with_context(|| format!("parsing EDF/BDF field {name}: {text:?}"))
}

fn unit_to_uv_scale(physical_dim: &str) -> f64 {
    let dim = physical_dim.trim().to_ascii_lowercase();
    match dim.as_str() {
        "v" | "volt" | "volts" => 1_000_000.0,
        "mv" | "millivolt" | "millivolts" => 1_000.0,
        "uv" | "µv" | "μv" | "microvolt" | "microvolts" | "" => 1.0,
        "nv" => 1e-3,
        _ => 1.0,
    }
}

/// Read an EDF, EDF+, or BDF file into uniform-rate physical microvolt channels.
pub fn read_edf_or_bdf(path: &Path) -> Result<EdfRecording> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len() as usize;
    let mut reader = BufReader::new(file);

    let mut fixed = [0u8; 256];
    reader
        .read_exact(&mut fixed)
        .context("reading 256-byte EDF/BDF fixed header")?;

    let is_bdf = fixed[0] == 0xFF && &fixed[1..8] == b"BIOSEMI";
    if !is_bdf {
        let version = read_ascii(&fixed[0..8])?;
        ensure!(
            version == "0",
            "unsupported EDF version {version:?} in {}",
            path.display()
        );
    }

    let header_bytes = parse_i64_field(&fixed[184..192], "header_bytes")? as usize;
    let num_records_hdr = parse_i64_field(&fixed[236..244], "num_records")?;
    let record_duration = parse_f64_field(&fixed[244..252], "record_duration")?;
    let num_signals = parse_i64_field(&fixed[252..256], "num_signals")? as usize;

    ensure!(num_signals > 0, "EDF/BDF contains zero signals");
    ensure!(
        record_duration > 0.0 && record_duration.is_finite(),
        "EDF/BDF record duration must be positive"
    );
    ensure!(
        header_bytes >= 256 + num_signals * 256,
        "invalid EDF/BDF header size {header_bytes}"
    );

    let mut sig_hdr = vec![0u8; num_signals * 256];
    reader
        .read_exact(&mut sig_hdr)
        .context("reading EDF/BDF signal headers")?;

    let extra_hdr = header_bytes - (256 + num_signals * 256);
    if extra_hdr > 0 {
        let mut skip = vec![0u8; extra_hdr];
        reader.read_exact(&mut skip)?;
    }

    let mut labels = Vec::with_capacity(num_signals);
    let mut phys_dims = Vec::with_capacity(num_signals);
    let mut phys_min = Vec::with_capacity(num_signals);
    let mut phys_max = Vec::with_capacity(num_signals);
    let mut dig_min = Vec::with_capacity(num_signals);
    let mut dig_max = Vec::with_capacity(num_signals);
    let mut spr = Vec::with_capacity(num_signals);

    // Standard EDF/BDF transposed signal header layout.
    let off_label = 0;
    let off_phys_dim = (16 + 80) * num_signals;
    let off_phys_min = (16 + 80 + 8) * num_signals;
    let off_phys_max = (16 + 80 + 8 + 8) * num_signals;
    let off_dig_min = (16 + 80 + 8 + 8 + 8) * num_signals;
    let off_dig_max = (16 + 80 + 8 + 8 + 8 + 8) * num_signals;
    let off_spr = (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80) * num_signals;

    for i in 0..num_signals {
        labels.push(read_ascii(&sig_hdr[off_label + i * 16..off_label + (i + 1) * 16])?);
        phys_dims.push(read_ascii(
            &sig_hdr[off_phys_dim + i * 8..off_phys_dim + (i + 1) * 8],
        )?);
        let pmin = parse_f64_field(
            &sig_hdr[off_phys_min + i * 8..off_phys_min + (i + 1) * 8],
            "phys_min",
        )
        .unwrap_or(-1000.0);
        let pmax = parse_f64_field(
            &sig_hdr[off_phys_max + i * 8..off_phys_max + (i + 1) * 8],
            "phys_max",
        )
        .unwrap_or(1000.0);
        let dmin = parse_i64_field(
            &sig_hdr[off_dig_min + i * 8..off_dig_min + (i + 1) * 8],
            "dig_min",
        )
        .unwrap_or(-32768);
        let dmax = parse_i64_field(
            &sig_hdr[off_dig_max + i * 8..off_dig_max + (i + 1) * 8],
            "dig_max",
        )
        .unwrap_or(32767);
        let n_samp = parse_i64_field(&sig_hdr[off_spr + i * 8..off_spr + (i + 1) * 8], "spr")?
            as usize;
        phys_min.push(pmin);
        phys_max.push(pmax);
        dig_min.push(dmin);
        dig_max.push(dmax);
        spr.push(n_samp);
    }

    let bytes_per_sample = if is_bdf { 3 } else { 2 };
    let record_bytes: usize = spr.iter().map(|&n| n * bytes_per_sample).sum();
    ensure!(record_bytes > 0, "EDF/BDF data record is empty");

    let payload_bytes = file_len.saturating_sub(header_bytes);
    let num_records = if num_records_hdr > 0 {
        (num_records_hdr as usize).min(payload_bytes / record_bytes)
    } else {
        payload_bytes / record_bytes
    };
    ensure!(num_records > 0, "EDF/BDF contains zero complete data records");

    // Identify non-annotation data channels and verify consistent sampling rate.
    let mut keep_indices = Vec::new();
    let mut target_spr = None;
    for i in 0..num_signals {
        let lower = labels[i].to_ascii_lowercase();
        if lower.contains("annotation") || lower == "status" || spr[i] == 0 {
            continue;
        }
        if let Some(expected) = target_spr {
            if spr[i] != expected {
                continue;
            }
        } else {
            target_spr = Some(spr[i]);
        }
        keep_indices.push(i);
    }
    let samples_per_rec = match target_spr {
        Some(n) => n,
        None => bail!("no numeric EEG channels found in {}", path.display()),
    };

    let sfreq = samples_per_rec as f64 / record_duration;
    let total_samples = num_records * samples_per_rec;
    let mut data_uv: Vec<Vec<f32>> = keep_indices
        .iter()
        .map(|_| Vec::with_capacity(total_samples))
        .collect();

    let mut gains = Vec::with_capacity(num_signals);
    let mut offsets = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        let dspan = (dig_max[i] - dig_min[i]) as f64;
        let pspan = phys_max[i] - phys_min[i];
        let uv_scale = unit_to_uv_scale(&phys_dims[i]);
        let gain = if dspan.abs() > 1e-12 {
            (pspan / dspan) * uv_scale
        } else {
            uv_scale
        };
        let offset = phys_min[i] * uv_scale - gain * (dig_min[i] as f64);
        gains.push(gain);
        offsets.push(offset);
    }

    let mut map_slot = vec![None; num_signals];
    for (slot, &sig_idx) in keep_indices.iter().enumerate() {
        map_slot[sig_idx] = Some(slot);
    }

    let mut rec_buf = vec![0u8; record_bytes];
    for _ in 0..num_records {
        reader
            .read_exact(&mut rec_buf)
            .context("reading EDF/BDF data record")?;
        let mut cursor = 0usize;
        for sig in 0..num_signals {
            let count = spr[sig];
            let chunk_len = count * bytes_per_sample;
            if let Some(slot) = map_slot[sig] {
                let gain = gains[sig];
                let offset = offsets[sig];
                let out = &mut data_uv[slot];
                let bytes = &rec_buf[cursor..cursor + chunk_len];
                if is_bdf {
                    for b in bytes.as_chunks::<3>().0 {
                        let raw = ((b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16))
                            << 8
                            >> 8;
                        out.push((raw as f64 * gain + offset) as f32);
                    }
                } else {
                    for b in bytes.as_chunks::<2>().0 {
                        let raw = i16::from_le_bytes(*b) as f64;
                        out.push((raw * gain + offset) as f32);
                    }
                }
            }
            cursor += chunk_len;
        }
    }

    let out_channels = keep_indices.into_iter().map(|i| labels[i].clone()).collect();
    Ok(EdfRecording {
        channels: out_channels,
        sfreq,
        data_uv,
        duration_sec: num_records as f64 * record_duration,
    })
}

fn pad_ascii(s: &str, width: usize) -> Vec<u8> {
    let mut out = vec![b' '; width];
    let bytes = s.as_bytes();
    let len = bytes.len().min(width);
    out[..len].copy_from_slice(&bytes[..len]);
    out
}

/// Write a standard 16-bit EDF file in microvolts (`uV`) — useful for fixtures and canonical archiving.
pub fn write_edf(path: &Path, channels: &[String], sfreq: u32, data_uv: &[Vec<f32>]) -> Result<()> {
    ensure!(
        !channels.is_empty() && channels.len() == data_uv.len(),
        "channels and data_uv length mismatch"
    );
    let n_times = data_uv[0].len();
    ensure!(
        sfreq > 0 && n_times >= sfreq as usize && data_uv.iter().all(|ch| ch.len() == n_times),
        "invalid EDF dimensions"
    );
    let ns = channels.len();
    let spr = sfreq as usize;
    let num_records = n_times / spr;
    ensure!(num_records > 0, "EDF requires at least 1 second of data");

    let header_bytes = 256 + ns * 256;
    let mut fixed = Vec::with_capacity(256);
    fixed.extend(pad_ascii("0", 8));
    fixed.extend(pad_ascii("X X X X", 80));
    fixed.extend(pad_ascii("Startdate 01-JAN-2026 X X pigmark", 80));
    fixed.extend(pad_ascii("01.01.26", 8));
    fixed.extend(pad_ascii("00.00.00", 8));
    fixed.extend(pad_ascii(&header_bytes.to_string(), 8));
    fixed.extend(pad_ascii("", 44));
    fixed.extend(pad_ascii(&num_records.to_string(), 8));
    fixed.extend(pad_ascii("1", 8));
    fixed.extend(pad_ascii(&ns.to_string(), 4));
    assert_eq!(fixed.len(), 256);

    let mut phys_mins = Vec::with_capacity(ns);
    let mut phys_maxs = Vec::with_capacity(ns);
    for ch in data_uv {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in &ch[..num_records * spr] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        if (hi - lo).abs() < 1e-3 {
            lo -= 100.0;
            hi += 100.0;
        }
        phys_mins.push(lo as f64);
        phys_maxs.push(hi as f64);
    }

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&fixed)?;

    for ch in channels {
        writer.write_all(&pad_ascii(ch, 16))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii("AgAgCl electrode", 80))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii("uV", 8))?;
    }
    for &lo in &phys_mins {
        writer.write_all(&pad_ascii(&format!("{lo:.2}"), 8))?;
    }
    for &hi in &phys_maxs {
        writer.write_all(&pad_ascii(&format!("{hi:.2}"), 8))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii("-32768", 8))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii("32767", 8))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii("", 80))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii(&spr.to_string(), 8))?;
    }
    for _ in 0..ns {
        writer.write_all(&pad_ascii("", 32))?;
    }

    for rec in 0..num_records {
        let start = rec * spr;
        let end = start + spr;
        for ch in 0..ns {
            let pmin = phys_mins[ch];
            let pmax = phys_maxs[ch];
            let scale = 65535.0 / (pmax - pmin);
            for &val in &data_uv[ch][start..end] {
                let d = ((val as f64 - pmin) * scale - 32768.0)
                    .round()
                    .clamp(-32768.0, 32767.0) as i16;
                writer.write_all(&d.to_le_bytes())?;
            }
        }
    }
    writer.flush()?;
    Ok(())
}
