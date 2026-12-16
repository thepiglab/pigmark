use pigmark::dsp::{NativeView, view_robust_scale};
use pigmark::gpangolin::{
    GpangolinPrepareConfig, extract_trigger_events, farthest_point_subset, prepare_gpangolin,
};
use pigmark::mat::{inflate_zlib, read_mat_v5};
use pigmark::npy::read_npy_f32;
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;

fn align8(v: &mut Vec<u8>) {
    while v.len() % 8 != 0 {
        v.push(0);
    }
}

fn push_elem(buf: &mut Vec<u8>, dtype: u32, payload: &[u8]) {
    buf.extend_from_slice(&dtype.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(payload);
    align8(buf);
}

/// Build an uncompressed MATLAB Level 5 miMATRIX element for a 2D row-major `f64` array.
fn encode_mat_f64_2d(name: &str, rows: usize, cols: usize, row_major: &[f64]) -> Vec<u8> {
    assert_eq!(row_major.len(), rows * cols);
    let mut inner = Vec::new();
    // 1. Array flags (miUINT32, mxDOUBLE_CLASS = 6)
    let mut flags = Vec::new();
    flags.extend_from_slice(&6u32.to_le_bytes());
    flags.extend_from_slice(&0u32.to_le_bytes());
    push_elem(&mut inner, 6, &flags);
    // 2. Dimensions (miINT32)
    let mut dims = Vec::new();
    dims.extend_from_slice(&(rows as i32).to_le_bytes());
    dims.extend_from_slice(&(cols as i32).to_le_bytes());
    push_elem(&mut inner, 5, &dims);
    // 3. Name (miINT8)
    push_elem(&mut inner, 1, name.as_bytes());
    // 4. Data in MATLAB column-major order (miDOUBLE = 9)
    let mut col_bytes = Vec::with_capacity(rows * cols * 8);
    for c in 0..cols {
        for r in 0..rows {
            col_bytes.extend_from_slice(&row_major[r * cols + c].to_le_bytes());
        }
    }
    push_elem(&mut inner, 9, &col_bytes);

    let mut elem = Vec::new();
    push_elem(&mut elem, 14, &inner); // miMATRIX = 14
    elem
}

fn encode_mat_char(name: &str, text: &str) -> Vec<u8> {
    let mut inner = Vec::new();
    let mut flags = Vec::new();
    flags.extend_from_slice(&4u32.to_le_bytes()); // mxCHAR_CLASS = 4
    flags.extend_from_slice(&0u32.to_le_bytes());
    push_elem(&mut inner, 6, &flags);
    let mut dims = Vec::new();
    dims.extend_from_slice(&1i32.to_le_bytes());
    dims.extend_from_slice(&(text.len() as i32).to_le_bytes());
    push_elem(&mut inner, 5, &dims);
    push_elem(&mut inner, 1, name.as_bytes());
    push_elem(&mut inner, 16, text.as_bytes()); // miUTF8 = 16
    let mut elem = Vec::new();
    push_elem(&mut elem, 14, &inner);
    elem
}

fn encode_mat_cell_strings(name: &str, items: &[&str]) -> Vec<u8> {
    let mut inner = Vec::new();
    let mut flags = Vec::new();
    flags.extend_from_slice(&1u32.to_le_bytes()); // mxCELL_CLASS = 1
    flags.extend_from_slice(&0u32.to_le_bytes());
    push_elem(&mut inner, 6, &flags);
    let mut dims = Vec::new();
    dims.extend_from_slice(&1i32.to_le_bytes());
    dims.extend_from_slice(&(items.len() as i32).to_le_bytes());
    push_elem(&mut inner, 5, &dims);
    push_elem(&mut inner, 1, name.as_bytes());
    for s in items {
        let cell = encode_mat_char("", s);
        inner.extend_from_slice(&cell);
    }
    let mut elem = Vec::new();
    push_elem(&mut elem, 14, &inner);
    elem
}

fn make_mat_v5_file(elements: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![b' '; 116];
    let banner = b"MATLAB 5.0 MAT-file, Platform: RUSTTEST";
    out[..banner.len()].copy_from_slice(banner);
    out.extend_from_slice(&[0u8; 8]); // subsys offset
    out.extend_from_slice(&0x0100u16.to_le_bytes()); // version
    out.extend_from_slice(b"IM"); // little-endian
    assert_eq!(out.len(), 128);
    for e in elements {
        out.extend_from_slice(e);
    }
    out
}

/// Build a valid RFC 1950 zlib stream using a stored DEFLATE block (for deterministic self-testing).
fn make_stored_zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78u8, 0x01u8]; // CMF=8, CINFO=7, FCHECK valid
    let mut offset = 0usize;
    while offset < data.len() || (data.is_empty() && offset == 0) {
        let chunk_len = (data.len() - offset).min(65535);
        let is_final = offset + chunk_len >= data.len();
        out.push(if is_final { 1 } else { 0 }); // BFINAL + BTYPE=00
        let len16 = chunk_len as u16;
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&(!len16).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + chunk_len]);
        offset += chunk_len;
        if data.is_empty() {
            break;
        }
    }
    // Adler-32
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    let adler = (b << 16) | a;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

#[test]
fn mat_v5_reader_handles_uncompressed_and_compressed_variables() {
    let mat_m = encode_mat_f64_2d("pos", 2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mat_c = encode_mat_cell_strings("class_names", &["Thumb", "Index", "Middle", "Ring", "Little"]);

    // Compress second element into miCOMPRESSED (tag 15)
    let z = make_stored_zlib(&mat_c);
    let mut comp_elem = Vec::new();
    comp_elem.extend_from_slice(&15u32.to_le_bytes());
    comp_elem.extend_from_slice(&(z.len() as u32).to_le_bytes());
    comp_elem.extend_from_slice(&z);

    let file_bytes = make_mat_v5_file(&[mat_m, comp_elem]);
    let vars = read_mat_v5(&file_bytes).expect("parse MAT v5");

    let (r, c, vals) = vars["pos"].as_f64_2d().unwrap();
    assert_eq!((r, c), (2, 3));
    assert_eq!(vals, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let names = vars["class_names"].as_string_list().unwrap();
    assert_eq!(names, vec!["Thumb", "Index", "Middle", "Ring", "Little"]);

    // Also verify inflate_zlib roundtrip directly
    let payload = b"gpangolin-uhd-eeg-256ch-test-payload";
    assert_eq!(inflate_zlib(&make_stored_zlib(payload), None).unwrap(), payload);
}

#[test]
fn trigger_extraction_robust_scale_and_farthest_point_sampling() {
    // 1. Trigger extraction: 2 valid 5s trials + 1 short 0.1s glitch ignored
    let fs = 600.0;
    let mut trg = vec![0.0f64; 600 * 20];
    for i in 100..160 {
        trg[i] = 2.0; // 0.1s glitch -> must be ignored
    }
    for i in 600..(600 + 3000) {
        trg[i] = 1.0; // Thumb (label 0)
    }
    for i in 5400..(5400 + 3000) {
        trg[i] = 5.0; // Little (label 4)
    }
    let evs = extract_trigger_events(&trg, fs, 2.0);
    assert_eq!(evs, vec![(600, 3600, 0), (5400, 8400, 4)]);

    // 2. Robust scaling matches (x - median) / IQR clipped +-20
    let sig = vec![vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1000.0]];
    let scaled = view_robust_scale(&sig);
    assert!(scaled[0].iter().all(|&v| (-20.0..=20.0).contains(&v)));
    assert_eq!(*scaled[0].last().unwrap(), 20.0);
    let _ = NativeView::RobustScale;

    // 3. Farthest-point sampling on 256-ch 16x16 hemisphere grid
    let mut pos = Vec::with_capacity(256);
    for r in 0..16 {
        for c in 0..16 {
            pos.push([20.0 + r as f32 * 4.0, -40.0 + c as f32 * 5.0, 60.0]);
        }
    }
    let sub16 = farthest_point_subset(&pos, 16);
    let sub64 = farthest_point_subset(&pos, 64);
    assert_eq!(sub16.len(), 16);
    assert_eq!(sub64.len(), 64);
    assert!(sub16.windows(2).all(|w| w[0] < w[1]));
    // Deterministic & nested: every point in sub16 appears in sub64!
    assert!(sub16.iter().all(|id| sub64.contains(id)));
}

#[test]
fn prepare_gpangolin_end_to_end_and_pure_rust_probe() {
    let tmp = tempfile::tempdir().unwrap();
    let raw_root = tmp.path().join("raw");
    let out_dir = tmp.path().join("bundle");

    // Create 2 miniature synthetic subjects (16 ch @ 600 Hz, 3 runs x 5 trials = 15 trials/subj)
    let n_ch = 16usize;
    let fs_raw = 600usize;
    let run_sec = 32usize;
    let n_t = fs_raw * run_sec;

    for (si, sid) in ["S1", "S2"].iter().enumerate() {
        let sdir = raw_root.join(sid);
        fs::create_dir_all(&sdir).unwrap();

        let mut pos_flat = Vec::with_capacity(n_ch * 3);
        let x_sign = if si == 0 { 1.0 } else { -1.0 };
        for c in 0..n_ch {
            pos_flat.push(x_sign * (35.0 + (c % 4) as f64 * 8.6));
            pos_flat.push(-20.0 + (c / 4) as f64 * 8.6);
            pos_flat.push(65.0);
        }
        let mut bad = vec![0.0; n_ch];
        bad[0] = 1.0;

        let meta_bytes = make_mat_v5_file(&[
            encode_mat_char("subject", sid),
            encode_mat_f64_2d("fs", 1, 1, &[fs_raw as f64]),
            encode_mat_f64_2d("pos", n_ch, 3, &pos_flat),
            encode_mat_f64_2d("bad_ch", n_ch, 1, &bad),
            encode_mat_f64_2d("class_vec", 1, 5, &[1.0, 2.0, 3.0, 4.0, 5.0]),
            encode_mat_cell_strings("class_names", &["Thumb", "Index", "Middle", "Ring", "Little"]),
        ]);
        fs::write(sdir.join(format!("{sid}_meta_data.mat")), meta_bytes).unwrap();

        for run in 1..=3usize {
            let mut y = vec![0.0f64; (n_ch + 2) * n_t];
            // Row 0: timestamps
            for t in 0..n_t {
                y[t] = t as f64 / fs_raw as f64;
            }
            // 5 trials (1 per finger) with distinct 10-22 Hz mu/beta frequencies + 60 Hz line noise + DC offset
            for cls in 0..5usize {
                let on = (1 + cls * 6) * fs_raw;
                let off = on + 5 * fs_raw;
                let freq = 9.0 + cls as f64 * 3.0;
                for t in on..off {
                    y[(n_ch + 1) * n_t + t] = (cls + 1) as f64;
                    let ts = t as f64 / fs_raw as f64;
                    for c in 0..n_ch {
                        let spatial = if c % 5 == cls { 45.0 } else { 5.0 };
                        let dc = 5000.0 + (c as f64) * 120.0;
                        let line60 = 30.0 * (2.0 * std::f64::consts::PI * 60.0 * ts).sin();
                        let sig = spatial * (2.0 * std::f64::consts::PI * freq * ts).sin();
                        y[(c + 1) * n_t + t] = dc + line60 + sig;
                    }
                }
            }
            let run_bytes = make_mat_v5_file(&[encode_mat_f64_2d("y", n_ch + 2, n_t, &y)]);
            fs::write(sdir.join(format!("{sid}_run{run:02}.mat")), run_bytes).unwrap();
        }
    }

    let n_epochs = prepare_gpangolin(&GpangolinPrepareConfig {
        input: raw_root.clone(),
        output: out_dir.clone(),
        subjects: None,
        sfreq: 200,
        pre_cue_sec: 0.0,
        post_cue_sec: 5.0,
        low_hz: 0.3,
        high_hz: 75.0,
        notch_hz: Some(60.0),
        also_reve_view: true,
        also_ubm_view: true,
        also_uv_view: true,
    })
    .expect("prepare_gpangolin failed");

    assert_eq!(n_epochs, 30, "expected 2 subjects x 3 runs x 5 trials = 30 epochs");

    // Verify all 4 views + exact shapes
    for rel in ["signals.npy", "reve/signals.npy", "ubm/signals.npy", "uv/signals.npy"] {
        let (shape, data) = read_npy_f32(&out_dir.join(rel)).unwrap();
        assert_eq!(shape, vec![30, 16, 1000], "shape mismatch for {rel}");
        assert!(data.iter().all(|v| v.is_finite()), "NaN/Inf in {rel}");
    }

    // Verify dataset.json & splits
    let doc: Value = serde_json::from_slice(&fs::read(out_dir.join("dataset.json")).unwrap()).unwrap();
    assert_eq!(doc["sfreq"], 200);
    assert_eq!(doc["classes"].as_array().unwrap().len(), 5);
    assert_eq!(doc["subjects_meta"].as_array().unwrap().len(), 2);
    assert_eq!(doc["subjects_meta"][0]["n_bad_ch_interpolated"], 1);
    assert!(Path::new(&out_dir.join("splits/within_subject_loro.json")).is_file());
    assert!(Path::new(&out_dir.join("splits/cross_subject_loso.json")).is_file());

    // Run actual CLI `pigmark probe` directly on the prepared g.Pangolin bundle!
    let bin = env!("CARGO_BIN_EXE_pigmark");
    let probe_out = tmp.path().join("probe.json");
    let out = Command::new(bin)
        .args([
            "probe",
            "--bundle",
            out_dir.to_str().unwrap(),
            "--partition",
            out_dir.join("splits/partition_within_subject.json").to_str().unwrap(),
            "--mode",
            "frozen_linear",
            "--balanced",
            "--out",
            probe_out.to_str().unwrap(),
        ])
        .output()
        .expect("run pigmark probe");
    assert!(
        out.status.success(),
        "pigmark probe failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rep: Value = serde_json::from_slice(&fs::read(&probe_out).unwrap()).unwrap();
    assert!(rep["scores"]["balanced_accuracy"].as_f64().unwrap() > 0.5);
}
