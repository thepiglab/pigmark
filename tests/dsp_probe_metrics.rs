use pigmark::catalog::{Access, Suite, catalog, suite_benchmarks};
use pigmark::coords::{
    CLINICAL_10_20_19, DOUBLE_BANANA_16, MontageKind, detect_montage, lookup_channel,
    resolve_channels,
};
use pigmark::coords_tables::{BIOSEMI_128, EGI_HYDROCEL_128, EGI_HYDROCEL_256, STANDARD_1005};
use pigmark::dsp::{
    ResampleMethod, bandpass_zero_phase, fft_radix2, notch_zero_phase, resample_1d,
    view_amplitude_uv100, view_recording_zscore,
};
use pigmark::edf::{read_edf_or_bdf, write_edf};
use pigmark::metrics::{
    StreamingWindow, binary_auprc, binary_auroc, binary_brier, bootstrap_ci, kfold_ci95,
    kl_divergence_votes, macro_auroc_ovr, macro_kfold_ci95, normalized_skill_score,
    paired_permutation_p, score_event_sens_at_fa24h, score_regression, student_t_crit_95,
    wilcoxon_signed_rank_p,
};
use pigmark::npy::{read_npy_f32, write_npy_f32};
use pigmark::probe::{
    calibrate_k_shot, causal_online_adabn, causal_online_ea, epoch_covariance, fit_logistic_lbfgs,
    fit_logistic_train_oof, fit_ridge_train_oof, recording_level_ea,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use std::thread;

fn run_cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_pigmark"))
        .args(args)
        .output()
        .unwrap()
}

fn assert_cli_ok(args: &[&str]) -> Output {
    let out = run_cli(args);
    assert!(
        out.status.success(),
        "command {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

#[test]
fn catalog_and_suite_counts_match_specification() {
    let full = catalog();
    assert_eq!(full.len(), 26, "PigMark-Full must have 26 benchmarks");
    let ids: BTreeSet<&str> = full.iter().map(|b| b.id.as_str()).collect();
    assert_eq!(ids.len(), 26, "all benchmark IDs must be unique");

    let lite = suite_benchmarks(Suite::Lite);
    let open = suite_benchmarks(Suite::Open);
    let clinical = suite_benchmarks(Suite::Clinical);

    assert_eq!(lite.len(), 8, "PigMark-Lite must have 8 benchmarks");
    assert_eq!(
        lite.iter().filter(|b| b.access == Access::Open).count(),
        8,
        "PigMark-Lite must be 100% open (8 open tasks, 2 per field)"
    );
    assert_eq!(open.len(), 19, "PigMark-Open must have 19 benchmarks");
    assert!(open.iter().all(|b| b.access == Access::Open));
    assert_eq!(clinical.len(), 10, "PigMark-Clinical must have 10 benchmarks");
    assert_eq!(
        clinical.iter().filter(|b| b.access == Access::Open).count(),
        5,
        "PigMark-Clinical must include 5 open-clinical tasks"
    );
    assert_eq!(
        clinical.iter().filter(|b| b.access != Access::Open).count(),
        5,
        "PigMark-Clinical must include 5 DUA/terms clinical tasks"
    );

    // Verify suites/*.json manifests match catalog counts.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("suites");
    for (name, expected) in [("lite", 8), ("open", 19), ("clinical", 10), ("full", 26)] {
        let doc: Value =
            serde_json::from_slice(&fs::read(root.join(format!("{name}.json"))).unwrap()).unwrap();
        assert_eq!(doc["count"].as_u64().unwrap(), expected);
        assert_eq!(doc["benchmarks"].as_array().unwrap().len(), expected as usize);
    }
}

#[test]
fn coordinate_tables_1005_biosemi128_egi128_egi256_bipolar_bte() {
    // Verify table sizes, strict sorting (for binary search), and unit-sphere normalization.
    for (name, table, expected_len) in [
        ("STANDARD_1005", STANDARD_1005, 343),
        ("BIOSEMI_128", BIOSEMI_128, 128),
        ("EGI_HYDROCEL_128", EGI_HYDROCEL_128, 128),
        ("EGI_HYDROCEL_256", EGI_HYDROCEL_256, 256),
    ] {
        assert_eq!(table.len(), expected_len, "{name} count mismatch");
        for w in table.windows(2) {
            assert!(
                w[0].0 < w[1].0,
                "{name} not strictly sorted: {} >= {}",
                w[0].0,
                w[1].0
            );
        }
        for &(ch, xyz) in table {
            let norm = (xyz[0] * xyz[0] + xyz[1] * xyz[1] + xyz[2] * xyz[2]).sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-3,
                "{name} channel {ch} not unit-sphere (norm={norm})"
            );
        }
    }

    // 1. Standard 10-20 + legacy aliases + EDF prefixes/suffixes.
    let labels_1020: Vec<String> = CLINICAL_10_20_19
        .iter()
        .map(|s| format!("EEG {s}-REF"))
        .collect();
    assert_eq!(detect_montage(&labels_1020), MontageKind::Standard1005);
    let coords_1020 = resolve_channels(&labels_1020, MontageKind::Auto).unwrap();
    assert_eq!(coords_1020.len(), 19);
    assert!(lookup_channel("T3", MontageKind::Standard1005).is_some());
    assert!(lookup_channel("T6", MontageKind::Standard1005).is_some());

    // 2. BioSemi ABC-128 (A1..D32): ensure auto-detect picks BioSemi128 so A1 is vertex (Cz), not earlobe.
    let mut biosemi_labels = Vec::with_capacity(128);
    for bank in ['A', 'B', 'C', 'D'] {
        for idx in 1..=32 {
            biosemi_labels.push(format!("{bank}{idx}"));
        }
    }
    assert_eq!(detect_montage(&biosemi_labels), MontageKind::Biosemi128);
    let biosemi_coords = resolve_channels(&biosemi_labels, MontageKind::Auto).unwrap();
    assert_eq!(biosemi_coords.len(), 128);
    assert!(
        biosemi_coords[0].xyz[2] > 0.95,
        "BioSemi A1 must be vertex (+Z), got {:?}",
        biosemi_coords[0].xyz
    );

    // 3. EGI HydroCel-128 + E129 vertex.
    let egi128: Vec<String> = (1..=129).map(|i| format!("E{i}")).collect();
    assert_eq!(detect_montage(&egi128), MontageKind::Egi128);
    let egi128_coords = resolve_channels(&egi128, MontageKind::Auto).unwrap();
    assert_eq!(egi128_coords.len(), 129);

    // 4. EGI HydroCel-256 + E257 vertex.
    let egi256: Vec<String> = (1..=257).map(|i| format!("E{i}")).collect();
    assert_eq!(detect_montage(&egi256), MontageKind::Egi256);
    let egi256_coords = resolve_channels(&egi256, MontageKind::Auto).unwrap();
    assert_eq!(egi256_coords.len(), 257);

    // 5. Double-Banana 16ch + Sleep-EDF bipolar midpoints.
    let mut bipolar: Vec<String> = DOUBLE_BANANA_16.iter().map(|s| (*s).to_owned()).collect();
    bipolar.push("FPZ-CZ".into());
    bipolar.push("PZ-OZ".into());
    assert_eq!(detect_montage(&bipolar), MontageKind::Bipolar);
    let bip_coords = resolve_channels(&bipolar, MontageKind::Auto).unwrap();
    assert_eq!(bip_coords.len(), 18);
    for c in &bip_coords {
        assert!(c.is_bipolar);
        let dir_norm = (c.bipolar_dir[0].powi(2) + c.bipolar_dir[1].powi(2) + c.bipolar_dir[2].powi(2)).sqrt();
        assert!((dir_norm - 1.0).abs() < 1e-3);
    }

    // 6. Behind-the-ear wearables (SeizeIT2).
    let bte = vec!["BTE_L".to_owned(), "BTE_R".to_owned()];
    assert_eq!(detect_montage(&bte), MontageKind::WearableBte);
    let bte_coords = resolve_channels(&bte, MontageKind::Auto).unwrap();
    assert!(bte_coords[0].xyz[0] < -0.5 && bte_coords[1].xyz[0] > 0.5);
}

fn spectral_power_at(signal: &[f32], sfreq: f64, target_hz: f64) -> f64 {
    let m = signal.len().next_power_of_two();
    let mut re = vec![0.0; m];
    let mut im = vec![0.0; m];
    for (i, &v) in signal.iter().enumerate() {
        re[i] = v as f64;
    }
    fft_radix2(&mut re, &mut im, false);
    let bin = ((target_hz * m as f64) / sfreq).round() as usize;
    let lo = bin.saturating_sub(1);
    let hi = (bin + 1).min(m / 2);
    (lo..=hi)
        .map(|k| re[k] * re[k] + im[k] * im[k])
        .sum::<f64>()
}

#[test]
fn edf_npy_roundtrip_and_pure_rust_dsp_filters_resampling_views() {
    let temp = tempfile::tempdir().unwrap();
    let sfreq = 256u32;
    let secs = 6usize;
    let n = sfreq as usize * secs;

    // Synthesize 2 channels: DC (+250 uV) + 10 Hz alpha (50 uV) + 60 Hz hum (80 uV) + 110 Hz noise (40 uV)
    let mut ch0 = Vec::with_capacity(n);
    let mut ch1 = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / sfreq as f64;
        let v0 = 250.0
            + 50.0 * (2.0 * PI * 10.0 * t).sin()
            + 80.0 * (2.0 * PI * 60.0 * t).sin()
            + 40.0 * (2.0 * PI * 110.0 * t).sin();
        let v1 = -100.0
            + 25.0 * (2.0 * PI * 10.0 * t).cos()
            + 60.0 * (2.0 * PI * 60.0 * t).sin();
        ch0.push(v0 as f32);
        ch1.push(v1 as f32);
    }

    // Round-trip EDF writer/reader.
    let edf_path = temp.path().join("synth.edf");
    let names = vec!["C3".to_owned(), "C4".to_owned()];
    write_edf(&edf_path, &names, sfreq, &[ch0.clone(), ch1.clone()]).unwrap();
    let rec = read_edf_or_bdf(&edf_path).unwrap();
    assert_eq!(rec.channels, names);
    assert!((rec.sfreq - 256.0).abs() < 1e-6);
    assert_eq!(rec.data_uv[0].len(), n);
    let max_quant_err = rec.data_uv[0]
        .iter()
        .zip(ch0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_quant_err < 0.05, "EDF quantization error too large: {max_quant_err}");

    // Notch 60 Hz check (>20 dB attenuation at 60 Hz, alpha preserved).
    let notched = notch_zero_phase(&rec.data_uv[0], 256.0, 60.0, 30.0);
    let p60_before = spectral_power_at(&rec.data_uv[0], 256.0, 60.0);
    let p60_after = spectral_power_at(&notched, 256.0, 60.0);
    let p10_before = spectral_power_at(&rec.data_uv[0], 256.0, 10.0);
    let p10_after = spectral_power_at(&notched, 256.0, 10.0);
    assert!(p60_after < p60_before * 0.01, "60 Hz notch failed: {p60_after} vs {p60_before}");
    assert!(p10_after > p10_before * 0.85, "10 Hz alpha degraded by notch");

    // Bandpass 0.3-75 Hz removes DC & 110 Hz while preserving 10 Hz.
    let bp = bandpass_zero_phase(&notched, 256.0, 0.3, 75.0);
    let mean_bp = bp.iter().map(|&v| v as f64).sum::<f64>() / bp.len() as f64;
    assert!(mean_bp.abs() < 5.0, "DC offset not removed: mean={mean_bp}");
    let p110_before = spectral_power_at(&notched, 256.0, 110.0);
    let p110_after = spectral_power_at(&bp, 256.0, 110.0);
    assert!(p110_after < p110_before * 0.05, "110 Hz not suppressed");

    // Resample to 200 Hz (primary) and 500 Hz (HFO support).
    let rs200 = resample_1d(&bp, 256.0, 200.0, ResampleMethod::Lanczos);
    assert_eq!(rs200.len(), 200 * secs);
    let rs500 = resample_1d(&bp, 256.0, 500.0, ResampleMethod::Lanczos);
    assert_eq!(rs500.len(), 500 * secs);

    // Near-Nyquist FFT zero-phase bandpass (0.5-99.5 Hz at 200 Hz).
    let reve_bp = bandpass_zero_phase(&rs200, 200.0, 0.5, 99.5);
    assert_eq!(reve_bp.len(), rs200.len());
    assert!(reve_bp.iter().all(|v| v.is_finite()));

    // Amplitude-preserving uv100 vs recording_zscore views.
    let uv100 = view_amplitude_uv100(&[vec![50.0, 5000.0, -5000.0], vec![10.0, -10.0, 0.0]]);
    assert!((uv100[0][0] - 0.5).abs() < 1e-6);
    assert_eq!(uv100[0][1], 20.0);
    assert_eq!(uv100[0][2], -20.0);

    let zview = view_recording_zscore(std::slice::from_ref(&rs200));
    let z_mean = zview[0].iter().map(|&v| v as f64).sum::<f64>() / zview[0].len() as f64;
    let z_std = (zview[0].iter().map(|&v| (v as f64 - z_mean).powi(2)).sum::<f64>()
        / zview[0].len() as f64)
        .sqrt();
    assert!(z_mean.abs() < 1e-3);
    assert!((z_std - 1.0).abs() < 1e-2);

    // NPY round-trip.
    let npy_path = temp.path().join("arr.npy");
    write_npy_f32(&npy_path, &[2, 3], &[1.0, -2.5, 3.25, 4.0, 5.5, -6.0]).unwrap();
    let (shape, vals) = read_npy_f32(&npy_path).unwrap();
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(vals, vec![1.0, -2.5, 3.25, 4.0, 5.5, -6.0]);
}

#[test]
fn track1_lbfgs_logistic_and_ridge_accuracy_and_convergence() {
    // 10 subjects, 4 classes, 40 samples/subject -> 400 samples, 12 dims.
    let mut x_tr = Vec::new();
    let mut y_tr = Vec::new();
    let mut s_tr = Vec::new();
    let mut x_te = Vec::new();
    let mut y_te = Vec::new();

    for subj in 0..10usize {
        for rep in 0..40usize {
            let cls = rep % 4;
            let row: Vec<f64> = (0..12)
                .map(|j| {
                    let deterministic_noise =
                        (((subj * 31 + rep * 17 + j * 13) % 100) as f64 / 100.0 - 0.5) * 0.6;
                    let signal = if j / 3 == cls { 2.0 } else { -0.5 };
                    signal + deterministic_noise
                })
                .collect();
            if subj < 8 {
                x_tr.push(row);
                y_tr.push(cls);
                s_tr.push(format!("sub-{subj:02}"));
            } else {
                x_te.push(row);
                y_te.push(cls);
            }
        }
    }

    let c_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0];
    let (model, best_c, train_oof) =
        fit_logistic_train_oof(&x_tr, &y_tr, &s_tr, 4, &c_grid, true).unwrap();
    assert!(best_c > 0.0);
    assert!(train_oof > 0.95, "expected high TRAIN OOF score, got {train_oof}");

    let probs = model.predict_proba(&x_te);
    let preds = model.predict_classes(&x_te);
    let acc = preds
        .iter()
        .zip(y_te.iter())
        .filter(|(a, b)| a == b)
        .count() as f64
        / y_te.len() as f64;
    let ovr = macro_auroc_ovr(&y_te, &probs, 4).unwrap();
    assert!(acc > 0.95, "L-BFGS test accuracy too low: {acc}");
    assert!(ovr > 0.98, "L-BFGS macro AUROC too low: {ovr}");

    // Test closed-form Ridge regression in BOTH primal (D <= N) and dual (D > N) regimes.
    let mut rx = Vec::new();
    let mut ry = Vec::new();
    let mut rs = Vec::new();
    for i in 0..40usize {
        let feat: Vec<f64> = (0..64)
            .map(|j| ((i * 7 + j * 11) as f64 * 0.13).sin())
            .collect();
        let target = 3.0 * feat[0] - 2.0 * feat[1] + 1.5 * feat[2] + 10.0;
        rx.push(feat);
        ry.push(target);
        rs.push(format!("s-{}", i % 8));
    }
    let (ridge, _alpha, oof_m) =
        fit_ridge_train_oof(&rx, &ry, &rs, &[1e-3, 1e-1, 1.0, 10.0]).unwrap();
    assert!(oof_m.r2 > 0.85, "dual Ridge OOF R^2 too low: {}", oof_m.r2);
    let pred_in = ridge.predict(&rx);
    let rm = score_regression(&ry, &pred_in).unwrap();
    assert!(rm.r2 > 0.98, "dual Ridge fit R^2 too low: {}", rm.r2);
}

#[test]
fn track4_causal_ea_adabn_strict_zero_causality_proof_and_kshot() {
    // Construct 30 EEG windows [4 ch x 64 samples] with strong inter-channel spatial mixing.
    let n_win = 30usize;
    let c = 4usize;
    let t_len = 64usize;
    let mut windows: Vec<Vec<Vec<f32>>> = Vec::with_capacity(n_win);
    for w in 0..n_win {
        let z: Vec<Vec<f64>> = (0..c)
            .map(|ch| {
                (0..t_len)
                    .map(|t| {
                        let phase =
                            (w * 13 + ch * 7) as f64 * 0.3 + t as f64 * 0.25 * (ch as f64 + 1.0);
                        phase.sin() + 0.5 * (phase * 1.7).cos()
                    })
                    .collect()
            })
            .collect();
        // Apply non-trivial SPD spatial mixing matrix A.
        let mix = [
            [2.0, 0.8, 0.2, 0.1],
            [0.8, 1.8, 0.4, 0.2],
            [0.2, 0.4, 1.5, 0.6],
            [0.1, 0.2, 0.6, 1.4],
        ];
        let mut x = vec![vec![0.0f32; t_len]; c];
        for i in 0..c {
            for t in 0..t_len {
                let mut s = 0.0;
                for j in 0..c {
                    s += mix[i][j] * z[j][t];
                }
                x[i][t] = s as f32;
            }
        }
        windows.push(x);
    }

    let mut prior = vec![0.0; c * c];
    for i in 0..c {
        prior[i * c + i] = 1.0;
    }

    // STRICT 0.0 CAUSALITY PROOF for causal_online_ea (n0 = 15.0):
    let out_orig = causal_online_ea(&windows, Some(&prior), 15.0);
    let mut windows_future_corrupted = windows.clone();
    let split_t = 15usize;
    for w in &mut windows_future_corrupted[split_t..] {
        for ch in w.iter_mut() {
            for v in ch.iter_mut() {
                *v = *v * 1e4 + 9999.0;
            }
        }
    }
    let out_corrupted = causal_online_ea(&windows_future_corrupted, Some(&prior), 15.0);

    let mut prefix_max_diff = 0.0_f32;
    for w in 0..split_t {
        for ch in 0..c {
            for t in 0..t_len {
                let diff = (out_orig[w][ch][t] - out_corrupted[w][ch][t]).abs();
                prefix_max_diff = prefix_max_diff.max(diff);
            }
        }
    }
    assert_eq!(
        prefix_max_diff, 0.0,
        "STRICT CAUSALITY VIOLATION in causal_online_ea: prefix changed by {prefix_max_diff}"
    );
    let future_diff = (out_orig[split_t][0][0] - out_corrupted[split_t][0][0]).abs();
    assert!(future_diff > 1e-3, "future window should differ after corruption");

    // STRICT 0.0 CAUSALITY PROOF for causal_online_adabn (n0 = 15.0):
    let feats: Vec<Vec<f64>> = (0..n_win)
        .map(|w| (0..8).map(|j| (w as f64 * 0.2 + j as f64).sin() * 3.0 + 5.0).collect())
        .collect();
    let src_mean = vec![0.0; 8];
    let src_var = vec![1.0; 8];
    let bn_orig = causal_online_adabn(&feats, &src_mean, &src_var, 15.0);
    let mut feats_corrupted = feats.clone();
    for row in &mut feats_corrupted[split_t..] {
        for v in row.iter_mut() {
            *v = *v * 1e5 - 5e4;
        }
    }
    let bn_corrupted = causal_online_adabn(&feats_corrupted, &src_mean, &src_var, 15.0);
    let mut bn_prefix_diff = 0.0_f64;
    for w in 0..split_t {
        for j in 0..8 {
            bn_prefix_diff = bn_prefix_diff.max((bn_orig[w][j] - bn_corrupted[w][j]).abs());
        }
    }
    assert_eq!(
        bn_prefix_diff, 0.0,
        "STRICT CAUSALITY VIOLATION in causal_online_adabn: prefix changed by {bn_prefix_diff}"
    );

    // Recording-level EA whitens mean spatial covariance to identity.
    let aligned_rec = recording_level_ea(&windows, None, 0.0);
    let mut mean_cov = vec![0.0; c * c];
    for w in &aligned_rec {
        let cov = epoch_covariance(w);
        for idx in 0..c * c {
            mean_cov[idx] += cov[idx] / n_win as f64;
        }
    }
    for i in 0..c {
        for j in 0..c {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (mean_cov[i * c + j] - expected).abs() < 1e-2,
                "recording EA whitening error at ({i},{j}): got {}",
                mean_cov[i * c + j]
            );
        }
    }

    // k-shot calibration recovers from target domain shift.
    let src_x: Vec<Vec<f64>> = (0..40)
        .map(|i| {
            let cls = i % 2;
            vec![if cls == 1 { 2.0 } else { -2.0 }, (i as f64 * 0.1).sin() * 0.2]
        })
        .collect();
    let src_y: Vec<usize> = (0..40).map(|i| i % 2).collect();
    let src_model = fit_logistic_lbfgs(&src_x, &src_y, 2, 1.0, false, None).unwrap();

    // Target domain shifted by +4.0 in feature 0 (so 0-shot predicts class 1 almost always).
    let cal_x = vec![vec![2.0, 0.0], vec![6.0, 0.0], vec![2.1, 0.1], vec![5.9, -0.1]];
    let cal_y = vec![0, 1, 0, 1];
    let cal_model = calibrate_k_shot(&src_model, &cal_x, &cal_y, 50.0).unwrap();
    let test_x = vec![vec![1.9, 0.0], vec![6.1, 0.0]];
    assert_eq!(cal_model.predict_classes(&test_x), vec![0, 1]);
}

#[test]
fn metrics_binary_multiclass_regression_event_fa24h_and_statistics() {
    // Binary AUROC, AUPRC, Brier.
    let y = vec![0, 0, 1, 1];
    let p = vec![0.1, 0.2, 0.8, 0.9];
    assert!((binary_auroc(&y, &p).unwrap() - 1.0).abs() < 1e-12);
    assert!((binary_auprc(&y, &p).unwrap() - 1.0).abs() < 1e-12);
    assert!(binary_brier(&y, &p).unwrap() < 0.03);

    // KL votes (identical distribution -> 0.0).
    let soft = vec![vec![0.7, 0.2, 0.1], vec![0.1, 0.8, 0.1]];
    assert!(kl_divergence_votes(&soft, &soft).unwrap() < 1e-12);

    // Event-level Any-Overlap Sensitivity @ FA/24h on a 24-hour continuous stream (8640 windows of 10s).
    // Place 4 seizure events (30s each = 3 windows) + 2 high-scoring false alarms.
    let mut wins = Vec::with_capacity(8640);
    for i in 0..8640usize {
        let is_sz = matches!(i, 100..=102 | 1000..=1002 | 3000..=3002 | 6000..=6002);
        let score = if (100..=102).contains(&i) {
            0.95
        } else if (1000..=1002).contains(&i) {
            0.90
        } else if (3000..=3002).contains(&i) {
            0.85
        } else if (6000..=6002).contains(&i) {
            0.50 // lower than the 2 false alarms below!
        } else if i == 2000 || i == 4000 {
            0.70 // 2 isolated false alarms
        } else {
            0.05
        };
        wins.push(StreamingWindow {
            recording_id: "pat-01".into(),
            start_sec: (i * 10) as f64,
            duration_sec: 10.0,
            score,
            is_event: is_sz,
        });
    }
    // At FA/24h <= 1.0, threshold must stay above 0.70 -> detects 3/4 = 0.75 events at 0 FA/24h!
    let ev1 = score_event_sens_at_fa24h(&wins, 1.0, 10.0).unwrap();
    assert_eq!(ev1.total_events, 4);
    assert!((ev1.total_hours - 24.0).abs() < 1e-6);
    assert!(
        (ev1.sens_at_fa24h - 0.75).abs() < 1e-9,
        "unexpected ev1: {ev1:?}"
    );
    assert!(ev1.achieved_fa24h <= 1.0);

    // At FA/24h <= 2.0, both false alarms are permitted -> detects 4/4 = 1.0!
    let ev2 = score_event_sens_at_fa24h(&wins, 2.0, 10.0).unwrap();
    assert!((ev2.sens_at_fa24h - 1.0).abs() < 1e-9);

    // Paired Wilcoxon, exact permutation, bootstrap 95% CI, normalized skill score.
    let model_a = [0.82, 0.85, 0.79, 0.91, 0.88, 0.84, 0.86, 0.90];
    let model_b = [0.70, 0.72, 0.68, 0.75, 0.71, 0.73, 0.74, 0.76];
    let wp = wilcoxon_signed_rank_p(&model_a, &model_b);
    let pp = paired_permutation_p(&model_a, &model_b, 5000, 42);
    assert!(wp < 0.01, "expected significant Wilcoxon p, got {wp}");
    assert!(pp < 0.01, "expected significant permutation p, got {pp}");
    assert_eq!(wilcoxon_signed_rank_p(&model_a, &model_a), 1.0);

    let (mean, lo, hi) = bootstrap_ci(&model_a, 1000, 0.05, 42);
    assert!(lo <= mean && mean <= hi);
    assert!((normalized_skill_score(0.50, 0.50, 0.80) - 0.0).abs() < 1e-9);
    assert!((normalized_skill_score(0.80, 0.50, 0.80) - 1.0).abs() < 1e-9);
}

#[test]
fn full_cli_pipeline_fetch_prepare_plan_dispatch_probe_report_leaderboard() {
    let temp = tempfile::tempdir().unwrap();

    // 1. CLI `list` & `fetch --dry-run` (verifies DUA status detection).
    let list_out = assert_cli_ok(&["list", "--suite", "lite"]);
    assert!(String::from_utf8_lossy(&list_out.stdout).contains("bcic-2a"));
    let fetch_dir = temp.path().join("fetch_out");
    assert_cli_ok(&[
        "fetch",
        "--suite",
        "clinical",
        "--out",
        fetch_dir.to_str().unwrap(),
        "--dry-run",
    ]);
    let fetch_rep: Value =
        serde_json::from_slice(&fs::read(fetch_dir.join("suite_fetch_report.json")).unwrap())
            .unwrap();
    assert_eq!(fetch_rep["total"], 10);
    assert_eq!(fetch_rep["dua_missing"], 5);

    // 2. Create real EDF files for 6 subjects x 2 classes and run `pigmark prepare`.
    let raw_dir = temp.path().join("raw_edfs");
    fs::create_dir_all(&raw_dir).unwrap();
    let channels = vec!["C3".to_owned(), "Cz".to_owned(), "C4".to_owned()];
    let mut rec_entries = Vec::new();
    for subj in 0..6usize {
        for cls in 0..2usize {
            let fname = format!("sub{subj}_cls{cls}.edf");
            let n = 250 * 4; // 4s @ 250 Hz -> 2 windows of 2s @ 200 Hz
            let freq = if cls == 1 { 18.0 } else { 9.0 };
            let amp = if cls == 1 { 80.0 } else { 20.0 };
            let data: Vec<Vec<f32>> = (0..3)
                .map(|c| {
                    (0..n)
                        .map(|i| {
                            let t = i as f64 / 250.0;
                            (amp * (2.0 * PI * freq * t + c as f64 * 0.4).sin()) as f32
                        })
                        .collect()
                })
                .collect();
            write_edf(&raw_dir.join(&fname), &channels, 250, &data).unwrap();
            rec_entries.push(json!({
                "path": fname,
                "subject": format!("sub-{subj:02}"),
                "session": "ses-0",
                "run": format!("run-{cls}"),
                "label": cls
            }));
        }
    }
    let manifest_path = raw_dir.join("prepare_manifest.json");
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&json!({
            "dataset": "synth-bcic",
            "task": "motor_imagery",
            "classes": ["rest", "active"],
            "recordings": rec_entries
        }))
        .unwrap(),
    )
    .unwrap();

    let bundle_dir = temp.path().join("bundle");
    assert_cli_ok(&[
        "prepare",
        "--manifest",
        manifest_path.to_str().unwrap(),
        "--out",
        bundle_dir.to_str().unwrap(),
        "--sfreq",
        "200",
        "--window-sec",
        "2.0",
        "--notch-hz",
        "60",
        "--also-reve-view",
    ]);
    assert!(bundle_dir.join("signals.npy").is_file());
    assert!(bundle_dir.join("reve/signals.npy").is_file());
    let ds_meta: Value =
        serde_json::from_slice(&fs::read(bundle_dir.join("dataset.json")).unwrap()).unwrap();
    assert_eq!(ds_meta["samples"].as_array().unwrap().len(), 24);
    assert_eq!(ds_meta["channel_positions_xyz"].as_array().unwrap().len(), 3);

    // 3. Pure-Rust `pigmark probe` (Track 1 frozen_linear & Track 4 causal_ea_adabn).
    let probe_t1 = temp.path().join("probe_t1.json");
    assert_cli_ok(&[
        "probe",
        "--bundle",
        bundle_dir.to_str().unwrap(),
        "--mode",
        "frozen_linear",
        "--balanced",
        "--out",
        probe_t1.to_str().unwrap(),
    ]);
    let p1: Value = serde_json::from_slice(&fs::read(&probe_t1).unwrap()).unwrap();
    assert!(p1["scores"]["balanced_accuracy"].as_f64().unwrap() >= 0.9);

    let probe_t4 = temp.path().join("probe_t4.json");
    assert_cli_ok(&[
        "probe",
        "--bundle",
        bundle_dir.to_str().unwrap(),
        "--mode",
        "causal_ea_adabn",
        "--n0",
        "15",
        "--out",
        probe_t4.to_str().unwrap(),
    ]);
    assert!(probe_t4.is_file());

    // 4. Plan with 2 models (one clean `none_known`, one `known` overlap) + parallel atomic `dispatch`.
    let worker_py = temp.path().join("prob_worker.py");
    fs::write(
        &worker_py,
        r#"
import json, sys
from pathlib import Path
req = json.loads(Path(sys.argv[1]).read_text())
data = json.loads((Path(req['dataset']['bundle']) / 'dataset.json').read_text())
model_id = req['trial']['spec']['model']
rows = []
for i in req['partition']['test']:
    y = data['samples'][i]['label']
    if model_id == 'model-strong':
        p1 = 0.92 if y == 1 else 0.08
        cls = y
    else:
        p1 = 0.65 if y == 1 else 0.45
        cls = y if (i % 4 != 0) else (1 - y)
    rows.append({'index': i, 'class': cls, 'probs': [1.0 - p1, p1]})
Path(sys.argv[2]).write_text(json.dumps({
    'schema': 1, 'trial_id': req['trial']['id'], 'predictions': rows
}))
"#,
    )
    .unwrap();

    let cfg_path = temp.path().join("plan_cfg.json");
    fs::write(
        &cfg_path,
        serde_json::to_vec_pretty(&json!({
            "schema": 1,
            "n_folds": 3,
            "folds": [1, 2, 3],
            "seeds": [0],
            "adaptations": ["frozen_backbone"],
            "models": [
                {
                    "id": "model-strong",
                    "backend": {"kind": "command", "argv": ["python3", worker_py], "revision": "v1"},
                    "overlap": {"bcic-2b": "none_known"}
                },
                {
                    "id": "model-weak",
                    "backend": {"kind": "command", "argv": ["python3", worker_py], "revision": "v1"},
                    "overlap": {"bcic-2b": "known"}
                }
            ],
            "benchmarks": [{"id": "bcic-2b", "bundle": bundle_dir}],
            "training": {
                "epochs": 1, "batch_size": 4, "loader_workers": 0,
                "learning_rate": 0.001, "weight_decay": 0.0,
                "precision": "fp32", "class_weighting": "balanced"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let plan_dir = temp.path().join("plan");
    let claims_dir = temp.path().join("claims");
    assert_cli_ok(&[
        "plan",
        "--config",
        cfg_path.to_str().unwrap(),
        "--output",
        plan_dir.to_str().unwrap(),
    ]);

    // Launch 2 concurrent `pigmark dispatch` workers racing on the same claims directory!
    let p_str = plan_dir.to_str().unwrap().to_owned();
    let c_str = claims_dir.to_str().unwrap().to_owned();
    let handles: Vec<_> = (0..2)
        .map(|rank| {
            let p = p_str.clone();
            let c = c_str.clone();
            thread::spawn(move || {
                assert_cli_ok(&[
                    "dispatch",
                    "--plan",
                    &p,
                    "--claims",
                    &c,
                    "--device",
                    "cpu",
                    "--worker-id",
                    &format!("worker-{rank}"),
                ]);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }

    // 5. Strict report checks extended metrics (auroc/auprc/brier_score).
    let report = assert_cli_ok(&["report", "--plan", &p_str, "--strict"]);
    let csv = String::from_utf8_lossy(&report.stdout);
    assert!(csv.contains("\"auroc\""));
    assert_eq!(csv.matches("\"completed\"").count(), 6);

    // 6. Leaderboard generation with clean-core separation + significance stats.
    let lb_dir = temp.path().join("leaderboard");
    assert_cli_ok(&[
        "leaderboard",
        "--runs",
        &p_str,
        "--strict",
        "--out",
        lb_dir.to_str().unwrap(),
    ]);
    assert!(lb_dir.join("leaderboard.md").is_file());
    assert!(lb_dir.join("leaderboard.tex").is_file());
    let scores_json: Value =
        serde_json::from_slice(&fs::read(lb_dir.join("scores.json")).unwrap()).unwrap();
    assert_eq!(scores_json["trials_loaded"], 6);
    assert_eq!(scores_json["rows"][0]["model"], "model-strong");
    assert_eq!(scores_json["rows"][0]["n_clean_benchmarks"], 1);
    assert_eq!(scores_json["rows"][1]["n_contaminated_benchmarks"], 1);
    assert_eq!(scores_json["significance"].as_array().unwrap().len(), 1);
}

#[test]
fn systems_profile_aggregation_channel_scaling_and_5fold_ci() {
    // 1. Unit checks on exact Student-t 95% CI and Welch-Satterthwaite macro-average CI.
    assert!((student_t_crit_95(4.0) - 2.776445).abs() < 1e-5);
    assert!((student_t_crit_95(100.0) - 1.983972).abs() < 1e-4);

    let five_folds = [0.78, 0.80, 0.82, 0.84, 0.86];
    let (m, sd, lo, hi) = kfold_ci95(&five_folds);
    let expected_sd = (0.004_f64 / 4.0).sqrt();
    let expected_half = 2.776445 * expected_sd / 5.0_f64.sqrt();
    assert!((m - 0.82).abs() < 1e-12);
    assert!((sd - expected_sd).abs() < 1e-12);
    assert!((lo - (0.82 - expected_half)).abs() < 1e-6);
    assert!((hi - (0.82 + expected_half)).abs() < 1e-6);

    // Single-benchmark macro CI reduces identically to kfold_ci95.
    let (mm, msd, mlo, mhi) = macro_kfold_ci95(&[(m, sd, 5)]);
    assert!((mm - m).abs() < 1e-12);
    assert!((msd - sd).abs() < 1e-12);
    assert!((mlo - lo).abs() < 1e-12);
    assert!((mhi - hi).abs() < 1e-12);

    // Multi-benchmark macro CI shrinks variance across independent benchmarks and is fold-order invariant.
    let (mm2, msd2, mlo2, mhi2) = macro_kfold_ci95(&[(0.82, 0.03, 5), (0.90, 0.03, 5)]);
    assert!((mm2 - 0.86).abs() < 1e-12);
    assert!((msd2 - (0.03 / 2.0_f64.sqrt())).abs() < 1e-12);
    assert!(mlo2 < mm2 && mm2 < mhi2);
    assert!((mhi2 - mlo2) < (hi - lo));

    // 2. End-to-end 5-fold, 3-benchmark (3ch, 19ch, 64ch) CLI pipeline with full systems telemetry.
    let temp = tempfile::tempdir().unwrap();
    let make_bundle = |name: &str, n_ch: usize| -> std::path::PathBuf {
        let dir = temp.path().join(format!("bundle_{name}"));
        fs::create_dir_all(&dir).unwrap();
        let channels: Vec<String> = (0..n_ch).map(|c| format!("CH{c:02}")).collect();
        // 10 subjects x 4 epochs/subject = 40 samples (2 classes per subject -> valid 5-fold splits).
        let mut samples = Vec::new();
        for subj in 0..10usize {
            for rep in 0..4usize {
                samples.push(json!({
                    "id": format!("{name}-s{subj:02}-r{rep}"),
                    "subject": format!("sub-{subj:02}"),
                    "session": "ses-0",
                    "run": "run-0",
                    "label": rep % 2
                }));
            }
        }
        let n_times = 400usize; // 2.0s @ 200 Hz
        fs::write(
            dir.join("dataset.json"),
            serde_json::to_vec(&json!({
                "schema": 1,
                "dataset": name,
                "task": "binary",
                "version": "v1",
                "sfreq": 200,
                "channels": channels,
                "n_times": n_times,
                "classes": ["neg", "pos"],
                "samples": samples
            }))
            .unwrap(),
        )
        .unwrap();
        let vals = vec![0.0_f32; samples.len() * n_ch * n_times];
        write_npy_f32(&dir.join("signals.npy"), &[samples.len(), n_ch, n_times], &vals).unwrap();
        dir
    };

    let b_3ch = make_bundle("b3", 3);
    let b_19ch = make_bundle("b19", 19);
    let b_64ch = make_bundle("b64", 64);

    // Worker script that emits fold-varying predictions and complete runner.py-schema systems telemetry.
    let worker_py = temp.path().join("profiled_worker.py");
    fs::write(
        &worker_py,
        r#"
import json, sys
from pathlib import Path

req = json.loads(Path(sys.argv[1]).read_text())
bundle = Path(req["dataset"]["bundle"])
ds = json.loads((bundle / "dataset.json").read_text())
spec = req["trial"]["spec"]
fold = int(spec["fold"])
n_ch = len(ds["channels"])
sfreq = int(ds["sfreq"])
window_sec = float(ds["n_times"]) / float(sfreq)
test_idx = req["partition"]["test"]

# Deliberately vary accuracy across folds 1..=5 so 5-fold SD & 95% CI are strictly non-degenerate.
# Fold 1..5 flip count = fold % 3 (0, 1, 2, 0, 1) -> distinct scores across the 5 folds.
flips = fold % 3
rows = []
for pos, idx in enumerate(test_idx):
    y = int(ds["samples"][idx]["label"])
    pred = (1 - y) if pos < flips else y
    p1 = (0.90 if pred == 1 else 0.10) if pos >= flips else (0.60 if pred == 1 else 0.40)
    rows.append({"index": idx, "class": pred, "probs": [round(1.0 - p1, 4), round(p1, 4)]})

# Channel-dependent VRAM and latency scaling:
vram_mb = round(400.0 + n_ch * 18.0 + fold * 2.0, 2)
vram_res_mb = round(vram_mb * 1.25, 2)
rss_mb = round(1500.0 + n_ch * 4.0, 2)
b1_p50 = round(2.0 + n_ch * 0.15, 4)
b1_p95 = round(b1_p50 * 1.25, 4)
batched_ms = round(0.4 + n_ch * 0.02, 4)
tput_wps = round(1000.0 / batched_ms, 3)
eeg_h_per_min = round(tput_wps * window_sec * 60.0 / 3600.0, 4)
wall_s = 12.0  # 15 trials * 12s = 180s = 0.05 hours exactly

profile = {
    "wall_time_s": wall_s,
    "load_time_s": 0.5,
    "extract_time_s": 3.5,
    "train_time_s": 6.0,
    "eval_time_s": 1.5,
    "peak_vram_mb": vram_mb,
    "peak_vram_reserved_mb": vram_res_mb,
    "peak_rss_mb": rss_mb,
    "latency_ms_per_window": batched_ms,
    "infer_latency_ms_batch1_p50": b1_p50,
    "infer_latency_ms_batch1_p95": b1_p95,
    "throughput_windows_per_s": tput_wps,
    "throughput_eeg_hours_per_gpu_min": eeg_h_per_min,
    "param_count_total": 12500000,
    "param_count_trainable": 125000,
    "model_disk_mb": 47.68,
    "n_channels": n_ch,
    "window_sec": window_sec,
    "n_train_windows": len(req["partition"]["train"]),
    "n_val_windows": len(req["partition"]["validation"]),
    "n_test_windows": len(test_idx),
    "gpu_name": "Test-GPU-80GB",
}
metadata = {
    "adapter": "profiled-mock",
    "native_view": "amplitude_uv100",
    "adaptation": spec["adaptation"],
    "precision": "bf16",
    "best_epoch": 1,
    "validation_balanced_accuracy": 0.9,
    **profile,
    "profile": dict(profile),
}
Path(sys.argv[2]).write_text(json.dumps({
    "schema": 1,
    "trial_id": req["trial"]["id"],
    "predictions": rows,
    "metadata": metadata,
}))
"#,
    )
    .unwrap();

    let cfg_path = temp.path().join("plan_5fold.json");
    fs::write(
        &cfg_path,
        serde_json::to_vec_pretty(&json!({
            "schema": 1,
            "n_folds": 5,
            "folds": [1, 2, 3, 4, 5],
            "seeds": [0],
            "adaptations": ["frozen_backbone"],
            "models": [
                {
                    "id": "peeg-test-12m",
                    "backend": {"kind": "command", "argv": ["python3", worker_py], "revision": "v1"},
                    "overlap": {
                        "bcic-2b": "none_known",
                        "tuab": "partial_tueg",
                        "physionet-mi": "none_known"
                    }
                }
            ],
            "benchmarks": [
                {"id": "bcic-2b", "bundle": b_3ch},
                {"id": "tuab", "bundle": b_19ch},
                {"id": "physionet-mi", "bundle": b_64ch}
            ],
            "training": {
                "epochs": 1, "batch_size": 4, "loader_workers": 0,
                "learning_rate": 0.001, "weight_decay": 0.0,
                "precision": "fp32", "class_weighting": "balanced"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let plan_dir = temp.path().join("plan_5fold");
    let p_str = plan_dir.to_str().unwrap();
    assert_cli_ok(&["plan", "--config", cfg_path.to_str().unwrap(), "--output", p_str]);
    assert_cli_ok(&["run", "--plan", p_str, "--device", "cpu"]);

    // Rename one completed trial's `result.json` -> `summary.json` to verify fallback reading.
    let manifest: Value =
        serde_json::from_slice(&fs::read(plan_dir.join("plan.json")).unwrap()).unwrap();
    let first_tid = manifest["trials"][0]["id"].as_str().unwrap();
    let first_run = plan_dir.join("runs").join(first_tid);
    fs::rename(first_run.join("result.json"), first_run.join("summary.json")).unwrap();

    // Verify `pigmark report --strict` reads both `result.json` and `summary.json` and emits profiling CSV columns.
    let rep = assert_cli_ok(&["report", "--plan", p_str, "--strict"]);
    let rep_csv = String::from_utf8_lossy(&rep.stdout);
    assert_eq!(rep_csv.matches("\"completed\"").count(), 15);
    assert!(rep_csv.contains("\"peak_vram_mb\""));
    assert!(rep_csv.contains("\"infer_latency_ms_batch1_p50\""));
    assert!(rep_csv.contains("\"throughput_eeg_hours_per_gpu_min\""));
    assert!(rep_csv.contains("\"param_count_total\""));
    assert!(rep_csv.contains("\"Test-GPU-80GB\""));

    // Verify `pigmark leaderboard --strict` generates full 5-fold CIs and Pareto/efficiency profile.
    let lb_dir = temp.path().join("lb_5fold");
    assert_cli_ok(&[
        "leaderboard",
        "--runs",
        p_str,
        "--strict",
        "--out",
        lb_dir.to_str().unwrap(),
    ]);

    let scores: Value =
        serde_json::from_slice(&fs::read(lb_dir.join("scores.json")).unwrap()).unwrap();
    assert_eq!(scores["trials_loaded"], 15);
    assert_eq!(scores["trials_missing"], 0);

    let row = &scores["rows"][0];
    assert_eq!(row["model"], "peeg-test-12m");
    assert_eq!(row["n_benchmarks"], 3);
    assert_eq!(row["n_clean_benchmarks"], 2);
    assert_eq!(row["n_contaminated_benchmarks"], 1);

    // Check macro 5-fold 95% CIs (both overall and clean-core).
    let ov_mean = row["overall_mean"].as_f64().unwrap();
    let ov_std = row["overall_std"].as_f64().unwrap();
    let ov_lo = row["overall_ci95_low"].as_f64().unwrap();
    let ov_hi = row["overall_ci95_high"].as_f64().unwrap();
    assert!(ov_std > 0.0, "expected non-zero 5-fold overall SD");
    assert!(ov_lo < ov_mean && ov_mean < ov_hi);

    let cc_mean = row["clean_core_mean"].as_f64().unwrap();
    let cc_std = row["clean_core_std"].as_f64().unwrap();
    let cc_lo = row["clean_core_ci95_low"].as_f64().unwrap();
    let cc_hi = row["clean_core_ci95_high"].as_f64().unwrap();
    assert!(cc_std > 0.0, "expected non-zero 5-fold clean-core SD");
    assert!(cc_lo < cc_mean && cc_mean < cc_hi);

    // Check per-benchmark 5-fold aggregates have n_folds == 5 and valid ci95 bounds.
    let benches = row["benchmarks"].as_array().unwrap();
    assert_eq!(benches.len(), 3);
    for b in benches {
        assert_eq!(b["n_folds"], 5);
        assert_eq!(b["n_trials"], 5);
        let bm = b["mean"].as_f64().unwrap();
        let bsd = b["std"].as_f64().unwrap();
        let blo = b["ci95_low"].as_f64().unwrap();
        let bhi = b["ci95_high"].as_f64().unwrap();
        assert!(bsd > 0.0);
        assert!(blo < bm && bm < bhi);
    }

    // Check Model Efficiency & Pareto Profile (`profile` object in `scores.json`).
    let prof = &row["profile"];
    assert_eq!(prof["n_profiled_trials"], 15);
    assert!((prof["param_count_m"].as_f64().unwrap() - 12.5).abs() < 1e-6);
    assert!((prof["trainable_params_m"].as_f64().unwrap() - 0.125).abs() < 1e-6);
    assert!((prof["model_disk_mb"].as_f64().unwrap() - 47.68).abs() < 1e-6);
    assert!(
        (prof["total_bench_wall_hours"].as_f64().unwrap() - 0.05).abs() < 1e-6,
        "15 trials x 12s must equal 0.05 h, got {}",
        prof["total_bench_wall_hours"]
    );
    assert!(prof["mean_peak_vram_mb"].as_f64().unwrap() > 800.0);
    assert!((prof["max_peak_vram_mb"].as_f64().unwrap() - (400.0 + 64.0 * 18.0 + 10.0)).abs() < 1e-3);
    assert!((prof["max_peak_rss_mb"].as_f64().unwrap() - (1500.0 + 64.0 * 4.0)).abs() < 1e-3);
    assert!(prof["median_latency_ms_batch1_p50"].as_f64().unwrap() > 0.0);
    assert!(
        prof["p95_latency_ms_batch1"].as_f64().unwrap()
            > prof["median_latency_ms_batch1_p50"].as_f64().unwrap()
    );
    assert!(prof["mean_eeg_hours_per_gpu_min"].as_f64().unwrap() > 0.0);
    assert_eq!(prof["gpu_names"], json!(["Test-GPU-80GB"]));

    // Check channel_scaling buckets: 1-8ch (3ch), 9-24ch (19ch), 41-80ch (64ch) in ascending order.
    let scaling = prof["channel_scaling"].as_array().unwrap();
    assert_eq!(scaling.len(), 3);
    assert_eq!(scaling[0]["bucket"], "1-8ch");
    assert_eq!(scaling[1]["bucket"], "9-24ch");
    assert_eq!(scaling[2]["bucket"], "41-80ch");
    assert_eq!(scaling[0]["n_trials"], 5);
    assert_eq!(scaling[1]["n_trials"], 5);
    assert_eq!(scaling[2]["n_trials"], 5);
    assert!(
        scaling[0]["mean_peak_vram_mb"].as_f64().unwrap()
            < scaling[1]["mean_peak_vram_mb"].as_f64().unwrap()
            && scaling[1]["mean_peak_vram_mb"].as_f64().unwrap()
                < scaling[2]["mean_peak_vram_mb"].as_f64().unwrap()
    );
    assert!(
        scaling[0]["median_latency_ms_batch1_p50"].as_f64().unwrap()
            < scaling[2]["median_latency_ms_batch1_p50"].as_f64().unwrap()
    );

    // Check rendered Markdown & LaTeX tables include Efficiency & Pareto and 95% CIs.
    let md = fs::read_to_string(lb_dir.join("leaderboard.md")).unwrap();
    assert!(md.contains("## Efficiency & Pareto Profile"));
    assert!(md.contains("### Channel-Count Scaling"));
    assert!(md.contains("12.50M (0.12M)") || md.contains("12.50M (0.13M)"));
    assert!(md.contains("EEG-h/min"));
    assert!(md.contains("41-80ch"));

    let tex = fs::read_to_string(lb_dir.join("leaderboard.tex")).unwrap();
    assert!(tex.contains("Efficiency \\& Pareto Profile"));
    assert!(tex.contains("Params (M)"));
    assert!(tex.contains("Peak VRAM (MB)"));
    assert!(tex.contains("EEG-h/min"));
    assert!(tex.contains("95\\% CI"));
}
