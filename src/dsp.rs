//! Pure-Rust EEG DSP, zero-phase filtering, resampling, native view generation, and bundle builder.
//!
//! Features:
//! - Zero-phase biquad Butterworth bandpass (`0.3-75 Hz` default) and FFT zero-phase bandpass (`0.5-99.5 Hz`)
//! - Zero-phase 50/60 Hz notch filter (+ harmonics below Nyquist)
//! - Anti-aliased windowed-sinc (Lanczos-3) and linear resampling (`200 Hz` primary, `500 Hz` HFO support)
//! - Amplitude-preserving `amplitude_uv100` (`uV / 100`, clipped `[-20, 20]`) AND
//!   per-recording channel z-score `recording_zscore` (clipped `[-15, 15]`) views
//! - Direct EDF/BDF/NPY -> PigMark bundle (`signals.npy` + `dataset.json` + SHA-256 metadata)

use crate::coords::{MontageKind, resolve_channels};
use crate::edf::read_edf_or_bdf;
use crate::mat::{MatValue, read_mat_file};
use crate::npy::{read_npy_f32, write_npy_f32};
use crate::plan::{self, SCHEMA, file_sha256};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeView {
    #[default]
    AmplitudeUv100,
    RecordingZscore,
    RrestCar,
    /// Per-recording, per-channel robust scaling `(x - median) / IQR`, clipped to `[-20, 20]` (Meta Universal Brain native EEG view).
    RobustScale,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResampleMethod {
    #[default]
    Lanczos,
    Linear,
}

#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Biquad {
    /// 2nd-order Butterworth low-pass biquad (RBJ cookbook, Q = 1/sqrt(2)).
    pub fn lowpass(sfreq: f64, cutoff_hz: f64) -> Self {
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let w0 = 2.0 * PI * (cutoff_hz / sfreq).clamp(1e-5, 0.495);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    /// 2nd-order Butterworth high-pass biquad (Q = 1/sqrt(2)).
    pub fn highpass(sfreq: f64, cutoff_hz: f64) -> Self {
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let w0 = 2.0 * PI * (cutoff_hz / sfreq).clamp(1e-5, 0.495);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    /// Narrow-band IIR notch biquad for 50/60 Hz line noise suppression.
    pub fn notch(sfreq: f64, freq_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * (freq_hz / sfreq).clamp(1e-5, 0.495);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q.max(1.0));
        let a0 = 1.0 + alpha;
        Self {
            b0: 1.0 / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: 1.0 / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    /// Compute exact steady-state initial conditions (`lfilter_zi`) for constant input `x0`.
    fn zi(&self, x0: f64) -> (f64, f64) {
        let denom = 1.0 + self.a1 + self.a2;
        let dc_gain = if denom.abs() > 1e-12 {
            (self.b0 + self.b1 + self.b2) / denom
        } else {
            0.0
        };
        let z2 = (self.b2 - self.a2 * dc_gain) * x0;
        let z1 = (self.b1 - self.a1 * dc_gain) * x0 + z2;
        (z1, z2)
    }

    /// Apply causal Direct Form II Transposed filter to `input` with exact steady-state initialization.
    pub fn filter_causal(&self, input: &[f64]) -> Vec<f64> {
        if input.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(input.len());
        let (mut z1, mut z2) = self.zi(input[0]);
        for &x in input {
            let y = self.b0 * x + z1;
            z1 = self.b1 * x - self.a1 * y + z2;
            z2 = self.b2 * x - self.a2 * y;
            out.push(y);
        }
        out
    }

    /// Zero-phase forward-backward `filtfilt` with even-mirror edge padding.
    pub fn filtfilt(&self, input: &[f64]) -> Vec<f64> {
        let n = input.len();
        if n < 4 {
            return input.to_vec();
        }
        let pad = (n - 1).min(256);
        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            padded.push(input[i]);
        }
        padded.extend_from_slice(input);
        for i in 1..=pad {
            padded.push(input[n - 1 - i]);
        }
        let mut fwd = self.filter_causal(&padded);
        fwd.reverse();
        let mut bwd = self.filter_causal(&fwd);
        bwd.reverse();
        bwd[pad..pad + n].to_vec()
    }
}

/// Pure-Rust in-place iterative radix-2 Cooley-Tukey FFT (`inverse = false` for forward FFT).
pub fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    assert_eq!(n, im.len());
    assert!(n.is_power_of_two(), "FFT length must be a power of two");

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        for start in (0..n).step_by(len) {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Zero-phase spectral bandpass via radix-2 FFT with smooth raised-cosine transition bands.
///
/// Handles near-Nyquist cutoffs cleanly (such as `0.5-99.5 Hz` at `200 Hz` without biquad warping).
pub fn bandpass_fft_zero_phase(signal: &[f32], sfreq: f64, low_hz: f64, high_hz: f64) -> Vec<f32> {
    let n = signal.len();
    if n < 8 {
        return signal.to_vec();
    }
    let pad = (n / 4).clamp(16, 256).min(n - 1);
    let m = (n + 2 * pad).next_power_of_two();
    let mut re = vec![0.0; m];
    let mut im = vec![0.0; m];

    // Mirror-reflect edges and mean-center to avoid spectral ringing.
    let mean = signal.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
    for i in 0..pad {
        re[i] = signal[pad - i] as f64 - mean;
    }
    for i in 0..n {
        re[pad + i] = signal[i] as f64 - mean;
    }
    for i in 0..pad {
        re[pad + n + i] = signal[n - 2 - i] as f64 - mean;
    }

    fft_radix2(&mut re, &mut im, false);

    let df = sfreq / (m as f64);
    let nyq = sfreq * 0.5;
    let hi = high_hz.min(nyq);
    let lo = low_hz.max(0.0);
    let lo_trans = (lo * 0.5).clamp(0.1, 1.0);
    let hi_trans = ((nyq - hi) * 0.5).clamp(0.1, 2.0);

    for k in 0..m {
        let bin = if k <= m / 2 { k } else { m - k };
        let f = bin as f64 * df;
        let g_lo = if lo <= 0.0 || f >= lo + lo_trans {
            1.0
        } else if f <= (lo - lo_trans).max(0.0) {
            0.0
        } else {
            let t = (f - (lo - lo_trans).max(0.0)) / (lo + lo_trans - (lo - lo_trans).max(0.0));
            0.5 * (1.0 - (PI * t).cos())
        };
        let g_hi = if hi >= nyq || f <= hi - hi_trans {
            1.0
        } else if f >= (hi + hi_trans).min(nyq) {
            0.0
        } else {
            let top = (hi + hi_trans).min(nyq);
            let t = (top - f) / (top - (hi - hi_trans)).max(1e-9);
            0.5 * (1.0 - (PI * t).cos())
        };
        let gain = g_lo * g_hi;
        re[k] *= gain;
        im[k] *= gain;
    }

    fft_radix2(&mut re, &mut im, true);
    re[pad..pad + n].iter().map(|&v| v as f32).collect()
}

/// Zero-phase bandpass filter (`0.3-75 Hz` biquad SOS, or FFT zero-phase near Nyquist e.g. `0.5-99.5 Hz`).
pub fn bandpass_zero_phase(signal: &[f32], sfreq: f64, low_hz: f64, high_hz: f64) -> Vec<f32> {
    if signal.len() < 8 || sfreq <= 0.0 {
        return signal.to_vec();
    }
    let nyq = sfreq * 0.5;
    if high_hz >= 0.47 * sfreq || high_hz >= nyq {
        return bandpass_fft_zero_phase(signal, sfreq, low_hz, high_hz.min(nyq - 0.1));
    }
    let mut buf: Vec<f64> = signal.iter().map(|&v| v as f64).collect();
    if low_hz > 0.0 {
        let mean = buf.iter().sum::<f64>() / buf.len() as f64;
        for v in &mut buf {
            *v -= mean;
        }
        let hp = Biquad::highpass(sfreq, low_hz);
        buf = hp.filtfilt(&buf);
    }
    if high_hz > low_hz && high_hz < nyq {
        let lp = Biquad::lowpass(sfreq, high_hz);
        buf = lp.filtfilt(&buf);
    }
    buf.into_iter().map(|v| v as f32).collect()
}

/// Zero-phase powerline notch filter (`50 Hz` or `60 Hz`, plus harmonics below `0.48 * sfreq`).
pub fn notch_zero_phase(signal: &[f32], sfreq: f64, line_hz: f64, q: f64) -> Vec<f32> {
    if signal.len() < 8 || line_hz <= 0.0 || sfreq <= 2.0 * line_hz {
        return signal.to_vec();
    }
    let mut buf: Vec<f64> = signal.iter().map(|&v| v as f64).collect();
    let mut harm = line_hz;
    while harm < 0.48 * sfreq {
        let bq = Biquad::notch(sfreq, harm, q);
        buf = bq.filtfilt(&buf);
        harm += line_hz;
    }
    buf.into_iter().map(|v| v as f32).collect()
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Resample a 1D signal from `src_sfreq` to `dst_sfreq` using anti-aliased Lanczos-3 or linear interpolation.
pub fn resample_1d(
    signal: &[f32],
    src_sfreq: f64,
    dst_sfreq: f64,
    method: ResampleMethod,
) -> Vec<f32> {
    if signal.is_empty() || (src_sfreq - dst_sfreq).abs() < 1e-6 {
        return signal.to_vec();
    }
    let n_in = signal.len();
    let n_out = ((n_in as f64) * dst_sfreq / src_sfreq).round().max(1.0) as usize;
    let ratio = src_sfreq / dst_sfreq;
    let mut out = Vec::with_capacity(n_out);

    match method {
        ResampleMethod::Linear => {
            for i in 0..n_out {
                let pos = (i as f64) * ratio;
                let idx = (pos.floor() as usize).min(n_in - 1);
                let next = (idx + 1).min(n_in - 1);
                let frac = (pos - idx as f64).clamp(0.0, 1.0);
                let val = (1.0 - frac) * (signal[idx] as f64) + frac * (signal[next] as f64);
                out.push(val as f32);
            }
        }
        ResampleMethod::Lanczos => {
            let a = 3.0_f64;
            // Anti-aliasing low-pass scaling when downsampling.
            let scale = if dst_sfreq < src_sfreq {
                dst_sfreq / src_sfreq
            } else {
                1.0
            };
            let support = (a / scale).ceil() as isize;
            for i in 0..n_out {
                let center = (i as f64) * ratio;
                let base = center.floor() as isize;
                let mut acc = 0.0;
                let mut wsum = 0.0;
                for offset in -support..=support {
                    let k = base + offset;
                    let idx = k.clamp(0, (n_in - 1) as isize) as usize;
                    let dx = (center - k as f64) * scale;
                    if dx.abs() < a {
                        let w = sinc(dx) * sinc(dx / a);
                        acc += (signal[idx] as f64) * w;
                        wsum += w;
                    }
                }
                let val = if wsum.abs() > 1e-12 { acc / wsum } else { 0.0 };
                out.push(val as f32);
            }
        }
    }
    out
}

/// Apply common average reference across channels in-place (`[n_ch][n_t]`).
pub fn common_average_reference(channels: &mut [Vec<f32>]) {
    if channels.len() < 2 {
        return;
    }
    let n_ch = channels.len() as f64;
    let n_t = channels[0].len();
    for t in 0..n_t {
        let mean = channels.iter().map(|ch| ch[t] as f64).sum::<f64>() / n_ch;
        for ch in channels.iter_mut() {
            ch[t] = (ch[t] as f64 - mean) as f32;
        }
    }
}

/// Generate `amplitude_uv100` view: divide physical `uV` by `100.0` and clip to `[-20, 20]`.
pub fn view_amplitude_uv100(recording_uv: &[Vec<f32>]) -> Vec<Vec<f32>> {
    recording_uv
        .iter()
        .map(|ch| ch.iter().map(|&v| (v / 100.0).clamp(-20.0, 20.0)).collect())
        .collect()
}

/// Generate `recording_zscore` view: per-recording, per-channel z-score clipped to `[-15, 15]`.
pub fn view_recording_zscore(recording_uv: &[Vec<f32>]) -> Vec<Vec<f32>> {
    recording_uv
        .iter()
        .map(|ch| {
            let n = ch.len().max(1) as f64;
            let mean = ch.iter().map(|&v| v as f64).sum::<f64>() / n;
            let var = ch
                .iter()
                .map(|&v| {
                    let d = v as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / n;
            let std = var.sqrt().max(1e-6);
            ch.iter()
                .map(|&v| (((v as f64 - mean) / std) as f32).clamp(-15.0, 15.0))
                .collect()
        })
        .collect()
}

/// Generate `robust_scale` view: per-recording, per-channel `(x - median) / IQR` clipped to `[-20, 20]`.
pub fn view_robust_scale(recording_uv: &[Vec<f32>]) -> Vec<Vec<f32>> {
    recording_uv
        .iter()
        .map(|ch| {
            if ch.is_empty() {
                return Vec::new();
            }
            let mut sorted = ch.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let n = sorted.len();
            let q25 = sorted[n / 4] as f64;
            let q50 = sorted[n / 2] as f64;
            let q75 = sorted[(3 * n) / 4] as f64;
            let iqr = (q75 - q25).max(1e-6);
            ch.iter()
                .map(|&v| (((v as f64 - q50) / iqr) as f32).clamp(-20.0, 20.0))
                .collect()
        })
        .collect()
}

/// Full recording preprocessing pipeline: optional notch -> bandpass -> resample -> native view.
#[allow(clippy::too_many_arguments)]
pub fn preprocess_recording(
    recording_uv: &[Vec<f32>],
    src_sfreq: f64,
    dst_sfreq: f64,
    low_hz: f64,
    high_hz: f64,
    notch_hz: Option<f64>,
    view: NativeView,
    resample_method: ResampleMethod,
) -> Vec<Vec<f32>> {
    let mut processed: Vec<Vec<f32>> = recording_uv
        .iter()
        .map(|ch| {
            let x = if let Some(line) = notch_hz {
                notch_zero_phase(ch, src_sfreq, line, 30.0)
            } else {
                ch.clone()
            };
            // Resample first if target sfreq is higher than src_sfreq, or filter safely below Nyquist.
            if (src_sfreq - dst_sfreq).abs() > 1e-6 && dst_sfreq > src_sfreq {
                let up = resample_1d(&x, src_sfreq, dst_sfreq, resample_method);
                bandpass_zero_phase(&up, dst_sfreq, low_hz, high_hz)
            } else {
                let safe_hi = high_hz.min(0.45 * src_sfreq.min(dst_sfreq));
                let filt = if high_hz >= 0.47 * dst_sfreq && (src_sfreq - dst_sfreq).abs() < 1e-6 {
                    bandpass_zero_phase(&x, src_sfreq, low_hz, high_hz)
                } else {
                    bandpass_zero_phase(&x, src_sfreq, low_hz, safe_hi)
                };
                resample_1d(&filt, src_sfreq, dst_sfreq, resample_method)
            }
        })
        .collect();

    match view {
        NativeView::AmplitudeUv100 => view_amplitude_uv100(&processed),
        NativeView::RecordingZscore => view_recording_zscore(&processed),
        NativeView::RrestCar => {
            common_average_reference(&mut processed);
            view_amplitude_uv100(&processed)
        }
        NativeView::RobustScale => view_robust_scale(&processed),
    }
}

#[derive(Debug, Deserialize)]
pub struct PrepareManifest {
    pub dataset: String,
    pub task: String,
    #[serde(default = "default_version")]
    pub version: String,
    pub classes: Vec<String>,
    #[serde(default)]
    pub montage: MontageKind,
    pub recordings: Vec<RecordingEntry>,
}

fn default_version() -> String {
    "pigmark-dsp-v1".into()
}

#[derive(Debug, Deserialize)]
pub struct RecordingEntry {
    pub path: PathBuf,
    pub subject: String,
    #[serde(default = "default_session")]
    pub session: String,
    #[serde(default = "default_run")]
    pub run: String,
    pub label: usize,
    /// Optional explicit channels & sfreq when reading a 2D `[C, T]` `.npy` recording.
    pub channels: Option<Vec<String>>,
    pub sfreq: Option<f64>,
}

fn default_session() -> String {
    "ses-0".into()
}

fn default_run() -> String {
    "run-0".into()
}

#[derive(Debug, Serialize)]
struct BundleDataset {
    schema: u32,
    dataset: String,
    task: String,
    version: String,
    sfreq: u32,
    channels: Vec<String>,
    channel_positions_xyz: Vec<[f32; 3]>,
    channel_bipolar_dirs: Vec<[f32; 3]>,
    montage: MontageKind,
    n_times: usize,
    classes: Vec<String>,
    samples: Vec<BundleSample>,
    preprocessing: serde_json::Value,
}

#[derive(Debug, Serialize)]
struct BundleSample {
    id: String,
    subject: String,
    session: String,
    run: String,
    label: usize,
    recording_id: String,
    start_sec: f64,
    duration_sec: f64,
}

#[derive(Debug, Clone)]
pub struct PrepareConfig {
    pub manifest: PathBuf,
    pub output: PathBuf,
    pub sfreq: u32,
    pub window_sec: f64,
    pub stride_sec: Option<f64>,
    pub low_hz: f64,
    pub high_hz: f64,
    pub notch_hz: Option<f64>,
    pub view: NativeView,
    pub also_reve_view: bool,
    pub montage: MontageKind,
}

/// Run the pure-Rust `pigmark prepare` pipeline from EDF/BDF/NPY recordings to a SHA-256-verified bundle.
pub fn prepare_bundle(cfg: &PrepareConfig) -> Result<usize> {
    ensure!(
        cfg.sfreq == 200 || cfg.sfreq == 500 || cfg.sfreq > 0,
        "target sampling rate must be positive"
    );
    ensure!(cfg.window_sec > 0.0, "window_sec must be positive");
    let manifest_path = cfg.manifest.canonicalize().context("resolving prepare manifest")?;
    let base = manifest_path.parent().context("manifest has no parent")?;
    let manifest: PrepareManifest = plan::read_json(&manifest_path)?;
    ensure!(
        !manifest.recordings.is_empty(),
        "prepare manifest has zero recordings"
    );
    ensure!(
        manifest.classes.len() >= 2,
        "prepare manifest requires at least 2 classes"
    );

    let win_samples = (cfg.window_sec * cfg.sfreq as f64).round() as usize;
    let stride_sec = cfg.stride_sec.unwrap_or(cfg.window_sec);
    let stride_samples = (stride_sec * cfg.sfreq as f64).round().max(1.0) as usize;
    ensure!(win_samples > 0, "window length must be at least 1 sample");

    let mut canonical_channels: Option<Vec<String>> = None;
    let mut primary_epochs: Vec<f32> = Vec::new();
    let mut reve_epochs: Vec<f32> = Vec::new();
    let mut samples: Vec<BundleSample> = Vec::new();

    for (rec_idx, rec) in manifest.recordings.iter().enumerate() {
        ensure!(
            rec.label < manifest.classes.len(),
            "recording {rec_idx} label {} out of range",
            rec.label
        );
        let rec_path = if rec.path.is_absolute() {
            rec.path.clone()
        } else {
            base.join(&rec.path)
        };
        let ext = rec_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let (channels, src_sfreq, raw_uv) = if ext == "edf" || ext == "bdf" {
            let edf = read_edf_or_bdf(&rec_path)?;
            (edf.channels, edf.sfreq, edf.data_uv)
        } else if ext == "npy" {
            let (shape, flat) = read_npy_f32(&rec_path)?;
            ensure!(
                shape.len() == 2,
                "expected 2D [C, T] .npy recording, got shape {:?}",
                shape
            );
            let n_ch = shape[0];
            let n_t = shape[1];
            let ch_names = rec
                .channels
                .clone()
                .context("channels required for .npy recording entry")?;
            ensure!(ch_names.len() == n_ch, "channel name count mismatch");
            let sfreq = rec
                .sfreq
                .context("sfreq required for .npy recording entry")?;
            let rows = (0..n_ch)
                .map(|c| flat[c * n_t..(c + 1) * n_t].to_vec())
                .collect();
            (ch_names, sfreq, rows)
        } else if ext == "mat" {
            let vars = read_mat_file(&rec_path)?;
            let mat_val = vars
                .get("y")
                .or_else(|| vars.values().find(|v| matches!(v, MatValue::Numeric { shape, .. } if shape.len() == 2)))
                .with_context(|| format!("no 2D numeric array found in {}", rec_path.display()))?;
            let (n_ch, n_t, flat) = mat_val.as_f64_2d()?;
            let ch_names = rec
                .channels
                .clone()
                .context("channels required for .mat recording entry")?;
            ensure!(ch_names.len() == n_ch, "channel name count mismatch for .mat");
            let sfreq = rec
                .sfreq
                .context("sfreq required for .mat recording entry")?;
            let rows = (0..n_ch)
                .map(|c| flat[c * n_t..(c + 1) * n_t].iter().map(|&v| v as f32).collect())
                .collect();
            (ch_names, sfreq, rows)
        } else {
            bail!("unsupported recording format for {}", rec_path.display());
        };

        if let Some(expected) = &canonical_channels {
            ensure!(
                expected == &channels,
                "channel mismatch in {}: expected {:?}, got {:?}",
                rec_path.display(),
                expected,
                channels
            );
        } else {
            canonical_channels = Some(channels.clone());
        }

        let primary = preprocess_recording(
            &raw_uv,
            src_sfreq,
            cfg.sfreq as f64,
            cfg.low_hz,
            cfg.high_hz,
            cfg.notch_hz,
            cfg.view,
            ResampleMethod::Lanczos,
        );
        let reve = if cfg.also_reve_view {
            Some(preprocess_recording(
                &raw_uv,
                src_sfreq,
                cfg.sfreq as f64,
                0.5,
                (0.4975 * cfg.sfreq as f64).min(99.5),
                cfg.notch_hz,
                NativeView::RecordingZscore,
                ResampleMethod::Lanczos,
            ))
        } else {
            None
        };

        let n_ch = primary.len();
        let n_t = primary[0].len();
        ensure!(
            n_t >= win_samples,
            "recording {} too short ({n_t} samples < window {win_samples})",
            rec_path.display()
        );

        let recording_id = format!("{}/{}/{}", rec.subject, rec.session, rec.run);
        let mut start = 0usize;
        let mut ordinal = 0usize;
        while start + win_samples <= n_t {
            for ch in &primary {
                primary_epochs.extend_from_slice(&ch[start..start + win_samples]);
            }
            if let Some(rv) = &reve {
                for ch in rv {
                    reve_epochs.extend_from_slice(&ch[start..start + win_samples]);
                }
            }
            samples.push(BundleSample {
                id: format!("{}:{}:{}:{ordinal}", rec.subject, rec.session, rec.run),
                subject: rec.subject.clone(),
                session: rec.session.clone(),
                run: rec.run.clone(),
                label: rec.label,
                recording_id: recording_id.clone(),
                start_sec: start as f64 / cfg.sfreq as f64,
                duration_sec: cfg.window_sec,
            });
            ordinal += 1;
            start += stride_samples;
        }
        let _ = n_ch;
    }

    let channels = canonical_channels.context("no channels extracted")?;
    let effective_montage = if cfg.montage != MontageKind::Auto {
        cfg.montage
    } else {
        manifest.montage
    };
    let coords = resolve_channels(&channels, effective_montage)?;
    let channel_positions_xyz: Vec<[f32; 3]> = coords.iter().map(|c| c.xyz).collect();
    let channel_bipolar_dirs: Vec<[f32; 3]> = coords.iter().map(|c| c.bipolar_dir).collect();

    fs::create_dir_all(&cfg.output)
        .with_context(|| format!("creating bundle dir {}", cfg.output.display()))?;
    let sig_path = cfg.output.join("signals.npy");
    let shape = [samples.len(), channels.len(), win_samples];
    write_npy_f32(&sig_path, &shape, &primary_epochs)?;
    let signals_sha256 = file_sha256(&sig_path)?;

    let mut reve_meta = serde_json::Value::Null;
    if cfg.also_reve_view {
        let reve_dir = cfg.output.join("reve");
        fs::create_dir_all(&reve_dir)?;
        let reve_path = reve_dir.join("signals.npy");
        write_npy_f32(&reve_path, &shape, &reve_epochs)?;
        let reve_sha = file_sha256(&reve_path)?;
        let reve_meta_fs = reve_path.metadata()?;
        reve_meta = serde_json::json!({
            "path": "reve/signals.npy",
            "sha256": reve_sha,
            "bytes": reve_meta_fs.len(),
            "bandpass_hz": [0.5, (0.4975 * cfg.sfreq as f64).min(99.5)],
            "normalization": "recording_zscore_clip15",
        });
    }

    let bundle_doc = BundleDataset {
        schema: SCHEMA,
        dataset: manifest.dataset,
        task: manifest.task,
        version: manifest.version,
        sfreq: cfg.sfreq,
        channels,
        channel_positions_xyz,
        channel_bipolar_dirs,
        montage: effective_montage,
        n_times: win_samples,
        classes: manifest.classes,
        samples,
        preprocessing: serde_json::json!({
            "engine": "pigmark-dsp-rust",
            "sfreq": cfg.sfreq,
            "bandpass_hz": [cfg.low_hz, cfg.high_hz],
            "notch_hz": cfg.notch_hz,
            "view": cfg.view,
            "signals_sha256": signals_sha256,
            "reve": reve_meta,
        }),
    };
    plan::write_json(File::create(cfg.output.join("dataset.json"))?, &bundle_doc)?;
    Ok(shape[0])
}
