use crate::metrics::{
    StreamingWindow, score_classification, score_event_sens_at_fa24h, score_regression,
};
use crate::plan::{self, Backend, DataRef, Dataset, Partition, Plan, SCHEMA, Trial};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

impl Device {
    /// Resolve `Auto` cleanly without hardcoding any specific GPU SKU.
    pub fn resolve(self) -> Self {
        match self {
            Self::Cuda => Self::Cuda,
            Self::Cpu => Self::Cpu,
            Self::Auto => {
                if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
                    let trimmed = vis.trim();
                    if !trimmed.is_empty()
                        && trimmed != "-1"
                        && !trimmed.eq_ignore_ascii_case("NoDevFiles")
                    {
                        return Self::Cuda;
                    }
                    return Self::Cpu;
                }
                if Command::new("nvidia-smi")
                    .arg("-L")
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .is_ok_and(|s| s.success())
                {
                    Self::Cuda
                } else {
                    Self::Cpu
                }
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self.resolve() {
            Self::Cuda => "cuda:0",
            Self::Cpu | Self::Auto => "cpu",
        }
    }
}

#[derive(Serialize)]
struct Request<'a> {
    schema: u32,
    trial: &'a Trial,
    device: &'a str,
    dataset: &'a DataRef,
    partition: &'a Partition,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerResult {
    schema: u32,
    trial_id: String,
    predictions: Vec<Prediction>,
    #[serde(default)]
    metadata: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prediction {
    index: usize,
    #[serde(default)]
    class: usize,
    #[serde(default)]
    probs: Option<Vec<f64>>,
    #[serde(default)]
    value: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Scores {
    pub balanced_accuracy: f64,
    pub f1_macro: f64,
    pub kappa: f64,
    pub accuracy: f64,
    pub confusion_matrix: Vec<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auroc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auprc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brier_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macro_auroc_ovr: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl_votes: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mae: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmse: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sens_at_fa24h: Option<f64>,
}

impl WorkerResult {
    fn score(&self, trial: &Trial, test: &[usize], dataset: &Dataset) -> Result<Scores> {
        ensure!(
            self.schema == SCHEMA && self.trial_id == trial.id,
            "worker result has wrong schema or trial id"
        );
        ensure!(
            !test.is_empty() && test.len() == self.predictions.len(),
            "expected {} test predictions, got {}",
            test.len(),
            self.predictions.len()
        );
        let classes = dataset.classes.len();
        let mut expected: BTreeSet<usize> = test.iter().copied().collect();
        let mut y_true = Vec::with_capacity(test.len());
        let mut y_pred = Vec::with_capacity(test.len());
        let mut probs_vec: Vec<Vec<f64>> = Vec::with_capacity(test.len());
        let mut has_all_probs = true;
        let mut soft_targets: Vec<Vec<f64>> = Vec::with_capacity(test.len());
        let mut has_all_soft = true;
        let mut reg_true = Vec::new();
        let mut reg_pred = Vec::new();
        let mut stream_wins = Vec::new();

        for prediction in &self.predictions {
            ensure!(
                expected.remove(&prediction.index),
                "duplicate or out-of-split prediction index {}",
                prediction.index
            );
            let sample = dataset
                .samples
                .get(prediction.index)
                .context("invalid dataset row")?;
            if let (Some(yt), Some(yp)) = (sample.target, prediction.value) {
                reg_true.push(yt);
                reg_pred.push(yp);
            }
            ensure!(
                prediction.class < classes,
                "invalid prediction class {}",
                prediction.class
            );
            y_true.push(sample.label);
            y_pred.push(prediction.class);

            if let Some(p) = &prediction.probs {
                ensure!(
                    p.len() == classes && p.iter().all(|v| v.is_finite()),
                    "invalid probability vector for index {}",
                    prediction.index
                );
                if classes == 2
                    && let (Some(rec), Some(st), Some(dur)) =
                        (&sample.recording_id, sample.start_sec, sample.duration_sec)
                {
                    stream_wins.push(StreamingWindow {
                        recording_id: rec.clone(),
                        start_sec: st,
                        duration_sec: dur,
                        score: p[1],
                        is_event: sample.label == 1,
                    });
                }
                probs_vec.push(p.clone());
            } else {
                has_all_probs = false;
            }
            if let Some(st) = &sample.soft_label {
                soft_targets.push(st.clone());
            } else {
                has_all_soft = false;
            }
        }
        ensure!(expected.is_empty(), "test predictions are incomplete");

        let cls = score_classification(
            &y_true,
            &y_pred,
            classes,
            if has_all_probs {
                Some(probs_vec.as_slice())
            } else {
                None
            },
            if has_all_soft && has_all_probs {
                Some(soft_targets.as_slice())
            } else {
                None
            },
        )?;

        let (r2, mae, rmse) = if reg_true.len() == test.len() {
            let rm = score_regression(&reg_true, &reg_pred)?;
            (Some(rm.r2), Some(rm.mae), Some(rm.rmse))
        } else {
            (None, None, None)
        };

        let sens_at_fa24h = if !stream_wins.is_empty() && stream_wins.iter().any(|w| w.is_event) {
            score_event_sens_at_fa24h(&stream_wins, 1.0, 10.0)
                .ok()
                .map(|m| m.sens_at_fa24h)
        } else {
            None
        };

        Ok(Scores {
            balanced_accuracy: cls.balanced_accuracy,
            f1_macro: cls.f1_macro,
            kappa: cls.kappa,
            accuracy: cls.accuracy,
            confusion_matrix: cls.confusion_matrix,
            auroc: cls.auroc,
            auprc: cls.auprc,
            brier_score: cls.brier_score,
            macro_auroc_ovr: cls.macro_auroc_ovr,
            kl_votes: cls.kl_votes,
            r2,
            mae,
            rmse,
            sens_at_fa24h,
        })
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct TrialProfile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_vram_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_vram_reserved_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms_per_window: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infer_latency_ms_batch1_p50: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub infer_latency_ms_batch1_p95: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throughput_windows_per_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throughput_eeg_hours_per_gpu_min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_count_total: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub param_count_trainable: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_disk_mb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_channels: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_train_windows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_val_windows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_test_windows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
}

impl TrialProfile {
    pub fn has_telemetry(&self) -> bool {
        self.peak_vram_mb.is_some()
            || self.peak_rss_mb.is_some()
            || self.latency_ms_per_window.is_some()
            || self.infer_latency_ms_batch1_p50.is_some()
            || self.param_count_total.is_some()
            || self.throughput_eeg_hours_per_gpu_min.is_some()
            || self.wall_time_s.is_some()
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Completed {
    pub schema: u32,
    pub trial_id: String,
    pub attempt: String,
    pub wall_seconds: f64,
    pub device: String,
    pub validation_samples: usize,
    pub train_samples: usize,
    pub test_samples: usize,
    pub scores: Scores,
    #[serde(default)]
    pub metadata: Value,
}

impl Completed {
    /// Extract systems & efficiency telemetry from `metadata["profile"]` with fallback to top-level `metadata`.
    pub fn extract_profile(&self) -> TrialProfile {
        let nested = self.metadata.get("profile").and_then(Value::as_object);
        let top = self.metadata.as_object();
        let lookup = |key: &str| -> Option<&Value> {
            nested
                .and_then(|m| m.get(key))
                .filter(|v| !v.is_null())
                .or_else(|| top.and_then(|m| m.get(key)).filter(|v| !v.is_null()))
        };
        let get_f64 = |key: &str| -> Option<f64> {
            lookup(key)
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
        };
        let get_u64 = |key: &str| -> Option<u64> {
            lookup(key).and_then(|v| {
                v.as_u64().or_else(|| {
                    v.as_f64()
                        .filter(|f| f.is_finite() && *f >= 0.0)
                        .map(|f| f.round() as u64)
                })
            })
        };
        let get_usize = |key: &str| -> Option<usize> {
            get_u64(key).and_then(|v| usize::try_from(v).ok())
        };
        let get_str = |key: &str| -> Option<String> {
            lookup(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };

        let latency_ms_per_window = get_f64("latency_ms_per_window");
        let window_sec = get_f64("window_sec");
        let throughput_windows_per_s = get_f64("throughput_windows_per_s").or_else(|| {
            latency_ms_per_window
                .filter(|&ms| ms > 0.0)
                .map(|ms| 1000.0 / ms)
        });
        let throughput_eeg_hours_per_gpu_min =
            get_f64("throughput_eeg_hours_per_gpu_min").or_else(|| {
                match (throughput_windows_per_s, window_sec) {
                    (Some(wps), Some(ws)) if wps >= 0.0 && ws > 0.0 => {
                        Some(wps * ws * 60.0 / 3600.0)
                    }
                    _ => None,
                }
            });

        TrialProfile {
            wall_time_s: get_f64("wall_time_s"),
            load_time_s: get_f64("load_time_s"),
            extract_time_s: get_f64("extract_time_s"),
            train_time_s: get_f64("train_time_s"),
            eval_time_s: get_f64("eval_time_s"),
            peak_vram_mb: get_f64("peak_vram_mb"),
            peak_vram_reserved_mb: get_f64("peak_vram_reserved_mb"),
            peak_rss_mb: get_f64("peak_rss_mb"),
            latency_ms_per_window,
            infer_latency_ms_batch1_p50: get_f64("infer_latency_ms_batch1_p50"),
            infer_latency_ms_batch1_p95: get_f64("infer_latency_ms_batch1_p95"),
            throughput_windows_per_s,
            throughput_eeg_hours_per_gpu_min,
            param_count_total: get_u64("param_count_total"),
            param_count_trainable: get_u64("param_count_trainable"),
            model_disk_mb: get_f64("model_disk_mb"),
            n_channels: get_usize("n_channels"),
            window_sec,
            n_train_windows: get_usize("n_train_windows"),
            n_val_windows: get_usize("n_val_windows"),
            n_test_windows: get_usize("n_test_windows"),
            gpu_name: get_str("gpu_name"),
        }
    }
}

/// Locate a completed trial artifact (`result.json`, falling back to `summary.json`).
pub fn completed_result_path(run_dir: &Path) -> Option<PathBuf> {
    let result = run_dir.join("result.json");
    if result.exists() {
        return Some(result);
    }
    let summary = run_dir.join("summary.json");
    if summary.exists() {
        return Some(summary);
    }
    None
}

fn publish(path: &Path, value: &impl Serialize) -> Result<()> {
    let temp = tempfile::NamedTempFile::new_in(path.parent().context("missing parent directory")?)?;
    plan::write_json(temp.as_file(), value)?;
    temp.as_file().sync_all()?;
    temp.persist_noclobber(path)?;
    Ok(())
}

fn run_worker(
    output: &Path,
    plan: &Plan,
    trial: &Trial,
    attempt: &Path,
    device: Device,
) -> Result<Completed> {
    let started = Instant::now();
    let resolved_device = device.resolve();
    let data = &plan.datasets[&trial.spec.benchmark];
    let dataset = plan::verify_data(data)?;
    let split = plan::load_partition(output, &trial.spec.partition_sha256)?;
    if let Some(checkpoint) = &trial.spec.checkpoint {
        ensure!(
            plan::file_sha256(&checkpoint.path)? == checkpoint.sha256,
            "checkpoint changed since planning: {}",
            checkpoint.path.display()
        );
    }
    let mut command = match &trial.spec.backend {
        Backend::Braindecode { .. } => {
            let mut cmd = Command::new(&plan.python);
            cmd.env("MNE_DONTWRITE_HOME", "true");
            cmd.arg("-u").arg(plan::worker_path(output, plan)?);
            cmd
        }
        Backend::Command { argv, .. } => {
            let (executable, args) = argv
                .split_first()
                .context("missing custom worker executable")?;
            let mut cmd = Command::new(executable);
            cmd.args(args);
            cmd
        }
        Backend::Adapter { script, runner, .. } => {
            let mut cmd = Command::new(&plan.python);
            cmd.env("MNE_DONTWRITE_HOME", "true");
            let runner_script = runner
                .clone()
                .unwrap_or_else(|| Path::new("workers/runner.py").to_path_buf());
            cmd.arg("-u")
                .arg(runner_script)
                .arg("--adapter")
                .arg(script);
            cmd
        }
    };
    for name in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ] {
        command.env(name, "1");
    }
    let request_path = attempt.join("request.json");
    plan::write_json(
        File::create(&request_path)?,
        &Request {
            schema: SCHEMA,
            trial,
            device: resolved_device.name(),
            dataset: data,
            partition: &split,
        },
    )?;
    let result_path = attempt.join("predictions.json");
    let log = File::create(attempt.join("worker.log"))?;
    command
        .current_dir(attempt)
        .arg(&request_path)
        .arg(&result_path)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    let status = command
        .status()
        .with_context(|| format!("starting worker for {}", trial.id))?;
    ensure!(status.success(), "worker exited with {status}");
    let result: WorkerResult = plan::read_json(&result_path)?;
    let scores = result.score(trial, &split.test, &dataset)?;
    let name = attempt
        .file_name()
        .and_then(|value| value.to_str())
        .context("invalid attempt directory")?;
    Ok(Completed {
        schema: SCHEMA,
        trial_id: trial.id.clone(),
        attempt: name.to_owned(),
        wall_seconds: started.elapsed().as_secs_f64(),
        device: resolved_device.name().to_owned(),
        train_samples: split.train.len(),
        validation_samples: split.validation.len(),
        test_samples: split.test.len(),
        scores,
        metadata: result.metadata,
    })
}

pub fn read_completed(path: &Path, trial: &Trial) -> Result<Completed> {
    let completed: Completed = plan::read_json(path)?;
    ensure!(
        completed.schema == SCHEMA && completed.trial_id == trial.id,
        "invalid result at {}",
        path.display()
    );
    Ok(completed)
}

pub fn run_trial(output: &Path, plan: &Plan, trial: &Trial, device: Device) -> Result<()> {
    let resolved_device = device.resolve();
    let run_dir = output.join("runs").join(&trial.id);
    let attempts = run_dir.join("attempts");
    fs::create_dir_all(&attempts)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(run_dir.join("lock"))?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => bail!("{} is already running", trial.id),
        Err(error) => return Err(error).context("locking run directory"),
    };
    let result_path = run_dir.join("result.json");
    if result_path.exists() {
        let completed = read_completed(&result_path, trial)?;
        ensure!(
            completed.device == resolved_device.name(),
            "{} already completed on {}; use a separate plan to measure {}",
            trial.id,
            completed.device,
            resolved_device.name()
        );
        eprintln!("Skip completed {}", trial.id);
        return Ok(());
    }
    let attempt = tempfile::Builder::new()
        .prefix("attempt-")
        .tempdir_in(&attempts)?
        .keep();
    eprintln!("Run {} ({})", trial.id, attempt.display());
    match run_worker(output, plan, trial, &attempt, resolved_device) {
        Ok(result) => publish(&result_path, &result),
        Err(error) => {
            publish(
                &attempt.join("failure.json"),
                &serde_json::json!({"error": format!("{error:#}")}),
            )?;
            Err(error).with_context(|| format!("{} failed; see {}", trial.id, attempt.display()))
        }
    }
}

pub fn run(output: &Path, plan: &Plan, index: Option<usize>, device: Device) -> Result<()> {
    if let Some(index) = index {
        return run_trial(
            output,
            plan,
            plan.trials.get(index).context("trial index out of range")?,
            device,
        );
    }
    let mut failures = 0;
    for trial in &plan.trials {
        if let Err(error) = run_trial(output, plan, trial, device) {
            failures += 1;
            eprintln!("{error:#}");
        }
    }
    ensure!(failures == 0, "{failures} trial(s) failed");
    Ok(())
}

fn shell_quote(path: &Path) -> Result<String> {
    let value = path.to_str().context("Slurm paths must be UTF-8")?;
    Ok(format!("'{}'", value.replace('\'', "'\"'\"'")))
}

pub fn slurm_script(
    output: &Path,
    plan: &Plan,
    concurrency: u32,
    cpus: u32,
    memory_gib: u32,
    time: &str,
) -> Result<()> {
    ensure!(
        concurrency > 0 && cpus > 0 && memory_gib > 0,
        "Slurm requests must be positive"
    );
    ensure!(
        !time.is_empty()
            && time
                .bytes()
                .all(|byte| byte.is_ascii_digit() || byte == b':' || byte == b'-'),
        "invalid Slurm time"
    );
    let max_workers = plan
        .trials
        .iter()
        .map(|trial| trial.spec.training.loader_workers)
        .max()
        .unwrap_or(0);
    ensure!(
        cpus > max_workers,
        "request at least {} CPUs per task",
        u64::from(max_workers) + 1
    );
    let binary = shell_quote(&std::env::current_exe()?)?;
    let output = shell_quote(output)?;
    let mut stdout = io::stdout().lock();
    writeln!(
        stdout,
        "#!/bin/bash\n#SBATCH --job-name=pigmark\n#SBATCH --array=0-{}%{concurrency}",
        plan.trials.len() - 1
    )?;
    writeln!(
        stdout,
        "#SBATCH --ntasks=1\n#SBATCH --cpus-per-task={cpus}\n#SBATCH --mem={memory_gib}G\n#SBATCH --time={time}"
    )?;
    writeln!(stdout, "#SBATCH --gres=gpu:1\nset -euo pipefail")?;
    writeln!(
        stdout,
        r#"exec {binary} run --plan {output} --index "${{SLURM_ARRAY_TASK_ID}}" --device cuda"#
    )?;
    Ok(())
}

fn attempt_status(run_dir: &Path) -> Result<&'static str> {
    let attempts = match fs::read_dir(run_dir.join("attempts")) {
        Ok(attempts) => attempts,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok("pending"),
        Err(err) => return Err(err.into()),
    };
    let mut failed = false;
    for attempt in attempts {
        let attempt = attempt?;
        if attempt.file_type()?.is_dir() {
            if !attempt.path().join("failure.json").exists() {
                return Ok("no_result");
            }
            failed = true;
        }
    }
    Ok(if failed { "failed" } else { "pending" })
}

fn csv_row(out: &mut impl Write, fields: &[&str]) -> Result<()> {
    for (index, field) in fields.iter().enumerate() {
        if index != 0 {
            write!(out, ",")?;
        }
        write!(out, "\"{}\"", field.replace('"', "\"\""))?;
    }
    writeln!(out)?;
    Ok(())
}

pub fn enum_label(value: &impl Serialize) -> Result<String> {
    serde_json::to_value(value)?
        .as_str()
        .map(str::to_owned)
        .context("expected string enum")
}

pub fn report(output: &Path, plan: &Plan, strict: bool) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    csv_row(
        &mut out,
        &[
            "index",
            "trial_id",
            "model",
            "benchmark",
            "dataset",
            "task",
            "data_version",
            "fold",
            "seed",
            "adaptation",
            "status",
            "pretraining_overlap",
            "partition_sha256",
            "train_count",
            "validation_count",
            "test_count",
            "balanced_accuracy",
            "f1_macro",
            "kappa",
            "accuracy",
            "wall_seconds",
            "device",
            "attempt",
            "auroc",
            "auprc",
            "brier_score",
            "macro_auroc_ovr",
            "kl_votes",
            "r2",
            "mae",
            "rmse",
            "sens_at_fa24h",
            "peak_vram_mb",
            "peak_vram_reserved_mb",
            "peak_rss_mb",
            "latency_ms_per_window",
            "infer_latency_ms_batch1_p50",
            "infer_latency_ms_batch1_p95",
            "throughput_windows_per_s",
            "throughput_eeg_hours_per_gpu_min",
            "param_count_total",
            "param_count_trainable",
            "model_disk_mb",
            "n_channels",
            "window_sec",
            "gpu_name",
        ],
    )?;
    let mut done = 0;
    for (index, trial) in plan.trials.iter().enumerate() {
        let directory = output.join("runs").join(&trial.id);
        let (status, result) = if let Some(path) = completed_result_path(&directory) {
            done += 1;
            ("completed", Some(read_completed(&path, trial)?))
        } else {
            (attempt_status(&directory)?, None)
        };
        let profile = result.as_ref().map(Completed::extract_profile);
        let spec = &trial.spec;
        let data = &plan.datasets[&spec.benchmark];
        let field = |get: fn(&Completed) -> f64| {
            result
                .as_ref()
                .map(|r| get(r).to_string())
                .unwrap_or_default()
        };
        let opt_field = |get: fn(&Completed) -> Option<f64>| {
            result
                .as_ref()
                .and_then(get)
                .map(|v| v.to_string())
                .unwrap_or_default()
        };
        let opt_prof_f64 = |get: fn(&TrialProfile) -> Option<f64>| {
            profile
                .as_ref()
                .and_then(get)
                .map(|v| v.to_string())
                .unwrap_or_default()
        };
        let opt_prof_u64 = |get: fn(&TrialProfile) -> Option<u64>| {
            profile
                .as_ref()
                .and_then(get)
                .map(|v| v.to_string())
                .unwrap_or_default()
        };
        let opt_prof_usize = |get: fn(&TrialProfile) -> Option<usize>| {
            profile
                .as_ref()
                .and_then(get)
                .map(|v| v.to_string())
                .unwrap_or_default()
        };
        csv_row(
            &mut out,
            &[
                &index.to_string(),
                &trial.id,
                &spec.model,
                &spec.benchmark,
                &data.dataset,
                &data.task,
                &data.version,
                &spec.fold.to_string(),
                &spec.seed.to_string(),
                &enum_label(&spec.adaptation)?,
                status,
                &enum_label(&spec.pretraining_overlap)?,
                &spec.partition_sha256,
                &result
                    .as_ref()
                    .map(|r| r.train_samples.to_string())
                    .unwrap_or_default(),
                &result
                    .as_ref()
                    .map(|r| r.validation_samples.to_string())
                    .unwrap_or_default(),
                &result
                    .as_ref()
                    .map(|r| r.test_samples.to_string())
                    .unwrap_or_default(),
                &field(|r| r.scores.balanced_accuracy),
                &field(|r| r.scores.f1_macro),
                &field(|r| r.scores.kappa),
                &field(|r| r.scores.accuracy),
                &field(|r| r.wall_seconds),
                result.as_ref().map_or("", |r| &r.device),
                result.as_ref().map_or("", |r| &r.attempt),
                &opt_field(|r| r.scores.auroc),
                &opt_field(|r| r.scores.auprc),
                &opt_field(|r| r.scores.brier_score),
                &opt_field(|r| r.scores.macro_auroc_ovr),
                &opt_field(|r| r.scores.kl_votes),
                &opt_field(|r| r.scores.r2),
                &opt_field(|r| r.scores.mae),
                &opt_field(|r| r.scores.rmse),
                &opt_field(|r| r.scores.sens_at_fa24h),
                &opt_prof_f64(|p| p.peak_vram_mb),
                &opt_prof_f64(|p| p.peak_vram_reserved_mb),
                &opt_prof_f64(|p| p.peak_rss_mb),
                &opt_prof_f64(|p| p.latency_ms_per_window),
                &opt_prof_f64(|p| p.infer_latency_ms_batch1_p50),
                &opt_prof_f64(|p| p.infer_latency_ms_batch1_p95),
                &opt_prof_f64(|p| p.throughput_windows_per_s),
                &opt_prof_f64(|p| p.throughput_eeg_hours_per_gpu_min),
                &opt_prof_u64(|p| p.param_count_total),
                &opt_prof_u64(|p| p.param_count_trainable),
                &opt_prof_f64(|p| p.model_disk_mb),
                &opt_prof_usize(|p| p.n_channels),
                &opt_prof_f64(|p| p.window_sec),
                profile
                    .as_ref()
                    .and_then(|p| p.gpu_name.as_deref())
                    .unwrap_or(""),
            ],
        )?;
    }
    out.flush()?;
    eprintln!("{done} / {} trials complete", plan.trials.len());
    ensure!(!strict || done == plan.trials.len(), "incomplete trials");
    Ok(())
}
