use crate::plan::{self, Backend, DataRef, Dataset, Partition, Plan, SCHEMA, Trial};
use anyhow::{Context, Result, bail, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Clone, Copy, ValueEnum)]
pub enum Device {
    Cuda,
    Cpu,
}

impl Device {
    fn name(self) -> &'static str {
        match self {
            Self::Cuda => "cuda:0",
            Self::Cpu => "cpu",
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
    class: usize,
}

#[derive(Debug, Deserialize, Serialize)]
struct Scores {
    balanced_accuracy: f64,
    f1_macro: f64,
    kappa: f64,
    accuracy: f64,
    confusion_matrix: Vec<Vec<u64>>,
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
        let mut matrix = vec![vec![0_u64; classes]; classes];
        let mut expected = test
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        for prediction in &self.predictions {
            ensure!(
                expected.remove(&prediction.index),
                "duplicate or out-of-split prediction index {}",
                prediction.index
            );
            ensure!(
                prediction.class < classes,
                "invalid prediction class {}",
                prediction.class
            );
            let sample = dataset
                .samples
                .get(prediction.index)
                .context("invalid dataset row")?;
            matrix[sample.label][prediction.class] += 1;
        }
        ensure!(expected.is_empty(), "test predictions are incomplete");
        let count = test.len() as f64;
        let mut balanced_accuracy = 0.0;
        let mut f1 = 0.0;
        let mut chance = 0.0;
        let mut correct = 0.0;
        for class in 0..classes {
            let actual = matrix[class].iter().sum::<u64>() as f64;
            let predicted = matrix.iter().map(|row| row[class]).sum::<u64>() as f64;
            let tp = matrix[class][class] as f64;
            ensure!(actual > 0.0, "test split lacks class {class}");
            balanced_accuracy += tp / actual;
            f1 += 2.0 * tp / (actual + predicted);
            chance += (actual / count) * (predicted / count);
            correct += tp;
        }
        let accuracy = correct / count;
        Ok(Scores {
            balanced_accuracy: balanced_accuracy / classes as f64,
            f1_macro: f1 / classes as f64,
            kappa: (accuracy - chance) / (1.0 - chance),
            accuracy,
            confusion_matrix: matrix,
        })
    }
}

#[derive(Deserialize, Serialize)]
struct Completed {
    schema: u32,
    trial_id: String,
    attempt: String,
    wall_seconds: f64,
    device: String,
    validation_samples: usize,
    train_samples: usize,
    test_samples: usize,
    scores: Scores,
    metadata: Value,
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
            device: device.name(),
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
        device: device.name().to_owned(),
        train_samples: split.train.len(),
        validation_samples: split.validation.len(),
        test_samples: split.test.len(),
        scores,
        metadata: result.metadata,
    })
}

fn read_completed(path: &Path, trial: &Trial) -> Result<Completed> {
    let completed: Completed = plan::read_json(path)?;
    ensure!(
        completed.schema == SCHEMA && completed.trial_id == trial.id,
        "invalid result at {}",
        path.display()
    );
    Ok(completed)
}

fn run_trial(output: &Path, plan: &Plan, trial: &Trial, device: Device) -> Result<()> {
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
            completed.device == device.name(),
            "{} already completed on {}; use a separate plan to measure {}",
            trial.id,
            completed.device,
            device.name()
        );
        eprintln!("Skip completed {}", trial.id);
        return Ok(());
    }
    let attempt = tempfile::Builder::new()
        .prefix("attempt-")
        .tempdir_in(&attempts)?
        .keep();
    eprintln!("Run {} ({})", trial.id, attempt.display());
    match run_worker(output, plan, trial, &attempt, device) {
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

fn enum_label(value: &impl Serialize) -> Result<String> {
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
        ],
    )?;
    let mut done = 0;
    for (index, trial) in plan.trials.iter().enumerate() {
        let directory = output.join("runs").join(&trial.id);
        let path = directory.join("result.json");
        let (status, result) = if path.exists() {
            done += 1;
            ("completed", Some(read_completed(&path, trial)?))
        } else {
            (attempt_status(&directory)?, None)
        };
        let spec = &trial.spec;
        let data = &plan.datasets[&spec.benchmark];
        let field = |get: fn(&Completed) -> f64| {
            result
                .as_ref()
                .map(|r| get(r).to_string())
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
            ],
        )?;
    }
    out.flush()?;
    eprintln!("{done} / {} trials complete", plan.trials.len());
    ensure!(!strict || done == plan.trials.len(), "incomplete trials");
    Ok(())
}
