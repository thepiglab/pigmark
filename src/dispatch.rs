//! Pure-Rust atomic `mkdir` multi-GPU / multi-node Slurm work-stealer.
//!
//! Replaces brittle Python dispatchers with a zero-dependency, POSIX-atomic work-stealing loop
//! that works across 1 GPU, N GPUs, multi-node Slurm allocations, or CPU-only workers without
//! any hardcoded GPU SKU or task-count restrictions.

use crate::plan::{self, Adaptation, Plan};
use crate::runner::{self, Device};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct DispatchStats {
    pub worker_id: String,
    pub device: String,
    pub completed: usize,
    pub skipped_done: usize,
    pub skipped_claimed: usize,
    pub failed: usize,
}

fn adaptation_priority(adaptation: Adaptation) -> u8 {
    // Schedule longest workloads first to eliminate multi-GPU straggler tail latency.
    match adaptation {
        Adaptation::FullFinetune => 0,
        Adaptation::FrozenRich => 1,
        Adaptation::FrozenBackbone => 2,
        Adaptation::DeployStream | Adaptation::CausalOnlineEa | Adaptation::RecordingEa => 3,
        Adaptation::FrozenLinear => 4,
    }
}

fn default_worker_id() -> String {
    let host = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("SLURMD_NODENAME"))
        .unwrap_or_else(|_| "local".into());
    let rank = std::env::var("SLURM_PROCID").unwrap_or_else(|_| "0".into());
    let pid = std::process::id();
    format!("{host}-rank{rank}-pid{pid}")
}

/// Atomically claim and execute pending trials from `plan_dir` using `claims_dir`.
pub fn dispatch(
    plan_dir: &Path,
    plan: &Plan,
    claims_dir: &Path,
    device: Device,
    max_trials: Option<usize>,
    worker_id: Option<String>,
) -> Result<DispatchStats> {
    fs::create_dir_all(claims_dir)
        .with_context(|| format!("creating claims directory {}", claims_dir.display()))?;
    let resolved = device.resolve();
    let worker = worker_id.unwrap_or_else(default_worker_id);

    // Order trials by priority (full_finetune first) while keeping deterministic tie-break by index.
    let mut order: Vec<usize> = (0..plan.trials.len()).collect();
    order.sort_by_key(|&idx| (adaptation_priority(plan.trials[idx].spec.adaptation), idx));

    let mut stats = DispatchStats {
        worker_id: worker.clone(),
        device: resolved.name().to_owned(),
        completed: 0,
        skipped_done: 0,
        skipped_claimed: 0,
        failed: 0,
    };

    eprintln!(
        "[dispatch:{worker}] device={} trials={} claims={}",
        stats.device,
        plan.trials.len(),
        claims_dir.display()
    );

    let mut executed = 0usize;
    for idx in order {
        if let Some(limit) = max_trials
            && executed >= limit
        {
            break;
        }
        let trial = &plan.trials[idx];
        let result_path = plan_dir.join("runs").join(&trial.id).join("result.json");
        if result_path.exists() {
            stats.skipped_done += 1;
            continue;
        }

        let claim_path = claims_dir.join(format!("{}.claim", trial.id));
        match fs::create_dir(&claim_path) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                stats.skipped_claimed += 1;
                continue;
            }
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("atomic claim failed at {}", claim_path.display()));
            }
        }

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = plan::write_json(
            File::create(claim_path.join("owner.json"))?,
            &serde_json::json!({
                "worker_id": worker,
                "device": stats.device,
                "trial_id": trial.id,
                "trial_index": idx,
                "claimed_unix_sec": ts,
            }),
        );

        executed += 1;
        match runner::run_trial(plan_dir, plan, trial, resolved) {
            Ok(()) => {
                stats.completed += 1;
                let _ = fs::write(claim_path.join("done"), b"ok\n");
            }
            Err(err) => {
                stats.failed += 1;
                let _ = plan::write_json(
                    File::create(claim_path.join("error.json"))?,
                    &serde_json::json!({ "error": format!("{err:#}") }),
                );
                eprintln!("[dispatch:{worker}] trial {} failed: {err:#}", trial.id);
            }
        }
    }

    eprintln!(
        "[dispatch:{worker}] finished: completed={} skipped_done={} skipped_claimed={} failed={}",
        stats.completed, stats.skipped_done, stats.skipped_claimed, stats.failed
    );
    ensure!(
        stats.failed == 0,
        "dispatch worker {worker} encountered {} trial failure(s)",
        stats.failed
    );
    Ok(stats)
}
