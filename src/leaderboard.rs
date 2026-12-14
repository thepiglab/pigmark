//! Native Rust leaderboard aggregator, overlap-controlled clean-core scorer,
//! k-fold Student-t / bootstrap 95% CI engine, systems efficiency & Pareto profiler,
//! statistical significance suite (Wilcoxon, exact/MC permutation),
//! and Markdown / LaTeX / JSON exporter.

use crate::catalog::{Field, find_benchmark};
use crate::metrics::{
    bootstrap_ci, kfold_ci95, macro_kfold_ci95, normalized_skill_score, paired_permutation_p,
    wilcoxon_signed_rank_p,
};
use crate::plan::{self, Adaptation, Overlap};
use crate::runner::{self, Scores, TrialProfile};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkAggregate {
    pub benchmark: String,
    pub field: String,
    pub primary_metric: String,
    pub n_trials: usize,
    pub n_folds: usize,
    pub mean: f64,
    pub std: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub skill_score: f64,
    pub skill_std: f64,
    pub skill_ci95_low: f64,
    pub skill_ci95_high: f64,
    pub overlap: Overlap,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_channels: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_wall_seconds: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_peak_vram_mb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub median_latency_ms_batch1_p50: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelScalingBucket {
    pub bucket: String,
    pub min_channels: usize,
    pub max_channels: usize,
    pub mean_channels: f64,
    pub n_trials: usize,
    pub mean_peak_vram_mb: Option<f64>,
    pub max_peak_vram_mb: Option<f64>,
    pub mean_latency_ms_per_window: Option<f64>,
    pub median_latency_ms_batch1_p50: Option<f64>,
    pub p95_latency_ms_batch1: Option<f64>,
    pub mean_eeg_hours_per_gpu_min: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelEfficiencyProfile {
    pub n_profiled_trials: usize,
    pub param_count_m: Option<f64>,
    pub trainable_params_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_disk_mb: Option<f64>,
    pub total_bench_wall_hours: f64,
    pub mean_peak_vram_mb: Option<f64>,
    pub max_peak_vram_mb: Option<f64>,
    pub max_peak_vram_reserved_mb: Option<f64>,
    pub max_peak_rss_mb: Option<f64>,
    pub median_latency_ms_batch1_p50: Option<f64>,
    pub p95_latency_ms_batch1: Option<f64>,
    pub mean_eeg_hours_per_gpu_min: Option<f64>,
    pub gpu_names: Vec<String>,
    pub channel_scaling: Vec<ChannelScalingBucket>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelTrackRow {
    pub model: String,
    pub adaptation: String,
    pub n_benchmarks: usize,
    pub n_clean_benchmarks: usize,
    pub n_contaminated_benchmarks: usize,
    pub overall_mean: f64,
    pub overall_std: f64,
    pub overall_ci95_low: f64,
    pub overall_ci95_high: f64,
    pub overall_skill: f64,
    pub overall_skill_std: f64,
    pub overall_skill_ci95_low: f64,
    pub overall_skill_ci95_high: f64,
    pub clean_core_mean: Option<f64>,
    pub clean_core_std: Option<f64>,
    pub clean_core_ci95_low: Option<f64>,
    pub clean_core_ci95_high: Option<f64>,
    pub clean_core_skill: Option<f64>,
    pub clean_core_skill_std: Option<f64>,
    pub clean_core_skill_ci95_low: Option<f64>,
    pub clean_core_skill_ci95_high: Option<f64>,
    pub field_scores: BTreeMap<String, f64>,
    pub profile: ModelEfficiencyProfile,
    pub benchmarks: Vec<BenchmarkAggregate>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SignificanceRow {
    pub adaptation: String,
    pub reference_model: String,
    pub challenger_model: String,
    pub n_shared_pairs: usize,
    pub mean_delta: f64,
    pub delta_ci_low: f64,
    pub delta_ci_high: f64,
    pub wilcoxon_p: f64,
    pub permutation_p: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct LeaderboardOutput {
    pub schema: u32,
    pub plans_scanned: usize,
    pub trials_loaded: usize,
    pub trials_missing: usize,
    pub rows: Vec<ModelTrackRow>,
    pub significance: Vec<SignificanceRow>,
}

struct TrialObservation {
    fold: u32,
    seed: u32,
    score: f64,
    wall_seconds: f64,
    profile: TrialProfile,
    effective_channels: Option<usize>,
}

struct BenchmarkBucket {
    overlap: Overlap,
    metric_name: String,
    trials: Vec<TrialObservation>,
}

fn primary_metric_value(bench_id: &str, scores: &Scores) -> (String, f64) {
    let preferred = find_benchmark(bench_id).map(|b| b.primary_metric);
    match preferred.as_deref() {
        Some("auroc") => {
            if let Some(v) = scores.auroc {
                ("auroc".into(), v)
            } else {
                ("balanced_accuracy".into(), scores.balanced_accuracy)
            }
        }
        Some("f1_macro") => ("f1_macro".into(), scores.f1_macro),
        Some("r2") => {
            if let Some(v) = scores.r2 {
                ("r2".into(), v)
            } else {
                ("balanced_accuracy".into(), scores.balanced_accuracy)
            }
        }
        Some("accuracy") => ("accuracy".into(), scores.accuracy),
        _ => ("balanced_accuracy".into(), scores.balanced_accuracy),
    }
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        None
    } else {
        Some(finite.iter().sum::<f64>() / finite.len() as f64)
    }
}

fn max_opt(vals: &[f64]) -> Option<f64> {
    vals.iter()
        .copied()
        .filter(|v| v.is_finite())
        .max_by(f64::total_cmp)
}

fn percentile_opt(vals: &[f64], pct: f64) -> Option<f64> {
    let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return Some(sorted[0]);
    }
    let p = pct.clamp(0.0, 100.0) / 100.0;
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    Some(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

fn channel_bucket_spec(n_channels: usize) -> (usize, &'static str, usize, usize) {
    match n_channels {
        0..=8 => (0, "1-8ch", 1, 8),
        9..=24 => (1, "9-24ch", 9, 24),
        25..=40 => (2, "25-40ch", 25, 40),
        41..=80 => (3, "41-80ch", 41, 80),
        81..=160 => (4, "81-160ch", 81, 160),
        _ => (5, "161+ch", 161, usize::MAX),
    }
}

fn aggregate_efficiency_profile(trials: &[&TrialObservation]) -> ModelEfficiencyProfile {
    let mut n_profiled_trials = 0usize;
    let mut params_m = Vec::new();
    let mut trainable_m = Vec::new();
    let mut disk_mb = Vec::new();
    let mut total_wall_s = 0.0;
    let mut vram_mb = Vec::new();
    let mut vram_res_mb = Vec::new();
    let mut rss_mb = Vec::new();
    let mut b1_p50 = Vec::new();
    let mut b1_p95 = Vec::new();
    let mut eeg_h_per_min = Vec::new();
    let mut gpus = BTreeSet::new();

    #[derive(Default)]
    struct BucketAcc {
        label: &'static str,
        min_ch: usize,
        max_ch: usize,
        channels: Vec<usize>,
        vram_mb: Vec<f64>,
        lat_batched: Vec<f64>,
        b1_p50: Vec<f64>,
        b1_p95: Vec<f64>,
        eeg_h_per_min: Vec<f64>,
    }
    let mut scaling_buckets: BTreeMap<usize, BucketAcc> = BTreeMap::new();

    for obs in trials {
        total_wall_s += obs.wall_seconds.max(0.0);
        let p = &obs.profile;
        if p.has_telemetry() {
            n_profiled_trials += 1;
        }
        if let Some(n) = p.param_count_total {
            params_m.push(n as f64 / 1_000_000.0);
        }
        if let Some(n) = p.param_count_trainable {
            trainable_m.push(n as f64 / 1_000_000.0);
        }
        if let Some(mb) = p.model_disk_mb {
            disk_mb.push(mb);
        }
        if let Some(v) = p.peak_vram_mb {
            vram_mb.push(v);
        }
        if let Some(v) = p.peak_vram_reserved_mb {
            vram_res_mb.push(v);
        }
        if let Some(v) = p.peak_rss_mb {
            rss_mb.push(v);
        }
        if let Some(v) = p.infer_latency_ms_batch1_p50 {
            b1_p50.push(v);
        }
        if let Some(v) = p.infer_latency_ms_batch1_p95 {
            b1_p95.push(v);
        }
        if let Some(v) = p.throughput_eeg_hours_per_gpu_min {
            eeg_h_per_min.push(v);
        }
        if let Some(g) = &p.gpu_name {
            gpus.insert(g.clone());
        }

        let has_scaling_metric = p.peak_vram_mb.is_some()
            || p.latency_ms_per_window.is_some()
            || p.infer_latency_ms_batch1_p50.is_some()
            || p.infer_latency_ms_batch1_p95.is_some()
            || p.throughput_eeg_hours_per_gpu_min.is_some();
        if has_scaling_metric && let Some(ch) = obs.effective_channels {
            let (order, label, min_ch, max_ch) = channel_bucket_spec(ch);
            let acc = scaling_buckets.entry(order).or_insert_with(|| BucketAcc {
                label,
                min_ch,
                max_ch,
                ..BucketAcc::default()
            });
            acc.channels.push(ch);
            if let Some(v) = p.peak_vram_mb {
                acc.vram_mb.push(v);
            }
            if let Some(v) = p.latency_ms_per_window {
                acc.lat_batched.push(v);
            }
            if let Some(v) = p.infer_latency_ms_batch1_p50 {
                acc.b1_p50.push(v);
            }
            if let Some(v) = p.infer_latency_ms_batch1_p95 {
                acc.b1_p95.push(v);
            }
            if let Some(v) = p.throughput_eeg_hours_per_gpu_min {
                acc.eeg_h_per_min.push(v);
            }
        }
    }

    let channel_scaling = scaling_buckets
        .into_values()
        .map(|acc| {
            let n_trials = acc.channels.len();
            let min_channels = acc.channels.iter().copied().min().unwrap_or(acc.min_ch);
            let max_channels = acc.channels.iter().copied().max().unwrap_or(acc.max_ch);
            let mean_channels =
                acc.channels.iter().map(|&c| c as f64).sum::<f64>() / n_trials.max(1) as f64;
            ChannelScalingBucket {
                bucket: acc.label.to_owned(),
                min_channels,
                max_channels,
                mean_channels,
                n_trials,
                mean_peak_vram_mb: mean_opt(&acc.vram_mb),
                max_peak_vram_mb: max_opt(&acc.vram_mb),
                mean_latency_ms_per_window: mean_opt(&acc.lat_batched),
                median_latency_ms_batch1_p50: percentile_opt(&acc.b1_p50, 50.0),
                p95_latency_ms_batch1: percentile_opt(&acc.b1_p95, 95.0),
                mean_eeg_hours_per_gpu_min: mean_opt(&acc.eeg_h_per_min),
            }
        })
        .collect();

    ModelEfficiencyProfile {
        n_profiled_trials,
        param_count_m: percentile_opt(&params_m, 50.0),
        trainable_params_m: percentile_opt(&trainable_m, 50.0),
        model_disk_mb: percentile_opt(&disk_mb, 50.0),
        total_bench_wall_hours: total_wall_s / 3600.0,
        mean_peak_vram_mb: mean_opt(&vram_mb),
        max_peak_vram_mb: max_opt(&vram_mb),
        max_peak_vram_reserved_mb: max_opt(&vram_res_mb),
        max_peak_rss_mb: max_opt(&rss_mb),
        median_latency_ms_batch1_p50: percentile_opt(&b1_p50, 50.0),
        p95_latency_ms_batch1: percentile_opt(&b1_p95, 95.0),
        mean_eeg_hours_per_gpu_min: mean_opt(&eeg_h_per_min),
        gpu_names: gpus.into_iter().collect(),
        channel_scaling,
    }
}

fn merge_overlap(a: Overlap, b: Overlap) -> Overlap {
    // Conservative merge: Known > PartialTueg > Unknown > NoneKnown.
    use Overlap::*;
    match (a, b) {
        (Known, _) | (_, Known) => Known,
        (PartialTueg, _) | (_, PartialTueg) => PartialTueg,
        (Unknown, _) | (_, Unknown) => Unknown,
        (NoneKnown, NoneKnown) => NoneKnown,
    }
}

fn overlap_badge(o: Overlap) -> &'static str {
    match o {
        Overlap::NoneKnown => "clean",
        Overlap::Known => "KNOWN*",
        Overlap::PartialTueg => "PARTIAL-TUEG*",
        Overlap::Unknown => "unknown",
    }
}

/// Aggregate one or more plan directories and write `leaderboard.md`, `leaderboard.tex`, and `scores.json`.
pub fn generate(run_dirs: &[PathBuf], strict: bool, out_dir: &Path) -> Result<LeaderboardOutput> {
    ensure!(!run_dirs.is_empty(), "provide at least one --runs plan directory");

    let mut bucket: BTreeMap<(String, Adaptation, String), BenchmarkBucket> = BTreeMap::new();

    let mut trials_loaded = 0usize;
    let mut trials_missing = 0usize;
    let mut plans_scanned = 0usize;

    for dir in run_dirs {
        let plan_dir = dir.canonicalize()?;
        let plan = plan::load(&plan_dir)?;
        plans_scanned += 1;
        for trial in &plan.trials {
            let run_dir = plan_dir.join("runs").join(&trial.id);
            let Some(res_path) = runner::completed_result_path(&run_dir) else {
                trials_missing += 1;
                continue;
            };
            let completed = runner::read_completed(&res_path, trial)?;
            trials_loaded += 1;
            let (metric_name, val) = primary_metric_value(&trial.spec.benchmark, &completed.scores);
            let profile = completed.extract_profile();
            let wall_seconds = profile
                .wall_time_s
                .filter(|&v| v.is_finite() && v >= 0.0)
                .unwrap_or(completed.wall_seconds);
            let effective_channels = profile
                .n_channels
                .or_else(|| find_benchmark(&trial.spec.benchmark).map(|b| b.channels));

            let key = (
                trial.spec.model.clone(),
                trial.spec.adaptation,
                trial.spec.benchmark.clone(),
            );
            let entry = bucket.entry(key).or_insert_with(|| BenchmarkBucket {
                overlap: trial.spec.pretraining_overlap,
                metric_name,
                trials: Vec::new(),
            });
            entry.overlap = merge_overlap(entry.overlap, trial.spec.pretraining_overlap);
            entry.trials.push(TrialObservation {
                fold: trial.spec.fold,
                seed: trial.spec.seed,
                score: val,
                wall_seconds,
                profile,
                effective_channels,
            });
        }
    }

    ensure!(
        !strict || trials_missing == 0,
        "strict leaderboard check failed: {trials_missing} trial(s) incomplete"
    );
    ensure!(trials_loaded > 0, "no completed trials found across provided runs");

    // Group into (model, adaptation) rows and keep references to raw observations for efficiency profiling.
    type TrialKey = (String, u32, u32);
    type TrackModelScores = BTreeMap<(String, String), BTreeMap<TrialKey, f64>>;

    let mut grouped: BTreeMap<(String, Adaptation), Vec<BenchmarkAggregate>> = BTreeMap::new();
    let mut grouped_obs: BTreeMap<(String, Adaptation), Vec<&TrialObservation>> = BTreeMap::new();
    let mut pair_scores: TrackModelScores = BTreeMap::new();

    for ((model, adaptation, bench), bench_bucket) in &bucket {
        let all_vals: Vec<f64> = bench_bucket.trials.iter().map(|t| t.score).collect();
        let (_, ci_low, ci_high) = bootstrap_ci(&all_vals, 2000, 0.05, 42);

        // Average seeds within each fold first so k-fold SD & 95% CI avoid pseudo-replication.
        let mut by_fold: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for t in &bench_bucket.trials {
            by_fold.entry(t.fold).or_default().push(t.score);
        }
        let fold_means: Vec<f64> = by_fold
            .values()
            .map(|scores| scores.iter().sum::<f64>() / scores.len() as f64)
            .collect();
        let (mean, std, ci95_low, ci95_high) = kfold_ci95(&fold_means);

        let spec = find_benchmark(bench);
        let field = spec
            .as_ref()
            .map_or("Other", |s| s.field.display_name())
            .to_owned();
        let (dummy, ref_base) = spec
            .as_ref()
            .map_or((0.5, 0.75), |s| (s.dummy_baseline, s.riemannian_baseline));
        let fold_skills: Vec<f64> = fold_means
            .iter()
            .map(|&m| normalized_skill_score(m, dummy, ref_base))
            .collect();
        let (skill_score, skill_std, skill_ci95_low, skill_ci95_high) = kfold_ci95(&fold_skills);

        let adapt_str = runner::enum_label(adaptation)?;
        let pmap = pair_scores
            .entry((adapt_str, model.clone()))
            .or_default();
        for t in &bench_bucket.trials {
            pmap.insert((bench.clone(), t.fold, t.seed), t.score);
        }

        let bench_vram: Vec<f64> = bench_bucket
            .trials
            .iter()
            .filter_map(|t| t.profile.peak_vram_mb)
            .collect();
        let bench_b1: Vec<f64> = bench_bucket
            .trials
            .iter()
            .filter_map(|t| t.profile.infer_latency_ms_batch1_p50)
            .collect();
        let bench_wall: Vec<f64> = bench_bucket.trials.iter().map(|t| t.wall_seconds).collect();
        let bench_ch = bench_bucket
            .trials
            .iter()
            .find_map(|t| t.profile.n_channels);

        grouped_obs
            .entry((model.clone(), *adaptation))
            .or_default()
            .extend(bench_bucket.trials.iter());

        grouped
            .entry((model.clone(), *adaptation))
            .or_default()
            .push(BenchmarkAggregate {
                benchmark: bench.clone(),
                field,
                primary_metric: bench_bucket.metric_name.clone(),
                n_trials: all_vals.len(),
                n_folds: fold_means.len(),
                mean,
                std,
                ci_low,
                ci_high,
                ci95_low,
                ci95_high,
                skill_score,
                skill_std,
                skill_ci95_low,
                skill_ci95_high,
                overlap: bench_bucket.overlap,
                n_channels: bench_ch,
                mean_wall_seconds: mean_opt(&bench_wall),
                mean_peak_vram_mb: mean_opt(&bench_vram),
                median_latency_ms_batch1_p50: percentile_opt(&bench_b1, 50.0),
            });
    }

    let mut rows = Vec::new();
    for ((model, adaptation), benchmarks) in grouped {
        let adapt_str = runner::enum_label(&adaptation)?;
        let overall_stats: Vec<(f64, f64, usize)> = benchmarks
            .iter()
            .map(|b| (b.mean, b.std, b.n_folds))
            .collect();
        let (overall_mean, overall_std, overall_ci95_low, overall_ci95_high) =
            macro_kfold_ci95(&overall_stats);

        let overall_skill_stats: Vec<(f64, f64, usize)> = benchmarks
            .iter()
            .map(|b| (b.skill_score, b.skill_std, b.n_folds))
            .collect();
        let (overall_skill, overall_skill_std, overall_skill_ci95_low, overall_skill_ci95_high) =
            macro_kfold_ci95(&overall_skill_stats);

        let clean: Vec<&BenchmarkAggregate> = benchmarks
            .iter()
            .filter(|b| b.overlap.is_clean())
            .collect();
        let n_contaminated = benchmarks
            .iter()
            .filter(|b| b.overlap.is_contaminated())
            .count();

        let (
            clean_core_mean,
            clean_core_std,
            clean_core_ci95_low,
            clean_core_ci95_high,
            clean_core_skill,
            clean_core_skill_std,
            clean_core_skill_ci95_low,
            clean_core_skill_ci95_high,
        ) = if !clean.is_empty() {
            let cc_stats: Vec<(f64, f64, usize)> = clean
                .iter()
                .map(|b| (b.mean, b.std, b.n_folds))
                .collect();
            let (cm, csd, clo, chi) = macro_kfold_ci95(&cc_stats);
            let cc_skill_stats: Vec<(f64, f64, usize)> = clean
                .iter()
                .map(|b| (b.skill_score, b.skill_std, b.n_folds))
                .collect();
            let (sm, ssd, slo, shi) = macro_kfold_ci95(&cc_skill_stats);
            (
                Some(cm),
                Some(csd),
                Some(clo),
                Some(chi),
                Some(sm),
                Some(ssd),
                Some(slo),
                Some(shi),
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };

        let mut by_field: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for b in &benchmarks {
            by_field.entry(b.field.clone()).or_default().push(b.mean);
        }
        let field_scores = by_field
            .into_iter()
            .map(|(k, v)| (k, v.iter().sum::<f64>() / v.len() as f64))
            .collect();

        let obs_slice = grouped_obs
            .get(&(model.clone(), adaptation))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let profile = aggregate_efficiency_profile(obs_slice);

        rows.push(ModelTrackRow {
            model,
            adaptation: adapt_str,
            n_benchmarks: benchmarks.len(),
            n_clean_benchmarks: clean.len(),
            n_contaminated_benchmarks: n_contaminated,
            overall_mean,
            overall_std,
            overall_ci95_low,
            overall_ci95_high,
            overall_skill,
            overall_skill_std,
            overall_skill_ci95_low,
            overall_skill_ci95_high,
            clean_core_mean,
            clean_core_std,
            clean_core_ci95_low,
            clean_core_ci95_high,
            clean_core_skill,
            clean_core_skill_std,
            clean_core_skill_ci95_low,
            clean_core_skill_ci95_high,
            field_scores,
            profile,
            benchmarks,
        });
    }

    // Sort descending by Clean-Core Skill (if available), then Overall Skill, then Overall Mean.
    rows.sort_by(|a, b| {
        let ka = a.clean_core_skill.unwrap_or(a.overall_skill);
        let kb = b.clean_core_skill.unwrap_or(b.overall_skill);
        kb.total_cmp(&ka)
            .then_with(|| b.overall_mean.total_cmp(&a.overall_mean))
    });

    // Compute pairwise significance tests within each adaptation track vs top-ranked model.
    let mut significance = Vec::new();
    let adaptations: BTreeSet<String> = rows.iter().map(|r| r.adaptation.clone()).collect();
    for adapt in adaptations {
        let track_models: Vec<&ModelTrackRow> =
            rows.iter().filter(|r| r.adaptation == adapt).collect();
        if track_models.len() < 2 {
            continue;
        }
        let top = track_models[0];
        let Some(top_map) = pair_scores.get(&(adapt.clone(), top.model.clone())) else {
            continue;
        };
        for other in &track_models[1..] {
            let Some(other_map) = pair_scores.get(&(adapt.clone(), other.model.clone())) else {
                continue;
            };
            let mut a_vals = Vec::new();
            let mut b_vals = Vec::new();
            for (k, &va) in top_map {
                if let Some(&vb) = other_map.get(k) {
                    a_vals.push(va);
                    b_vals.push(vb);
                }
            }
            if a_vals.is_empty() {
                continue;
            }
            let deltas: Vec<f64> = a_vals
                .iter()
                .zip(b_vals.iter())
                .map(|(x, y)| x - y)
                .collect();
            let (mean_delta, ci_lo, ci_hi) = bootstrap_ci(&deltas, 2000, 0.05, 1337);
            let wp = wilcoxon_signed_rank_p(&a_vals, &b_vals);
            let pp = paired_permutation_p(&a_vals, &b_vals, 5000, 1337);
            significance.push(SignificanceRow {
                adaptation: adapt.clone(),
                reference_model: top.model.clone(),
                challenger_model: other.model.clone(),
                n_shared_pairs: a_vals.len(),
                mean_delta,
                delta_ci_low: ci_lo,
                delta_ci_high: ci_hi,
                wilcoxon_p: wp,
                permutation_p: pp,
            });
        }
    }

    let summary = LeaderboardOutput {
        schema: plan::SCHEMA,
        plans_scanned,
        trials_loaded,
        trials_missing,
        rows,
        significance,
    };

    fs::create_dir_all(out_dir)?;
    plan::write_json(File::create(out_dir.join("scores.json"))?, &summary)?;
    fs::write(out_dir.join("leaderboard.md"), render_markdown(&summary))?;
    fs::write(out_dir.join("leaderboard.tex"), render_latex(&summary))?;
    Ok(summary)
}

fn fmt_ci(mean: f64, lo: f64, hi: f64) -> String {
    format!("{mean:.4} [{lo:.4}, {hi:.4}]")
}

fn fmt_opt_ci(mean: Option<f64>, lo: Option<f64>, hi: Option<f64>, dash: &str) -> String {
    match (mean, lo, hi) {
        (Some(m), Some(l), Some(h)) => format!("{m:.4} [{l:.4}, {h:.4}]"),
        (Some(m), _, _) => format!("{m:.4}"),
        _ => dash.to_owned(),
    }
}

fn fmt_bench_time(hours: f64) -> String {
    if !hours.is_finite() || hours < 0.0 {
        return "0.0 s".to_owned();
    }
    if hours >= 1.0 {
        format!("{hours:.2} h")
    } else if hours * 60.0 >= 1.0 {
        format!("{:.1} m", hours * 60.0)
    } else {
        format!("{:.1} s", hours * 3600.0)
    }
}

fn fmt_params(total_m: Option<f64>, trainable_m: Option<f64>, dash: &str) -> String {
    match (total_m, trainable_m) {
        (Some(t), Some(tr)) => format!("{t:.2}M ({tr:.2}M)"),
        (Some(t), None) => format!("{t:.2}M"),
        _ => dash.to_owned(),
    }
}

fn fmt_pair_opt(a: Option<f64>, b: Option<f64>, decimals: usize, unit: &str, dash: &str) -> String {
    match (a, b) {
        (Some(x), Some(y)) => format!("{x:.decimals$} / {y:.decimals$}{unit}"),
        (Some(x), None) | (None, Some(x)) => format!("{x:.decimals$}{unit}"),
        (None, None) => dash.to_owned(),
    }
}

fn render_markdown(out: &LeaderboardOutput) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# PigMark v1.0 Verified Leaderboard\n");
    let _ = writeln!(
        md,
        "- Plans scanned: **{}** | Completed trials: **{}** | Incomplete: **{}**\n",
        out.plans_scanned, out.trials_loaded, out.trials_missing
    );
    let _ = writeln!(md, "## Overall & Clean-Core Summary (95% CI)\n");
    let _ = writeln!(
        md,
        "| Rank | Model | Track | Tasks (Clean / Contam) | Overall Score [95% CI] | Overall Skill | Clean-Core Score [95% CI] | Clean-Core Skill |"
    );
    let _ = writeln!(md, "| :-: | :--- | :--- | :-: | :-: | :-: | :-: | :-: |");
    for (i, r) in out.rows.iter().enumerate() {
        let ov_score = fmt_ci(r.overall_mean, r.overall_ci95_low, r.overall_ci95_high);
        let cc_score = fmt_opt_ci(
            r.clean_core_mean,
            r.clean_core_ci95_low,
            r.clean_core_ci95_high,
            "—",
        );
        let cc_skill = r
            .clean_core_skill
            .map_or_else(|| "—".into(), |v| format!("{v:.3}"));
        let _ = writeln!(
            md,
            "| {} | `{}` | `{}` | {} ({} / {}) | {} | {:.3} | {} | {} |",
            i + 1,
            r.model,
            r.adaptation,
            r.n_benchmarks,
            r.n_clean_benchmarks,
            r.n_contaminated_benchmarks,
            ov_score,
            r.overall_skill,
            cc_score,
            cc_skill
        );
    }

    let _ = writeln!(md, "\n## Efficiency & Pareto Profile\n");
    let _ = writeln!(
        md,
        "| Model | Track | Clean-Core [95% CI] | All-Task [95% CI] | Params (Trainable) | Total Bench Time | Peak VRAM (Mean / Max) | Peak RSS | Batch-1 Latency (p50 / p95) | EEG-h/min |"
    );
    let _ = writeln!(
        md,
        "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"
    );
    for r in &out.rows {
        let p = &r.profile;
        let cc = fmt_opt_ci(
            r.clean_core_mean,
            r.clean_core_ci95_low,
            r.clean_core_ci95_high,
            "—",
        );
        let ov = fmt_ci(r.overall_mean, r.overall_ci95_low, r.overall_ci95_high);
        let params = fmt_params(p.param_count_m, p.trainable_params_m, "—");
        let wall = fmt_bench_time(p.total_bench_wall_hours);
        let vram = fmt_pair_opt(p.mean_peak_vram_mb, p.max_peak_vram_mb, 0, " MB", "—");
        let rss = p
            .max_peak_rss_mb
            .map_or_else(|| "—".into(), |v| format!("{v:.0} MB"));
        let b1 = fmt_pair_opt(
            p.median_latency_ms_batch1_p50,
            p.p95_latency_ms_batch1,
            2,
            " ms",
            "—",
        );
        let tput = p
            .mean_eeg_hours_per_gpu_min
            .map_or_else(|| "—".into(), |v| format!("{v:.1}"));
        let _ = writeln!(
            md,
            "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} | {} |",
            r.model, r.adaptation, cc, ov, params, wall, vram, rss, b1, tput
        );
    }

    let has_scaling = out
        .rows
        .iter()
        .any(|r| !r.profile.channel_scaling.is_empty());
    if has_scaling {
        let _ = writeln!(md, "\n### Channel-Count Scaling\n");
        let _ = writeln!(
            md,
            "| Model | Track | Channels | Mean Ch | Trials | Peak VRAM (Mean / Max) | Batch-1 p50 / p95 | EEG-h/min |"
        );
        let _ = writeln!(md, "| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |");
        for r in &out.rows {
            for b in &r.profile.channel_scaling {
                let vram = fmt_pair_opt(b.mean_peak_vram_mb, b.max_peak_vram_mb, 0, " MB", "—");
                let b1 = fmt_pair_opt(
                    b.median_latency_ms_batch1_p50,
                    b.p95_latency_ms_batch1,
                    2,
                    " ms",
                    "—",
                );
                let tput = b
                    .mean_eeg_hours_per_gpu_min
                    .map_or_else(|| "—".into(), |v| format!("{v:.1}"));
                let _ = writeln!(
                    md,
                    "| `{}` | `{}` | `{}` | {:.1} | {} | {} | {} | {} |",
                    r.model,
                    r.adaptation,
                    b.bucket,
                    b.mean_channels,
                    b.n_trials,
                    vram,
                    b1,
                    tput
                );
            }
        }
    }

    let _ = writeln!(md, "\n## Field Sub-Scores\n");
    let fields = [
        Field::ClinicalIcu.display_name(),
        Field::SleepVigilance.display_name(),
        Field::BciNeurotech.display_name(),
        Field::CognitiveBiomarkers.display_name(),
    ];
    let _ = writeln!(
        md,
        "| Model | Track | {} | {} | {} | {} |",
        fields[0], fields[1], fields[2], fields[3]
    );
    let _ = writeln!(md, "| :--- | :--- | :-: | :-: | :-: | :-: |");
    for r in &out.rows {
        let vals: Vec<String> = fields
            .iter()
            .map(|&f| {
                r.field_scores
                    .get(f)
                    .map_or_else(|| "—".into(), |v| format!("{v:.4}"))
            })
            .collect();
        let _ = writeln!(
            md,
            "| `{}` | `{}` | {} | {} | {} | {} |",
            r.model, r.adaptation, vals[0], vals[1], vals[2], vals[3]
        );
    }

    let _ = writeln!(
        md,
        "\n## Per-Benchmark Breakdown (k-Fold Mean ± Std [95% CI] & Overlap)\n"
    );
    let _ = writeln!(
        md,
        "| Model | Track | Benchmark | Metric | Folds | Mean ± Std | 95% CI | Skill | Overlap |"
    );
    let _ = writeln!(
        md,
        "| :--- | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: |"
    );
    for r in &out.rows {
        for b in &r.benchmarks {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{}` | `{}` | {} | {:.4} ± {:.4} | [{:.4}, {:.4}] | {:.3} | {} |",
                r.model,
                r.adaptation,
                b.benchmark,
                b.primary_metric,
                b.n_folds,
                b.mean,
                b.std,
                b.ci95_low,
                b.ci95_high,
                b.skill_score,
                overlap_badge(b.overlap)
            );
        }
    }

    if !out.significance.is_empty() {
        let _ = writeln!(md, "\n## Paired Statistical Significance (vs. Track Leader)\n");
        let _ = writeln!(
            md,
            "| Track | Leader | Challenger | Shared Pairs | Delta (95% CI) | Wilcoxon p | Permutation p |"
        );
        let _ = writeln!(md, "| :--- | :--- | :--- | :-: | :-: | :-: | :-: |");
        for s in &out.significance {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | `{}` | {} | {:+.4} [{:+.4}, {:+.4}] | {:.4e} | {:.4e} |",
                s.adaptation,
                s.reference_model,
                s.challenger_model,
                s.n_shared_pairs,
                s.mean_delta,
                s.delta_ci_low,
                s.delta_ci_high,
                s.wilcoxon_p,
                s.permutation_p
            );
        }
    }
    md
}

fn tex_escape(s: &str) -> String {
    s.replace('\\', "\\textbackslash{}")
        .replace('&', "\\&")
        .replace('%', "\\%")
        .replace('#', "\\#")
        .replace('_', "\\_")
}

fn render_latex(out: &LeaderboardOutput) -> String {
    let mut tex = String::new();
    tex.push_str("% Auto-generated by PigMark v1.0\n");
    tex.push_str("\\begin{table}[t]\n");
    tex.push_str("\\centering\n");
    tex.push_str("\\caption{PigMark v1.0 Benchmark Leaderboard (Overall \\& Overlap-Controlled Clean-Core, 95\\% CI).}\n");
    tex.push_str("\\begin{tabular}{llcccc}\n");
    tex.push_str("\\toprule\n");
    tex.push_str("Model & Track & Overall [95\\% CI] & Overall Skill & Clean-Core [95\\% CI] & Clean Skill \\\\\n");
    tex.push_str("\\midrule\n");
    for r in &out.rows {
        let ov = fmt_ci(r.overall_mean, r.overall_ci95_low, r.overall_ci95_high);
        let cc = fmt_opt_ci(
            r.clean_core_mean,
            r.clean_core_ci95_low,
            r.clean_core_ci95_high,
            "--",
        );
        let ccs = r
            .clean_core_skill
            .map_or_else(|| "--".into(), |v| format!("{v:.3}"));
        let _ = writeln!(
            tex,
            "{} & {} & {} & {:.3} & {} & {} \\\\",
            tex_escape(&r.model),
            tex_escape(&r.adaptation),
            ov,
            r.overall_skill,
            cc,
            ccs
        );
    }
    tex.push_str("\\bottomrule\n");
    tex.push_str("\\end{tabular}\n");
    tex.push_str("\\end{table}\n\n");

    tex.push_str("\\begin{table*}[t]\n");
    tex.push_str("\\centering\n");
    tex.push_str("\\caption{PigMark v1.0 Efficiency \\& Pareto Profile (Parameters, Wall Time, Peak VRAM, Batch-1 Streaming Latency, Throughput, and 95\\% CIs).}\n");
    tex.push_str("\\begin{tabular}{llccccccc}\n");
    tex.push_str("\\toprule\n");
    tex.push_str("Model & Track & Clean-Core [95\\% CI] & All-Task [95\\% CI] & Params (M) & Bench Time & Peak VRAM (MB) & B1 Lat. p50/p95 (ms) & EEG-h/min \\\\\n");
    tex.push_str("\\midrule\n");
    for r in &out.rows {
        let p = &r.profile;
        let cc = fmt_opt_ci(
            r.clean_core_mean,
            r.clean_core_ci95_low,
            r.clean_core_ci95_high,
            "--",
        );
        let ov = fmt_ci(r.overall_mean, r.overall_ci95_low, r.overall_ci95_high);
        let params = fmt_params(p.param_count_m, p.trainable_params_m, "--");
        let wall = fmt_bench_time(p.total_bench_wall_hours);
        let vram = fmt_pair_opt(p.mean_peak_vram_mb, p.max_peak_vram_mb, 0, "", "--");
        let b1 = fmt_pair_opt(
            p.median_latency_ms_batch1_p50,
            p.p95_latency_ms_batch1,
            2,
            "",
            "--",
        );
        let tput = p
            .mean_eeg_hours_per_gpu_min
            .map_or_else(|| "--".into(), |v| format!("{v:.1}"));
        let _ = writeln!(
            tex,
            "{} & {} & {} & {} & {} & {} & {} & {} & {} \\\\",
            tex_escape(&r.model),
            tex_escape(&r.adaptation),
            cc,
            ov,
            params,
            wall,
            vram,
            b1,
            tput
        );
    }
    tex.push_str("\\bottomrule\n");
    tex.push_str("\\end{tabular}\n");
    tex.push_str("\\end{table*}\n");
    tex
}
