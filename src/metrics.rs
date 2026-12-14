//! Pure-Rust evaluation metrics and nonparametric statistical testing engine.
//!
//! Supports:
//! - Binary: `auroc`, `auprc`, `balanced_accuracy`, `f1_macro`, `kappa`, `brier_score`
//! - Multiclass: `balanced_accuracy`, `accuracy`, `f1_macro`, `kappa`, `macro_auroc_ovr`, `kl_votes`
//! - Regression: `r2`, `mae`, `rmse`
//! - Continuous streaming seizure: event-level Any-Overlap Sensitivity @ `FA/24h` (`sens_at_fa24h`)
//! - Statistics: paired Wilcoxon signed-rank `p`, exact/MC paired permutation `p`, bootstrap 95% CI,
//!   and baseline-normalized skill score.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ClassificationMetrics {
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
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct RegressionMetrics {
    pub r2: f64,
    pub mae: f64,
    pub rmse: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreamingWindow {
    pub recording_id: String,
    pub start_sec: f64,
    pub duration_sec: f64,
    pub score: f64,
    pub is_event: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct EventMetrics {
    pub sens_at_fa24h: f64,
    pub achieved_fa24h: f64,
    pub target_fa24h: f64,
    pub threshold: f64,
    pub total_events: usize,
    pub total_hours: f64,
}

/// Exact tie-averaged binary ROC AUC (Mann-Whitney U formulation).
pub fn binary_auroc(y_true: &[usize], scores: &[f64]) -> Option<f64> {
    if y_true.len() != scores.len() || y_true.is_empty() {
        return None;
    }
    let n_pos = y_true.iter().filter(|&&y| y == 1).count();
    let n_neg = y_true.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }
    let mut pairs: Vec<(f64, usize)> = scores
        .iter()
        .zip(y_true.iter())
        .map(|(&s, &y)| (s, y))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut rank_sum_pos = 0.0;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-15 {
            j += 1;
        }
        // 1-based average rank for ties in [i, j)
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for &(_, y) in &pairs[i..j] {
            if y == 1 {
                rank_sum_pos += avg_rank;
            }
        }
        i = j;
    }
    let u = rank_sum_pos - (n_pos as f64) * ((n_pos + 1) as f64) * 0.5;
    Some((u / ((n_pos as f64) * (n_neg as f64))).clamp(0.0, 1.0))
}

/// Exact Average Precision (AUPRC) over descending score thresholds (tie-grouped).
pub fn binary_auprc(y_true: &[usize], scores: &[f64]) -> Option<f64> {
    if y_true.len() != scores.len() || y_true.is_empty() {
        return None;
    }
    let total_pos = y_true.iter().filter(|&&y| y == 1).count();
    if total_pos == 0 {
        return None;
    }
    let mut pairs: Vec<(f64, usize)> = scores
        .iter()
        .zip(y_true.iter())
        .map(|(&s, &y)| (s, y))
        .collect();
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut prev_recall = 0.0;
    let mut ap = 0.0;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i + 1;
        while j < pairs.len() && (pairs[j].0 - pairs[i].0).abs() <= 1e-15 {
            j += 1;
        }
        for &(_, y) in &pairs[i..j] {
            if y == 1 {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        let recall = tp as f64 / total_pos as f64;
        let precision = tp as f64 / (tp + fp) as f64;
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
        i = j;
    }
    Some(ap.clamp(0.0, 1.0))
}

/// Binary Brier score (mean squared probability error).
pub fn binary_brier(y_true: &[usize], probs_pos: &[f64]) -> Option<f64> {
    if y_true.len() != probs_pos.len() || y_true.is_empty() {
        return None;
    }
    let sum: f64 = y_true
        .iter()
        .zip(probs_pos.iter())
        .map(|(&y, &p)| {
            let diff = p - (if y == 1 { 1.0 } else { 0.0 });
            diff * diff
        })
        .sum();
    Some(sum / y_true.len() as f64)
}

/// Macro one-vs-rest AUROC across all classes present in `y_true`.
pub fn macro_auroc_ovr(y_true: &[usize], probs: &[Vec<f64>], n_classes: usize) -> Option<f64> {
    if y_true.len() != probs.len() || y_true.is_empty() || n_classes < 2 {
        return None;
    }
    let mut sum = 0.0;
    let mut count = 0usize;
    for c in 0..n_classes {
        let bin_y: Vec<usize> = y_true.iter().map(|&y| usize::from(y == c)).collect();
        let bin_p: Vec<f64> = probs
            .iter()
            .map(|row| row.get(c).copied().unwrap_or(0.0))
            .collect();
        if let Some(auc) = binary_auroc(&bin_y, &bin_p) {
            sum += auc;
            count += 1;
        }
    }
    if count > 0 {
        Some(sum / count as f64)
    } else {
        None
    }
}

/// Mean KL divergence `KL(target_votes || pred_probs)` for soft expert label tasks (e.g. HMS-6).
pub fn kl_divergence_votes(targets: &[Vec<f64>], probs: &[Vec<f64>]) -> Option<f64> {
    if targets.len() != probs.len() || targets.is_empty() {
        return None;
    }
    let eps = 1e-12;
    let mut total = 0.0;
    for (q, p) in targets.iter().zip(probs.iter()) {
        if q.len() != p.len() || q.is_empty() {
            return None;
        }
        let q_sum: f64 = q.iter().sum();
        let p_sum: f64 = p.iter().sum();
        let q_norm = if q_sum > eps { q_sum } else { 1.0 };
        let p_norm = if p_sum > eps { p_sum } else { 1.0 };
        let mut kl = 0.0;
        for (&qi, &pi) in q.iter().zip(p.iter()) {
            let qv = (qi / q_norm).max(0.0);
            if qv > eps {
                let pv = (pi / p_norm).clamp(eps, 1.0);
                kl += qv * (qv / pv).ln();
            }
        }
        total += kl.max(0.0);
    }
    Some(total / targets.len() as f64)
}

/// Compute complete classification metrics from labels, predicted classes, and optional probabilities/soft votes.
pub fn score_classification(
    y_true: &[usize],
    y_pred: &[usize],
    n_classes: usize,
    probs: Option<&[Vec<f64>]>,
    soft_targets: Option<&[Vec<f64>]>,
) -> Result<ClassificationMetrics> {
    ensure!(
        !y_true.is_empty() && y_true.len() == y_pred.len(),
        "prediction count mismatch"
    );
    ensure!(n_classes >= 2, "classification requires at least 2 classes");
    let mut matrix = vec![vec![0u64; n_classes]; n_classes];
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        ensure!(yt < n_classes && yp < n_classes, "class index out of range");
        matrix[yt][yp] += 1;
    }

    let count = y_true.len() as f64;
    let mut balanced_accuracy = 0.0;
    let mut f1 = 0.0;
    let mut chance = 0.0;
    let mut correct = 0.0;
    for c in 0..n_classes {
        let actual = matrix[c].iter().sum::<u64>() as f64;
        let predicted = matrix.iter().map(|row| row[c]).sum::<u64>() as f64;
        let tp = matrix[c][c] as f64;
        ensure!(actual > 0.0, "test split lacks class {c}");
        balanced_accuracy += tp / actual;
        f1 += if actual + predicted > 0.0 {
            2.0 * tp / (actual + predicted)
        } else {
            0.0
        };
        chance += (actual / count) * (predicted / count);
        correct += tp;
    }
    let accuracy = correct / count;
    let kappa = if (1.0 - chance).abs() > 1e-12 {
        (accuracy - chance) / (1.0 - chance)
    } else {
        0.0
    };

    let (auroc, auprc, brier_score, macro_ovr, kl_votes) = if let Some(p) = probs {
        ensure!(p.len() == y_true.len(), "probability row count mismatch");
        if n_classes == 2 {
            let p1: Vec<f64> = p.iter().map(|row| row.get(1).copied().unwrap_or(0.0)).collect();
            (
                binary_auroc(y_true, &p1),
                binary_auprc(y_true, &p1),
                binary_brier(y_true, &p1),
                None,
                soft_targets.and_then(|st| kl_divergence_votes(st, p)),
            )
        } else {
            (
                None,
                None,
                None,
                macro_auroc_ovr(y_true, p, n_classes),
                soft_targets.and_then(|st| kl_divergence_votes(st, p)),
            )
        }
    } else {
        (None, None, None, None, None)
    };

    Ok(ClassificationMetrics {
        balanced_accuracy: balanced_accuracy / n_classes as f64,
        f1_macro: f1 / n_classes as f64,
        kappa,
        accuracy,
        confusion_matrix: matrix,
        auroc,
        auprc,
        brier_score,
        macro_auroc_ovr: macro_ovr,
        kl_votes,
    })
}

/// Compute `R^2`, `MAE`, and `RMSE` for continuous regression tasks (e.g. HBN Brain Age / RT).
pub fn score_regression(y_true: &[f64], y_pred: &[f64]) -> Result<RegressionMetrics> {
    ensure!(
        !y_true.is_empty() && y_true.len() == y_pred.len(),
        "regression target/prediction length mismatch"
    );
    let n = y_true.len() as f64;
    let mean = y_true.iter().sum::<f64>() / n;
    let mut ss_res = 0.0;
    let mut ss_tot = 0.0;
    let mut abs_err = 0.0;
    for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
        ensure!(yt.is_finite() && yp.is_finite(), "non-finite regression value");
        let e = yt - yp;
        ss_res += e * e;
        let d = yt - mean;
        ss_tot += d * d;
        abs_err += e.abs();
    }
    let r2 = if ss_tot > 1e-12 {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    };
    Ok(RegressionMetrics {
        r2,
        mae: abs_err / n,
        rmse: (ss_res / n).sqrt(),
    })
}

fn merge_intervals(mut intervals: Vec<(f64, f64)>, gap_sec: f64) -> Vec<(f64, f64)> {
    if intervals.is_empty() {
        return intervals;
    }
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged = Vec::with_capacity(intervals.len());
    let mut cur = intervals[0];
    for (s, e) in intervals.into_iter().skip(1) {
        if s <= cur.1 + gap_sec {
            cur.1 = cur.1.max(e);
        } else {
            merged.push(cur);
            cur = (s, e);
        }
    }
    merged.push(cur);
    merged
}

fn overlaps(a: (f64, f64), b: (f64, f64)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

fn subtract_intervals(interval: (f64, f64), masks: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut pieces = vec![interval];
    for &(ms, me) in masks {
        let mut next = Vec::new();
        for (ps, pe) in pieces {
            if me <= ps || ms >= pe {
                next.push((ps, pe));
            } else {
                if ps < ms {
                    next.push((ps, ms));
                }
                if pe > me {
                    next.push((me, pe));
                }
            }
        }
        pieces = next;
    }
    pieces
}

/// Compute clinical event-level Any-Overlap Sensitivity at fixed False Alarms per 24 Hours (`FA/24h`).
///
/// Prevents the degenerate "single giant alarm covering 24h" loophole by counting uncovered
/// background portions of any predicted event outside a +/-60 s collar around true events.
pub fn score_event_sens_at_fa24h(
    windows: &[StreamingWindow],
    target_fa24h: f64,
    merge_gap_sec: f64,
) -> Result<EventMetrics> {
    ensure!(!windows.is_empty(), "streaming windows must be nonempty");
    ensure!(target_fa24h >= 0.0, "target_fa24h must be non-negative");

    let mut by_rec: BTreeMap<&str, Vec<&StreamingWindow>> = BTreeMap::new();
    for w in windows {
        by_rec.entry(w.recording_id.as_str()).or_default().push(w);
    }

    let mut gt_by_rec: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    let mut collared_gt_by_rec: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    let mut total_sec = 0.0;
    let mut total_events = 0usize;
    let mut thresholds = Vec::with_capacity(windows.len() + 2);
    thresholds.push(f64::INFINITY);

    for (rec_id, rec_wins) in &mut by_rec {
        rec_wins.sort_by(|a, b| a.start_sec.total_cmp(&b.start_sec));
        let mut gt_raw = Vec::new();
        let mut rec_span = Vec::new();
        for w in rec_wins.iter() {
            let end = w.start_sec + w.duration_sec;
            rec_span.push((w.start_sec, end));
            if w.is_event {
                gt_raw.push((w.start_sec, end));
            }
            thresholds.push(w.score);
        }
        let merged_span = merge_intervals(rec_span, 0.0);
        total_sec += merged_span.iter().map(|(s, e)| (e - s).max(0.0)).sum::<f64>();
        let gt_events = merge_intervals(gt_raw, 1e-6);
        let collar = 60.0;
        let collared = merge_intervals(
            gt_events
                .iter()
                .map(|&(s, e)| ((s - collar).max(0.0), e + collar))
                .collect(),
            0.0,
        );
        total_events += gt_events.len();
        gt_by_rec.insert(*rec_id, gt_events);
        collared_gt_by_rec.insert(*rec_id, collared);
    }

    let total_hours = (total_sec / 3600.0).max(1e-9);
    thresholds.sort_by(|a, b| b.total_cmp(a));
    thresholds.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 || (a.is_infinite() && b.is_infinite()));

    let mut best_sens = 0.0;
    let mut best_fa = 0.0;
    let mut best_thr = f64::INFINITY;

    for &thr in &thresholds {
        let mut detected_gt = 0usize;
        let mut false_alarms = 0usize;
        for (rec_id, rec_wins) in &by_rec {
            let pred_raw: Vec<(f64, f64)> = rec_wins
                .iter()
                .filter(|w| w.score >= thr)
                .map(|w| (w.start_sec, w.start_sec + w.duration_sec))
                .collect();
            let pred_events = merge_intervals(pred_raw, merge_gap_sec);
            let gt_events = &gt_by_rec[rec_id];
            let collared_gt = &collared_gt_by_rec[rec_id];

            for gt in gt_events {
                if pred_events.iter().any(|p| overlaps(*gt, *p)) {
                    detected_gt += 1;
                }
            }
            for p in &pred_events {
                if !gt_events.iter().any(|gt| overlaps(*gt, *p)) {
                    let dur = (p.1 - p.0).max(1.0);
                    false_alarms += (dur / 60.0).ceil().max(1.0) as usize;
                } else {
                    // Penalize prolonged background spill beyond +/-60 s of any true event.
                    for spill in subtract_intervals(*p, collared_gt) {
                        let dur = spill.1 - spill.0;
                        if dur > 1e-6 {
                            false_alarms += (dur / 60.0).ceil().max(1.0) as usize;
                        }
                    }
                }
            }
        }
        let fa24h = (false_alarms as f64) * 24.0 / total_hours;
        let sens = if total_events > 0 {
            detected_gt as f64 / total_events as f64
        } else {
            0.0
        };
        if fa24h <= target_fa24h + 1e-12
            && (sens > best_sens + 1e-12
                || ((sens - best_sens).abs() <= 1e-12 && fa24h < best_fa))
        {
            best_sens = sens;
            best_fa = fa24h;
            best_thr = thr;
        }
    }

    Ok(EventMetrics {
        sens_at_fa24h: best_sens,
        achieved_fa24h: best_fa,
        target_fa24h,
        threshold: best_thr,
        total_events,
        total_hours,
    })
}

/// Baseline-normalized skill score (`0.0` = Dummy, `1.0` = Riemannian reference baseline).
pub fn normalized_skill_score(score: f64, dummy: f64, reference: f64) -> f64 {
    let denom = reference - dummy;
    if denom.abs() < 1e-9 {
        0.0
    } else {
        (score - dummy) / denom
    }
}

/// Deterministic SplitMix64 PRNG for reproducible bootstrap & permutation tests.
#[derive(Clone, Debug)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Complementary error function `erfc(x)` accurate to ~1.5e-7 (Abramowitz & Stegun 7.1.26).
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t
        * (-z * z
            - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587
                                        + t * (-0.82215223 + t * 0.17087277)))))))))
            .exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Two-sided paired Wilcoxon signed-rank `p`-value (exact enumeration for `n <= 16`, tie-corrected normal for `n > 16`).
pub fn wilcoxon_signed_rank_p(a: &[f64], b: &[f64]) -> f64 {
    let n_pair = a.len().min(b.len());
    let mut diffs: Vec<f64> = (0..n_pair)
        .map(|i| a[i] - b[i])
        .filter(|d| d.abs() > 1e-12)
        .collect();
    let n = diffs.len();
    if n == 0 {
        return 1.0;
    }
    diffs.sort_by(|x, y| x.abs().total_cmp(&y.abs()));

    // Compute tie-averaged ranks 1..=n.
    let mut ranks = vec![0.0; n];
    let mut tie_corr = 0.0;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (diffs[j].abs() - diffs[i].abs()).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        let t = (j - i) as f64;
        if t > 1.0 {
            tie_corr += t * (t * t - 1.0);
        }
        for rank in &mut ranks[i..j] {
            *rank = avg_rank;
        }
        i = j;
    }

    let w_plus: f64 = diffs
        .iter()
        .zip(ranks.iter())
        .filter(|(d, _)| **d > 0.0)
        .map(|(_, &r)| r)
        .sum();
    let total_rank = (n as f64) * ((n + 1) as f64) * 0.5;
    let w_stat = w_plus.min(total_rank - w_plus);

    if n <= 16 {
        // Exact distribution over all 2^n sign configurations.
        let total_masks = 1usize << n;
        let mut extreme = 0usize;
        for mask in 0..total_masks {
            let mut wp = 0.0;
            for (bit, &r) in ranks.iter().enumerate() {
                if (mask >> bit) & 1 == 1 {
                    wp += r;
                }
            }
            let wm = wp.min(total_rank - wp);
            if wm <= w_stat + 1e-12 {
                extreme += 1;
            }
        }
        return (extreme as f64 / total_masks as f64).clamp(0.0, 1.0);
    }

    let mean = total_rank * 0.5;
    let var = ((n as f64) * ((n + 1) as f64) * ((2 * n + 1) as f64) - tie_corr * 0.5) / 24.0;
    if var <= 1e-12 {
        return 1.0;
    }
    let z = ((w_plus - mean).abs() - 0.5).max(0.0) / var.sqrt();
    erfc_approx(z / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
}

/// Two-sided paired sign-flip permutation `p`-value (exact for `n <= 16`, Monte Carlo for `n > 16`).
pub fn paired_permutation_p(a: &[f64], b: &[f64], n_resamples: usize, seed: u64) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 1.0;
    }
    let diffs: Vec<f64> = (0..n).map(|i| a[i] - b[i]).collect();
    let obs = diffs.iter().sum::<f64>().abs();
    if obs <= 1e-15 {
        return 1.0;
    }

    if n <= 16 {
        let total = 1usize << n;
        let mut count = 0usize;
        for mask in 0..total {
            let mut sum = 0.0;
            for (i, &d) in diffs.iter().enumerate() {
                sum += if (mask >> i) & 1 == 1 { d } else { -d };
            }
            if sum.abs() >= obs - 1e-12 {
                count += 1;
            }
        }
        return (count as f64 / total as f64).clamp(0.0, 1.0);
    }

    let reps = n_resamples.max(1000);
    let mut rng = SplitMix64::new(seed);
    let mut extreme = 0usize;
    for _ in 0..reps {
        let mut sum = 0.0;
        for &d in &diffs {
            let sign = if rng.next_u64() & 1 == 1 { 1.0 } else { -1.0 };
            sum += sign * d;
        }
        if sum.abs() >= obs - 1e-12 {
            extreme += 1;
        }
    }
    ((extreme + 1) as f64 / (reps + 1) as f64).clamp(0.0, 1.0)
}

/// Deterministic percentile bootstrap confidence interval `(mean, low, high)` (e.g. `alpha = 0.05` -> 95% CI).
pub fn bootstrap_ci(values: &[f64], n_boot: usize, alpha: f64, seed: u64) -> (f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    if n == 1 {
        return (mean, mean, mean);
    }
    let reps = n_boot.max(200);
    let mut rng = SplitMix64::new(seed);
    let mut means = Vec::with_capacity(reps);
    for _ in 0..reps {
        let mut acc = 0.0;
        for _ in 0..n {
            acc += values[rng.next_usize(n)];
        }
        means.push(acc / n as f64);
    }
    means.sort_by(|a, b| a.total_cmp(b));
    let lo_idx = ((alpha * 0.5) * (reps as f64)).floor().clamp(0.0, (reps - 1) as f64) as usize;
    let hi_idx = ((1.0 - alpha * 0.5) * (reps as f64))
        .ceil()
        .clamp(0.0, (reps - 1) as f64) as usize;
    (mean, means[lo_idx], means[hi_idx])
}

/// Two-sided 95% Student-t critical value `t_{0.975, df}` (exact table for `df <= 30`,
/// `1/df` interpolation for fractional Welch-Satterthwaite `df`, and 3-term Cornish-Fisher for `df > 30`).
pub fn student_t_crit_95(df: f64) -> f64 {
    const TABLE: [f64; 30] = [
        12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004,
        2.262157, 2.228139, 2.200985, 2.178813, 2.160369, 2.144787, 2.131450, 2.119905,
        2.109816, 2.100922, 2.093024, 2.085963, 2.079614, 2.073873, 2.068658, 2.063899,
        2.059539, 2.055529, 2.051831, 2.048407, 2.045230, 2.042272,
    ];
    if !df.is_finite() || df <= 1.0 {
        return TABLE[0];
    }
    if df <= 30.0 {
        let lo = df.floor() as usize;
        let hi = df.ceil() as usize;
        if lo == hi {
            return TABLE[lo - 1];
        }
        // Student-t quantiles are nearly linear in 1/df.
        let inv_lo = 1.0 / lo as f64;
        let inv_hi = 1.0 / hi as f64;
        let inv_df = 1.0 / df;
        let w = (inv_lo - inv_df) / (inv_lo - inv_hi);
        return TABLE[lo - 1] * (1.0 - w) + TABLE[hi - 1] * w;
    }
    let z = 1.959_963_984_540_054;
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    z + (z3 + z) / (4.0 * df)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * df * df)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * df * df * df)
}

/// Exact k-fold Student-t 95% confidence interval returning `(mean, std, ci95_low, ci95_high)`.
pub fn kfold_ci95(values: &[f64]) -> (f64, f64, f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (mean, 0.0, mean, mean);
    }
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1) as f64;
    let std = var.sqrt();
    let se = std / (n as f64).sqrt();
    let half = student_t_crit_95((n - 1) as f64) * se;
    (mean, std, mean - half, mean + half)
}

/// Macro-average k-fold mean, propagated fold SD, and Welch-Satterthwaite 95% CI across benchmarks.
///
/// Each element in `bench_stats` is `(benchmark_mean, benchmark_fold_std, n_folds)`.
/// Invariant to arbitrary fold numbering across independent datasets, and reduces identically
/// to [`kfold_ci95`] when `bench_stats.len() == 1`.
pub fn macro_kfold_ci95(bench_stats: &[(f64, f64, usize)]) -> (f64, f64, f64, f64) {
    if bench_stats.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let b = bench_stats.len() as f64;
    let macro_mean = bench_stats.iter().map(|&(m, _, _)| m).sum::<f64>() / b;
    let any_multi_fold = bench_stats.iter().any(|&(_, _, k)| k >= 2);
    if !any_multi_fold {
        let means: Vec<f64> = bench_stats.iter().map(|&(m, _, _)| m).collect();
        return kfold_ci95(&means);
    }

    let mut sum_var_mean = 0.0;
    let mut sum_var_fold = 0.0;
    let mut ws_den = 0.0;
    for &(_, sd, k) in bench_stats {
        if k >= 2 && sd.is_finite() {
            let v_fold = sd * sd;
            let v_mean = v_fold / k as f64;
            sum_var_fold += v_fold;
            sum_var_mean += v_mean;
            ws_den += (v_mean * v_mean) / (k - 1) as f64;
        }
    }

    let macro_std = sum_var_fold.sqrt() / b;
    let se = sum_var_mean.sqrt() / b;
    if ws_den <= 1e-30 || se <= 1e-15 {
        return (macro_mean, macro_std, macro_mean, macro_mean);
    }
    let df_eff = (sum_var_mean * sum_var_mean) / ws_den;
    let half = student_t_crit_95(df_eff) * se;
    (macro_mean, macro_std, macro_mean - half, macro_mean + half)
}
