//! Pure-Rust Track 1 (`frozen_linear`) convex L-BFGS / Ridge probes and
//! Track 4 (`deploy_stream`) strictly causal online Bayesian-shrunk `EA/AdaBN` (`n0=15`),
//! recording-level `EA`, and `k`-shot linear calibration.

use crate::metrics::{ClassificationMetrics, RegressionMetrics, score_classification, score_regression};
use crate::npy::read_npy_f32;
use crate::plan::{self, Dataset, Partition, SCHEMA};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

/// Standardizer fit strictly on training samples only.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Standardizer {
    pub mean: Vec<f64>,
    pub scale: Vec<f64>,
}

impl Standardizer {
    pub fn fit(rows: &[Vec<f64>]) -> Self {
        let d = rows.first().map_or(0, Vec::len);
        let n = rows.len().max(1) as f64;
        let mut mean = vec![0.0; d];
        for r in rows {
            for j in 0..d {
                mean[j] += r[j];
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut var = vec![0.0; d];
        for r in rows {
            for j in 0..d {
                let diff = r[j] - mean[j];
                var[j] += diff * diff;
            }
        }
        let scale = var
            .into_iter()
            .map(|v| (v / n).sqrt().max(1e-6))
            .collect();
        Self { mean, scale }
    }

    pub fn transform_row(&self, row: &[f64]) -> Vec<f64> {
        row.iter()
            .enumerate()
            .map(|(j, &v)| (v - self.mean[j]) / self.scale[j])
            .collect()
    }

    pub fn transform(&self, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
        rows.iter().map(|r| self.transform_row(r)).collect()
    }
}

/// Fitted L2-regularized multinomial/binary linear classifier.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearModel {
    pub n_classes: usize,
    pub dim: usize,
    /// Flattened `[n_classes][dim]` weights.
    pub weights: Vec<f64>,
    /// Length `n_classes` intercepts.
    pub bias: Vec<f64>,
    pub c_reg: f64,
    pub standardizer: Standardizer,
}

impl LinearModel {
    pub fn predict_proba(&self, rows: &[Vec<f64>]) -> Vec<Vec<f64>> {
        rows.iter()
            .map(|r| {
                let x = self.standardizer.transform_row(r);
                let mut logits = vec![0.0; self.n_classes];
                let mut max_l = f64::NEG_INFINITY;
                for c in 0..self.n_classes {
                    let mut s = self.bias[c];
                    let w_off = c * self.dim;
                    for j in 0..self.dim {
                        s += self.weights[w_off + j] * x[j];
                    }
                    logits[c] = s;
                    max_l = max_l.max(s);
                }
                let mut sum_exp = 0.0;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                for l in &mut logits {
                    *l /= sum_exp.max(1e-30);
                }
                logits
            })
            .collect()
    }

    pub fn predict_classes(&self, rows: &[Vec<f64>]) -> Vec<usize> {
        self.predict_proba(rows)
            .into_iter()
            .map(|p| {
                p.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(idx, _)| idx)
            })
            .collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Exact two-loop L-BFGS minimizer for smooth convex objectives with Armijo backtracking.
fn lbfgs_minimize<F>(
    mut theta: Vec<f64>,
    mut eval: F,
    max_iter: usize,
    grad_tol: f64,
) -> (Vec<f64>, f64)
where
    F: FnMut(&[f64], &mut [f64]) -> f64,
{
    let n = theta.len();
    let m = 10usize;
    let mut grad = vec![0.0; n];
    let mut f_val = eval(&theta, &mut grad);

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m);

    let mut next_theta = vec![0.0; n];
    let mut next_grad = vec![0.0; n];

    for _ in 0..max_iter {
        let g_inf = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf < grad_tol {
            break;
        }

        // Compute search direction d = -H_k * g via L-BFGS two-loop recursion.
        let mut q = grad.clone();
        let k = s_hist.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            alpha[i] = a;
            for j in 0..n {
                q[j] -= a * y_hist[i][j];
            }
        }
        let gamma = if k > 0 {
            let sy = dot(&s_hist[k - 1], &y_hist[k - 1]);
            let yy = dot(&y_hist[k - 1], &y_hist[k - 1]);
            if yy > 1e-20 { (sy / yy).clamp(1e-6, 1e6) } else { 1.0 }
        } else {
            let g_norm = dot(&grad, &grad).sqrt();
            if g_norm > 1.0 { 1.0 / g_norm } else { 1.0 }
        };
        let mut r: Vec<f64> = q.into_iter().map(|v| gamma * v).collect();
        for i in 0..k {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            let coeff = alpha[i] - beta;
            for j in 0..n {
                r[j] += coeff * s_hist[i][j];
            }
        }
        let mut dir: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let mut dg = dot(&dir, &grad);
        if dg >= 0.0 || !dg.is_finite() {
            // Reset to steepest descent if numerical drift broke descent property.
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            for j in 0..n {
                dir[j] = -grad[j];
            }
            dg = dot(&dir, &grad);
        }

        // Armijo backtracking line search.
        let mut step = 1.0;
        let c1 = 1e-4;
        let mut accepted = false;
        let mut next_f = f_val;
        for _ in 0..30 {
            for j in 0..n {
                next_theta[j] = theta[j] + step * dir[j];
            }
            next_f = eval(&next_theta, &mut next_grad);
            if next_f.is_finite() && next_f <= f_val + c1 * step * dg {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }

        let s: Vec<f64> = (0..n).map(|j| next_theta[j] - theta[j]).collect();
        let y: Vec<f64> = (0..n).map(|j| next_grad[j] - grad[j]).collect();
        let sy = dot(&s, &y);
        if sy > 1e-14 {
            if s_hist.len() == m {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
        }

        let rel_imp = (f_val - next_f).abs() / f_val.abs().max(1.0);
        theta.copy_from_slice(&next_theta);
        grad.copy_from_slice(&next_grad);
        f_val = next_f;
        if rel_imp < 1e-12 {
            break;
        }
    }

    (theta, f_val)
}

/// Fit L2-regularized multinomial logistic regression via exact pure-Rust L-BFGS.
pub fn fit_logistic_lbfgs(
    x_train: &[Vec<f64>],
    y_train: &[usize],
    n_classes: usize,
    c_reg: f64,
    balanced_weights: bool,
    prior_theta: Option<&[f64]>,
) -> Result<LinearModel> {
    ensure!(
        !x_train.is_empty() && x_train.len() == y_train.len(),
        "empty or mismatched training matrix"
    );
    ensure!(n_classes >= 2, "logistic regression requires >= 2 classes");
    ensure!(c_reg > 0.0 && c_reg.is_finite(), "C must be positive finite");

    let std = Standardizer::fit(x_train);
    let x_std = std.transform(x_train);
    let n = x_std.len();
    let d = x_std[0].len();

    let mut class_counts = vec![0usize; n_classes];
    for &y in y_train {
        ensure!(y < n_classes, "label {y} out of range");
        class_counts[y] += 1;
    }
    let sample_weights: Vec<f64> = if balanced_weights {
        y_train
            .iter()
            .map(|&y| {
                let cnt = class_counts[y].max(1) as f64;
                (n as f64) / ((n_classes as f64) * cnt)
            })
            .collect()
    } else {
        vec![1.0; n]
    };
    let weight_sum: f64 = sample_weights.iter().sum::<f64>().max(1.0);
    let inv_cn = 1.0 / (c_reg * weight_sum);

    let param_len = n_classes * (d + 1);
    let init = match prior_theta {
        Some(p) if p.len() == param_len => p.to_vec(),
        _ => vec![0.0; param_len],
    };
    let prior_ref = prior_theta.filter(|p| p.len() == param_len);

    let (opt, _) = lbfgs_minimize(
        init,
        |theta, grad| {
            grad.fill(0.0);
            let mut loss = 0.0;
            let mut logits = vec![0.0; n_classes];
            for (i, x) in x_std.iter().enumerate() {
                let sw = sample_weights[i] / weight_sum;
                let mut max_l = f64::NEG_INFINITY;
                for c in 0..n_classes {
                    let w_off = c * d;
                    let mut s = theta[n_classes * d + c];
                    for j in 0..d {
                        s += theta[w_off + j] * x[j];
                    }
                    logits[c] = s;
                    max_l = max_l.max(s);
                }
                let mut sum_exp = 0.0;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                let yi = y_train[i];
                let p_y = (logits[yi] / sum_exp).max(1e-30);
                loss -= sw * p_y.ln();

                for c in 0..n_classes {
                    let diff = sw * (logits[c] / sum_exp - if c == yi { 1.0 } else { 0.0 });
                    let w_off = c * d;
                    for j in 0..d {
                        grad[w_off + j] += diff * x[j];
                    }
                    grad[n_classes * d + c] += diff;
                }
            }
            // L2 regularization on weights (or on delta from prior during k-shot calibration).
            if let Some(p0) = prior_ref {
                for idx in 0..param_len {
                    let delta = theta[idx] - p0[idx];
                    loss += 0.5 * inv_cn * delta * delta;
                    grad[idx] += inv_cn * delta;
                }
            } else {
                for idx in 0..n_classes * d {
                    let w = theta[idx];
                    loss += 0.5 * inv_cn * w * w;
                    grad[idx] += inv_cn * w;
                }
            }
            loss
        },
        200,
        1e-6,
    );

    Ok(LinearModel {
        n_classes,
        dim: d,
        weights: opt[..n_classes * d].to_vec(),
        bias: opt[n_classes * d..].to_vec(),
        c_reg,
        standardizer: std,
    })
}

/// Strictly `TRAIN`-only subject-disjoint OOF `C`-grid selection (zero `VAL` / `TEST` peeking).
pub fn fit_logistic_train_oof(
    x_train: &[Vec<f64>],
    y_train: &[usize],
    train_subjects: &[String],
    n_classes: usize,
    c_grid: &[f64],
    balanced_weights: bool,
) -> Result<(LinearModel, f64, f64)> {
    ensure!(!c_grid.is_empty(), "C grid must be nonempty");
    ensure!(
        x_train.len() == y_train.len() && y_train.len() == train_subjects.len(),
        "train inputs length mismatch"
    );

    let unique_subjs: Vec<&str> = train_subjects
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let k_inner = unique_subjs.len().clamp(1, 5);

    if k_inner < 2 || c_grid.len() == 1 {
        let best_c = c_grid[0];
        let model = fit_logistic_lbfgs(x_train, y_train, n_classes, best_c, balanced_weights, None)?;
        return Ok((model, best_c, f64::NAN));
    }

    // Deterministic subject-disjoint inner folds (never touches VAL or TEST).
    let subj_fold: BTreeMap<&str, usize> = unique_subjs
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i % k_inner))
        .collect();

    let mut best_c = c_grid[0];
    let mut best_oof = f64::NEG_INFINITY;

    for &c in c_grid {
        let mut oof_true = Vec::with_capacity(y_train.len());
        let mut oof_pred = Vec::with_capacity(y_train.len());
        let mut oof_prob = Vec::with_capacity(y_train.len());

        for fold in 0..k_inner {
            let mut tr_x = Vec::new();
            let mut tr_y = Vec::new();
            let mut va_x = Vec::new();
            let mut va_y = Vec::new();
            for i in 0..x_train.len() {
                if subj_fold[train_subjects[i].as_str()] == fold {
                    va_x.push(x_train[i].clone());
                    va_y.push(y_train[i]);
                } else {
                    tr_x.push(x_train[i].clone());
                    tr_y.push(y_train[i]);
                }
            }
            if tr_x.is_empty() || va_x.is_empty() {
                continue;
            }
            let classes_present: BTreeSet<usize> = tr_y.iter().copied().collect();
            if classes_present.len() < 2 {
                continue;
            }
            let model = fit_logistic_lbfgs(&tr_x, &tr_y, n_classes, c, balanced_weights, None)?;
            let probs = model.predict_proba(&va_x);
            let preds: Vec<usize> = probs
                .iter()
                .map(|p| {
                    p.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(0, |(idx, _)| idx)
                })
                .collect();
            oof_true.extend(va_y);
            oof_pred.extend(preds);
            oof_prob.extend(probs);
        }

        if let Ok(m) = score_classification(&oof_true, &oof_pred, n_classes, Some(&oof_prob), None) {
            let criterion = if n_classes == 2 {
                m.auroc.unwrap_or(m.balanced_accuracy)
            } else {
                m.balanced_accuracy
            };
            if criterion > best_oof {
                best_oof = criterion;
                best_c = c;
            }
        }
    }

    let final_model =
        fit_logistic_lbfgs(x_train, y_train, n_classes, best_c, balanced_weights, None)?;
    Ok((final_model, best_c, best_oof))
}

/// Pure-Rust Cholesky solver for SPD matrix `A x = b` (`A` flattened row-major `[n * n]`).
fn solve_spd_cholesky(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                ensure!(sum > 1e-15, "matrix not positive definite in Cholesky");
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Ok(x)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RidgeModel {
    pub weights: Vec<f64>,
    pub bias: f64,
    pub alpha: f64,
    pub standardizer: Standardizer,
}

impl RidgeModel {
    pub fn predict(&self, rows: &[Vec<f64>]) -> Vec<f64> {
        rows.iter()
            .map(|r| {
                let x = self.standardizer.transform_row(r);
                self.bias + dot(&self.weights, &x)
            })
            .collect()
    }
}

/// Closed-form L2 Ridge Regression solver (primal when `D <= N`, dual kernel when `D > N`).
pub fn fit_ridge(x_train: &[Vec<f64>], y_train: &[f64], alpha: f64) -> Result<RidgeModel> {
    ensure!(
        !x_train.is_empty() && x_train.len() == y_train.len(),
        "empty or mismatched ridge training data"
    );
    ensure!(alpha > 0.0 && alpha.is_finite(), "ridge alpha must be positive");
    let std = Standardizer::fit(x_train);
    let x_std = std.transform(x_train);
    let n = x_std.len();
    let d = x_std[0].len();
    let y_mean = y_train.iter().sum::<f64>() / n as f64;
    let yc: Vec<f64> = y_train.iter().map(|&y| y - y_mean).collect();

    let weights = if d <= n {
        let mut xtx = vec![0.0; d * d];
        let mut xty = vec![0.0; d];
        for (i, x) in x_std.iter().enumerate() {
            for r in 0..d {
                xty[r] += x[r] * yc[i];
                for c in 0..=r {
                    xtx[r * d + c] += x[r] * x[c];
                }
            }
        }
        for r in 0..d {
            for c in 0..r {
                xtx[c * d + r] = xtx[r * d + c];
            }
            xtx[r * d + r] += alpha;
        }
        solve_spd_cholesky(&xtx, &xty, d)?
    } else {
        // Woodbury dual: w = X^T (X X^T + alpha I)^-1 y_c
        let mut k_mat = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = dot(&x_std[i], &x_std[j]);
                k_mat[i * n + j] = v;
                k_mat[j * n + i] = v;
            }
            k_mat[i * n + i] += alpha;
        }
        let dual = solve_spd_cholesky(&k_mat, &yc, n)?;
        let mut w = vec![0.0; d];
        for (i, x) in x_std.iter().enumerate() {
            for j in 0..d {
                w[j] += x[j] * dual[i];
            }
        }
        w
    };

    Ok(RidgeModel {
        weights,
        bias: y_mean,
        alpha,
        standardizer: std,
    })
}

/// Strictly `TRAIN`-only subject-disjoint OOF `alpha`-grid selection for Ridge Regression.
pub fn fit_ridge_train_oof(
    x_train: &[Vec<f64>],
    y_train: &[f64],
    train_subjects: &[String],
    alpha_grid: &[f64],
) -> Result<(RidgeModel, f64, RegressionMetrics)> {
    ensure!(!alpha_grid.is_empty(), "alpha grid must be nonempty");
    let unique_subjs: Vec<&str> = train_subjects
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let k_inner = unique_subjs.len().clamp(1, 5);
    if k_inner < 2 || alpha_grid.len() == 1 {
        let model = fit_ridge(x_train, y_train, alpha_grid[0])?;
        let preds = model.predict(x_train);
        let m = score_regression(y_train, &preds)?;
        return Ok((model, alpha_grid[0], m));
    }
    let subj_fold: BTreeMap<&str, usize> = unique_subjs
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i % k_inner))
        .collect();

    let mut best_alpha = alpha_grid[0];
    let mut best_r2 = f64::NEG_INFINITY;
    let mut best_metrics = RegressionMetrics::default();

    for &alpha in alpha_grid {
        let mut oof_y = Vec::with_capacity(y_train.len());
        let mut oof_p = Vec::with_capacity(y_train.len());
        for fold in 0..k_inner {
            let mut tr_x = Vec::new();
            let mut tr_y = Vec::new();
            let mut va_x = Vec::new();
            let mut va_y = Vec::new();
            for i in 0..x_train.len() {
                if subj_fold[train_subjects[i].as_str()] == fold {
                    va_x.push(x_train[i].clone());
                    va_y.push(y_train[i]);
                } else {
                    tr_x.push(x_train[i].clone());
                    tr_y.push(y_train[i]);
                }
            }
            if tr_x.is_empty() || va_x.is_empty() {
                continue;
            }
            let model = fit_ridge(&tr_x, &tr_y, alpha)?;
            oof_p.extend(model.predict(&va_x));
            oof_y.extend(va_y);
        }
        let m = score_regression(&oof_y, &oof_p)?;
        if m.r2 > best_r2 {
            best_r2 = m.r2;
            best_alpha = alpha;
            best_metrics = m;
        }
    }
    let model = fit_ridge(x_train, y_train, best_alpha)?;
    Ok((model, best_alpha, best_metrics))
}

// ============================================================================
// Track 4: Strictly Causal Online Bayesian-Shrunk EA/AdaBN + Recording EA + k-Shot
// ============================================================================

/// Cyclic Jacobi eigendecomposition for real symmetric matrix `a` (`n x n` row-major).
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `k` of `V` is eigenvector `k`.
pub fn jacobi_symmetric_eigen(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if n <= 1 {
        let vals = if n == 1 { vec![a[0]] } else { vec![] };
        return (vals, v);
    }

    for _sweep in 0..60 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off < 1e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let vals = (0..n).map(|i| a[i * n + i]).collect();
    (vals, v)
}

/// Compute SPD inverse matrix square root `R^{-1/2}` with trace-scaled ridge shrinkage for stability.
pub fn spd_inv_sqrt(cov: &[f64], n: usize, eps: f64) -> Vec<f64> {
    let trace: f64 = (0..n).map(|i| cov[i * n + i]).sum();
    let floor = (trace / (n.max(1) as f64) * 1e-5).max(eps);
    let mut reg = cov.to_vec();
    for i in 0..n {
        reg[i * n + i] += floor;
    }
    let (eigvals, vecs) = jacobi_symmetric_eigen(reg, n);
    let inv_sqrt_vals: Vec<f64> = eigvals
        .into_iter()
        .map(|lam| 1.0 / lam.max(eps).sqrt())
        .collect();
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..n {
                s += vecs[i * n + k] * inv_sqrt_vals[k] * vecs[j * n + k];
            }
            out[i * n + j] = s;
            out[j * n + i] = s;
        }
    }
    out
}

/// Compute `[C x C]` spatial sample covariance `X X^T / T` for a `[C][T]` EEG epoch.
pub fn epoch_covariance(epoch: &[Vec<f32>]) -> Vec<f64> {
    let c = epoch.len();
    let t = epoch.first().map_or(1, Vec::len).max(1) as f64;
    let mut cov = vec![0.0; c * c];
    for i in 0..c {
        for j in 0..=i {
            let mut s = 0.0;
            for k in 0..epoch[i].len() {
                s += (epoch[i][k] as f64) * (epoch[j][k] as f64);
            }
            cov[i * c + j] = s / t;
            cov[j * c + i] = s / t;
        }
    }
    cov
}

fn matmul_epoch(mat: &[f64], epoch: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let c = epoch.len();
    let t = epoch.first().map_or(0, Vec::len);
    let mut out = vec![vec![0.0f32; t]; c];
    for i in 0..c {
        for k in 0..t {
            let mut s = 0.0;
            for j in 0..c {
                s += mat[i * c + j] * (epoch[j][k] as f64);
            }
            out[i][k] = s as f32;
        }
    }
    out
}

/// Strictly causal online Bayesian-shrunk Euclidean Alignment (`n0 = 15.0` default).
///
/// Guarantees **exact 0.0 causality leakage**: output window `t` depends ONLY on
/// `(prior_cov, windows[0..=t])` and NEVER on any window `s > t`.
pub fn causal_online_ea(
    windows: &[Vec<Vec<f32>>],
    prior_cov: Option<&[f64]>,
    n0: f64,
) -> Vec<Vec<Vec<f32>>> {
    if windows.is_empty() {
        return Vec::new();
    }
    let c = windows[0].len();
    let n0 = n0.max(0.0);
    let mut sum_cov = vec![0.0; c * c];
    let mut prior_buf: Option<Vec<f64>> = prior_cov.map(|p| p.to_vec());
    let mut aligned = Vec::with_capacity(windows.len());

    for (t, win) in windows.iter().enumerate() {
        let cov_t = epoch_covariance(win);
        if prior_buf.is_none() {
            // Isotropic trace-matched prior initialized strictly from window 0 (causal!).
            let tr = (0..c).map(|i| cov_t[i * c + i]).sum::<f64>() / (c.max(1) as f64);
            let mut p = vec![0.0; c * c];
            for i in 0..c {
                p[i * c + i] = tr.max(1e-6);
            }
            prior_buf = Some(p);
        }
        for idx in 0..c * c {
            sum_cov[idx] += cov_t[idx];
        }
        let denom = n0 + (t + 1) as f64;
        let prior = prior_buf.as_ref().unwrap();
        let mut shrunk = vec![0.0; c * c];
        for idx in 0..c * c {
            shrunk[idx] = (n0 * prior[idx] + sum_cov[idx]) / denom;
        }
        let inv_sqrt = spd_inv_sqrt(&shrunk, c, 1e-6);
        aligned.push(matmul_epoch(&inv_sqrt, win));
    }
    aligned
}

/// Recording-level (offline whole-recording) Euclidean Alignment (`bar_R^{-1/2} X_t`).
pub fn recording_level_ea(
    windows: &[Vec<Vec<f32>>],
    prior_cov: Option<&[f64]>,
    n0: f64,
) -> Vec<Vec<Vec<f32>>> {
    if windows.is_empty() {
        return Vec::new();
    }
    let c = windows[0].len();
    let mut sum_cov = vec![0.0; c * c];
    for win in windows {
        let cov_t = epoch_covariance(win);
        for idx in 0..c * c {
            sum_cov[idx] += cov_t[idx];
        }
    }
    let n = windows.len() as f64;
    let avg_cov: Vec<f64> = if let Some(prior) = prior_cov {
        let denom = n0.max(0.0) + n;
        (0..c * c)
            .map(|i| (n0.max(0.0) * prior[i] + sum_cov[i]) / denom)
            .collect()
    } else {
        sum_cov.into_iter().map(|v| v / n).collect()
    };
    let inv_sqrt = spd_inv_sqrt(&avg_cov, c, 1e-6);
    windows.iter().map(|w| matmul_epoch(&inv_sqrt, w)).collect()
}

/// Strictly causal online Bayesian-shrunk `AdaBN` for embedding streams (`n0 = 15.0` default).
///
/// Output embedding `t` depends strictly on `(source_mean, source_var, features[0..=t])`
/// with **exact 0.0 future leakage**.
pub fn causal_online_adabn(
    features: &[Vec<f64>],
    source_mean: &[f64],
    source_var: &[f64],
    n0: f64,
) -> Vec<Vec<f64>> {
    if features.is_empty() {
        return Vec::new();
    }
    let d = features[0].len();
    let n0 = n0.max(1e-6);
    let mut sum_x = vec![0.0; d];
    let mut sum_x2 = vec![0.0; d];
    let mut out = Vec::with_capacity(features.len());

    for (t, row) in features.iter().enumerate() {
        let denom = n0 + (t + 1) as f64;
        let mut norm_row = Vec::with_capacity(d);
        for j in 0..d {
            let v = row[j];
            sum_x[j] += v;
            sum_x2[j] += v * v;
            let m0 = source_mean.get(j).copied().unwrap_or(0.0);
            let v0 = source_var.get(j).copied().unwrap_or(1.0).max(1e-6);
            let mu_t = (n0 * m0 + sum_x[j]) / denom;
            let ex2_t = (n0 * (v0 + m0 * m0) + sum_x2[j]) / denom;
            let std_t = (ex2_t - mu_t * mu_t).max(1e-6).sqrt();
            norm_row.push((v - mu_t) / std_t);
        }
        out.push(norm_row);
    }
    out
}

/// `k`-shot linear calibration anchored toward a pretrained source linear head via prior L2 shrinkage.
pub fn calibrate_k_shot(
    source_model: &LinearModel,
    cal_x: &[Vec<f64>],
    cal_y: &[usize],
    c_cal: f64,
) -> Result<LinearModel> {
    if cal_x.is_empty() {
        return Ok(source_model.clone());
    }
    ensure!(
        cal_x.len() == cal_y.len(),
        "calibration features and labels length mismatch"
    );
    let x_std = source_model.standardizer.transform(cal_x);
    let n_classes = source_model.n_classes;
    let d = source_model.dim;
    let mut prior = Vec::with_capacity(n_classes * (d + 1));
    prior.extend_from_slice(&source_model.weights);
    prior.extend_from_slice(&source_model.bias);

    // Re-use fit_logistic_lbfgs on already-standardized features anchored to source weights.
    let n = x_std.len();
    let inv_cn = 1.0 / (c_cal.max(1e-4) * (n as f64));
    let (opt, _) = lbfgs_minimize(
        prior.clone(),
        |theta, grad| {
            grad.fill(0.0);
            let mut loss = 0.0;
            let mut logits = vec![0.0; n_classes];
            for (i, x) in x_std.iter().enumerate() {
                let mut max_l = f64::NEG_INFINITY;
                for c in 0..n_classes {
                    let w_off = c * d;
                    let mut s = theta[n_classes * d + c];
                    for j in 0..d {
                        s += theta[w_off + j] * x[j];
                    }
                    logits[c] = s;
                    max_l = max_l.max(s);
                }
                let mut sum_exp = 0.0;
                for l in &mut logits {
                    *l = (*l - max_l).exp();
                    sum_exp += *l;
                }
                let yi = cal_y[i];
                loss -= (logits[yi] / sum_exp).max(1e-30).ln() / (n as f64);
                for c in 0..n_classes {
                    let diff =
                        (logits[c] / sum_exp - if c == yi { 1.0 } else { 0.0 }) / (n as f64);
                    let w_off = c * d;
                    for j in 0..d {
                        grad[w_off + j] += diff * x[j];
                    }
                    grad[n_classes * d + c] += diff;
                }
            }
            for idx in 0..theta.len() {
                let delta = theta[idx] - prior[idx];
                loss += 0.5 * inv_cn * delta * delta;
                grad[idx] += inv_cn * delta;
            }
            loss
        },
        150,
        1e-6,
    );

    Ok(LinearModel {
        n_classes,
        dim: d,
        weights: opt[..n_classes * d].to_vec(),
        bias: opt[n_classes * d..].to_vec(),
        c_reg: c_cal,
        standardizer: source_model.standardizer.clone(),
    })
}

/// Extract fast log-covariance + band-variance features directly from raw `[N, C, T]` signals
/// when running `pigmark probe` directly on a bundle without pre-extracted model embeddings.
pub fn extract_raw_logvar_features(
    windows: &[Vec<Vec<f32>>],
) -> Vec<Vec<f64>> {
    windows
        .iter()
        .map(|win| {
            let c = win.len();
            let cov = epoch_covariance(win);
            let mut feat = Vec::with_capacity(c * (c + 1) / 2);
            for i in 0..c {
                // Log channel variance on diagonal + normalized off-diagonals
                feat.push((cov[i * c + i].max(1e-8)).ln());
                let di = cov[i * c + i].max(1e-8).sqrt();
                for j in (i + 1)..c {
                    let dj = cov[j * c + j].max(1e-8).sqrt();
                    feat.push((cov[i * c + j] / (di * dj)).clamp(-1.0, 1.0));
                }
            }
            feat
        })
        .collect()
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ProbeOutput {
    pub schema: u32,
    pub mode: String,
    pub best_c: f64,
    pub train_oof_score: f64,
    pub n_train: usize,
    pub n_test: usize,
    pub scores: ClassificationMetrics,
}

/// Run Track 1 (`frozen_linear`) or Track 4 (`causal_ea_adabn` / `recording_ea`) probe on a bundle or embedding `.npy`.
#[allow(clippy::too_many_arguments)]
pub fn run_probe_cli(
    bundle_dir: &Path,
    embeddings_npy: Option<&Path>,
    partition_path: Option<&Path>,
    mode: &str,
    n0: f64,
    balanced: bool,
    k_shot: usize,
    out_json: Option<&Path>,
) -> Result<ProbeOutput> {
    let dataset: Dataset = plan::read_json(&bundle_dir.join("dataset.json"))?;
    let n_samples = dataset.samples.len();
    let n_classes = dataset.classes.len();

    let partition = if let Some(p) = partition_path {
        plan::read_json::<Partition>(p)?
    } else {
        // Default 80/20 subject-disjoint split when no partition file is passed.
        let subjects: Vec<String> = dataset
            .samples
            .iter()
            .map(|s| s.subject.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        ensure!(subjects.len() >= 2, "need at least 2 subjects for probing");
        let n_test_subj = (subjects.len() / 5).max(1);
        let test_subjs: BTreeSet<&str> = subjects[subjects.len() - n_test_subj..]
            .iter()
            .map(String::as_str)
            .collect();
        let mut train = Vec::new();
        let mut test = Vec::new();
        for (idx, s) in dataset.samples.iter().enumerate() {
            if test_subjs.contains(s.subject.as_str()) {
                test.push(idx);
            } else {
                train.push(idx);
            }
        }
        Partition {
            train,
            validation: Vec::new(),
            test,
        }
    };

    // Load either pre-extracted [N, D] embeddings or raw [N, C, T] signals (with optional EA).
    let features: Vec<Vec<f64>> = if let Some(emb_path) = embeddings_npy {
        let (shape, flat) = read_npy_f32(emb_path)?;
        ensure!(
            shape.len() == 2 && shape[0] == n_samples,
            "expected [N={n_samples}, D] embeddings, got shape {:?}",
            shape
        );
        let d = shape[1];
        (0..n_samples)
            .map(|i| flat[i * d..(i + 1) * d].iter().map(|&v| v as f64).collect())
            .collect()
    } else {
        let (shape, flat) = read_npy_f32(&bundle_dir.join("signals.npy"))?;
        ensure!(
            shape.len() == 3 && shape[0] == n_samples,
            "expected 3D [N, C, T] signals.npy"
        );
        let (c, t) = (shape[1], shape[2]);
        let mut windows: Vec<Vec<Vec<f32>>> = (0..n_samples)
            .map(|i| {
                let base = i * c * t;
                (0..c)
                    .map(|ch| flat[base + ch * t..base + (ch + 1) * t].to_vec())
                    .collect()
            })
            .collect();

        if mode == "causal_ea_adabn" || mode == "recording_ea" {
            // Compute training prior covariance strictly on TRAIN indices.
            let mut prior = vec![0.0; c * c];
            for &idx in &partition.train {
                let cov = epoch_covariance(&windows[idx]);
                for k in 0..c * c {
                    prior[k] += cov[k];
                }
            }
            let n_tr = partition.train.len().max(1) as f64;
            for v in &mut prior {
                *v /= n_tr;
            }
            // Group indices by subject while preserving temporal order.
            let mut by_subj: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for (idx, s) in dataset.samples.iter().enumerate() {
                by_subj.entry(s.subject.as_str()).or_default().push(idx);
            }
            for idxs in by_subj.values() {
                let subj_wins: Vec<Vec<Vec<f32>>> =
                    idxs.iter().map(|&i| windows[i].clone()).collect();
                let aligned = if mode == "causal_ea_adabn" {
                    causal_online_ea(&subj_wins, Some(&prior), n0)
                } else {
                    recording_level_ea(&subj_wins, Some(&prior), n0)
                };
                for (&orig_idx, w) in idxs.iter().zip(aligned) {
                    windows[orig_idx] = w;
                }
            }
        }
        extract_raw_logvar_features(&windows)
    };

    let x_train: Vec<Vec<f64>> = partition.train.iter().map(|&i| features[i].clone()).collect();
    let y_train: Vec<usize> = partition
        .train
        .iter()
        .map(|&i| dataset.samples[i].label)
        .collect();
    let subj_train: Vec<String> = partition
        .train
        .iter()
        .map(|&i| dataset.samples[i].subject.clone())
        .collect();

    let c_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0];
    let (mut model, best_c, train_oof) =
        fit_logistic_train_oof(&x_train, &y_train, &subj_train, n_classes, &c_grid, balanced)?;

    // Optional causal online AdaBN on test features when embeddings are supplied under causal_ea_adabn.
    let mut test_indices = partition.test.clone();
    let mut x_test: Vec<Vec<f64>> = test_indices.iter().map(|&i| features[i].clone()).collect();

    if mode == "causal_ea_adabn" && embeddings_npy.is_some() {
        let src_var: Vec<f64> = model
            .standardizer
            .scale
            .iter()
            .map(|&s| s * s)
            .collect();
        // Apply strictly causal AdaBN per test subject in temporal order.
        let mut by_subj: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (pos, &idx) in test_indices.iter().enumerate() {
            by_subj
                .entry(dataset.samples[idx].subject.as_str())
                .or_default()
                .push(pos);
        }
        for positions in by_subj.values() {
            let seq: Vec<Vec<f64>> = positions.iter().map(|&p| x_test[p].clone()).collect();
            let adapted =
                causal_online_adabn(&seq, &model.standardizer.mean, &src_var, n0);
            for (&pos, feat) in positions.iter().zip(adapted) {
                // Rescale back to raw space expected by model.standardizer.
                x_test[pos] = feat
                    .into_iter()
                    .enumerate()
                    .map(|(j, z)| z * model.standardizer.scale[j] + model.standardizer.mean[j])
                    .collect();
            }
        }
    }

    if k_shot > 0 {
        // Take first `k_shot` samples per class from test stream as causal calibration set, evaluate on remainder.
        let mut counts = vec![0usize; n_classes];
        let mut cal_x = Vec::new();
        let mut cal_y = Vec::new();
        let mut eval_x = Vec::new();
        let mut eval_idx = Vec::new();
        for (pos, &idx) in test_indices.iter().enumerate() {
            let y = dataset.samples[idx].label;
            if counts[y] < k_shot {
                counts[y] += 1;
                cal_x.push(x_test[pos].clone());
                cal_y.push(y);
            } else {
                eval_x.push(x_test[pos].clone());
                eval_idx.push(idx);
            }
        }
        if !eval_idx.is_empty() && !cal_x.is_empty() {
            model = calibrate_k_shot(&model, &cal_x, &cal_y, best_c)?;
            x_test = eval_x;
            test_indices = eval_idx;
        }
    }

    let y_test: Vec<usize> = test_indices
        .iter()
        .map(|&i| dataset.samples[i].label)
        .collect();
    let probs = model.predict_proba(&x_test);
    let preds: Vec<usize> = probs
        .iter()
        .map(|p| {
            p.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx)
        })
        .collect();
    let scores = score_classification(&y_test, &preds, n_classes, Some(&probs), None)?;

    let out = ProbeOutput {
        schema: SCHEMA,
        mode: mode.to_owned(),
        best_c,
        train_oof_score: train_oof,
        n_train: x_train.len(),
        n_test: y_test.len(),
        scores,
    };

    if let Some(path) = out_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        plan::write_json(
            File::create(path).with_context(|| format!("creating {}", path.display()))?,
            &out,
        )?;
    }
    Ok(out)
}
