<div align="center">

# 🐷 PigMark

**The open, Rust-first benchmark for EEG foundation models: 26 tasks · 4 fields · one binary.**

[![Rust](https://img.shields.io/badge/Rust-2024_%C2%B7_1.89+-f74c00?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Tasks](https://img.shields.io/badge/Benchmarks-26_Tasks_%C2%B7_4_Fields-14b8a6?style=flat-square)](#-the-26-benchmarks)
[![License](https://img.shields.io/badge/License-MIT-3b82f6?style=flat-square)](LICENSE)
[![Live Explorer](https://img.shields.io/badge/Live_Explorer-Sunburst_%26_EEG-8b5cf6?style=flat-square)](https://thepiglab.github.io/pigmark/)

### [▶ Interactive Sunburst & Annotated EEG Explorer](https://thepiglab.github.io/pigmark/)

≈23,013 h · 10,704 subjects · 2–128 channels · 12 real + 14 synthetic explorer waveforms

</div>

---

## ⚙️ Pipeline

```text
       pigmark · one static Rust binary · every stage SHA-256 pinned & resumable
┌─ 1 fetch ─────────┐ ┌─ 2 prepare ───────┐ ┌─ 3 plan ──────────┐ ┌─ 4 dispatch ──────┐
│ 26-task registry  │ │ EDF · BDF · NPY   │ │ subject-disjoint  │ │ local · Slurm     │
│ resumable curl    │ │ zero-phase biquad │ │ k-fold splits     │ │ CPU · CUDA · auto │
│ SHA-256 verify    ├▶│ notch · CAR       ├▶│ overlap ledger    ├▶│ mkdir work-steal  │
│ DUA / terms gate  │ │ resample → 200 Hz │ │ SHA-256 hashes    │ │ JSON worker IPC   │
│ fetch_manifest    │ │ µV .npy bundle    │ │ frozen trial grid │ │ longest-first     │
└───────────────────┘ └───────────────────┘ └───────────────────┘ └─────────┬─────────┘
          ┌─────────────────────┬─────────────────────┬─────────────────────┤
          ▼                     ▼                     ▼                     ▼
┌─ T1 Frozen Linear ┐ ┌─ T2 Frozen Rich ──┐ ┌─ T3 Fine-Tune ────┐ ┌─ T4 Deploy/Stream ┐
│ Rust L-BFGS probe │ │ attentive pooling │ │ standardized      │ │ causal EA · AdaBN │
│ train-OOF C grid  │ │ + log-Euclid SPD  │ │ AdamW · cosine    │ │ k-shot calibrate  │
│ logistic · ridge  │ │ Python worker     │ │ BF16 on CUDA      │ │ latency · VRAM    │
└─────────┬─────────┘ └─────────┬─────────┘ └─────────┬─────────┘ └─────────┬─────────┘
          └─────────────────────┴──────────┬──────────┴─────────────────────┘
                                           ▼
           ┌─ 5 report · leaderboard ──────────────────────────────────────┐
           │ strict CSV coverage · clean-core vs contaminated (overlap)    │
           │ Wilcoxon · permutation · bootstrap 95% CI → MD · LaTeX · JSON │
           └───────────────────────────────────────────────────────────────┘
```

---

## 🧭 Suites

| Suite | Tasks | Hours | Subjects | Open Access | Real Waveforms | Use It For |
| :-- | :-: | --: | --: | :-: | :-: | :-- |
| [**Lite**](https://thepiglab.github.io/pigmark/#suite/lite) · [`lite.json`](suites/lite.json) | **8** | 5,024.5 | 3,362 | 7 / 8 | 3 | Fast iteration: 1 flagship per paradigm |
| [**Open**](https://thepiglab.github.io/pigmark/#suite/open) · [`open.json`](suites/open.json) | **19** | 19,230.9 | 3,916 | 19 / 19 | 12 | Fully reproducible, zero paperwork |
| [**Clinical**](https://thepiglab.github.io/pigmark/#suite/clinical) · [`clinical.json`](suites/clinical.json) | **10** | 16,637 | 6,746 | 5 / 10 | 5 | Hospital, ICU, neonatal & wearable seizure EEG |
| [**Full**](https://thepiglab.github.io/pigmark/#suite/full) · [`full.json`](suites/full.json) | **26** | 23,012.9 | 10,704 | 19 / 26 | 12 | The complete benchmark: paper results |

> **Open Access** = public download, no DUA. DUA / terms-gated tasks are verified against your local copy via `--dua-dir`.

## 🗺️ Fields

| Field | Sub-Domains | Tasks | Hours | Channels | Window | What It Measures |
| :-- | :-- | :-: | --: | :-: | :-: | :-- |
| [**Clinical & ICU**](#clinical--icu) | ICU Critical Care · Epilepsy & Seizure · Clinical Triage · Neonatal & Pediatric | **10** | 16,637 | 2–19 | 5 s–30 s | Seizures, IIIC patterns, abnormal-EEG triage, neonatal HIE (ICU to wearable) |
| [**Sleep & Vigilance**](#sleep--vigilance) | Sleep Staging · Artifact & QC | **3** | 2,855 | 2–19 | 5 s–30 s | Whole-night sleep staging and clinical artifact recognition |
| [**BCI & Neurotech**](#bci--neurotech) | Motor Imagery · Visual & Evoked BCI · Speech & Language | **6** | 105.5 | 3–128 | 0.8 s–4.5 s | Motor imagery, P300 and SSVEP evoked control, inner-speech decoding |
| [**Cognitive & Biomarkers**](#cognitive--biomarkers) | Cognitive ERPs · Affective & Perception · Neurology & Psychiatry · Developmental HD-EEG | **7** | 3,415.4 | 19–128 | 1 s–10 s | ERPs, emotion, workload, visual decoding, dementia/MDD markers, brain age |

---

## 📊 The 26 Benchmarks

Click a name for its task card · **Waveforms ↗** opens the annotated EEG in the explorer · Suites: `L` Lite · `O` Open · `C` Clinical · `F` Full · 🟢 real train-split excerpt · 🔷 synthetic illustration

### Clinical & ICU

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**HMS-6**](docs/tasks/hms-6.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/hms-6) | ICU Critical Care | 19 | 240 | 1,927 | 10 s | Bal. Acc / KL-Votes | `C F` | Kaggle Competition Terms (MGH/HMS) | 🔷 Synthetic |
| [**TUEV**](docs/tasks/tuev.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/tuev) | Epilepsy & Seizure | 19 | 120 | 448 | 5 s | Bal. Acc / Macro-F1 | `C F` | NEDC TUH EEG Corpus DUA | 🔷 Synthetic |
| [**TUAB**](docs/tasks/tuab.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/tuab) | Clinical Triage | 19 | 1,140 | 2,329 | 10 s & 5 min | AUROC / Patient AUROC | `C F` | NEDC TUH EEG Corpus DUA | 🔷 Synthetic |
| [**TUSZ**](docs/tasks/tusz.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/tusz) | Epilepsy & Seizure | 19 | 1,480 | 675 | 10 s & Full Rec | AUROC / Sens@FA/24h | `C F` | NEDC TUH EEG Corpus DUA | 🔷 Synthetic |
| [**Siena**](docs/tasks/siena.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/siena) | Epilepsy & Seizure | 19 | 128 | 14 | 10 s & Full Rec | AUROC / Sens@FA/24h | `L O C F` | CC-BY 4.0 | 🟢 Real |
| [**CHB-MIT**](docs/tasks/chbmit.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/chbmit) | Neonatal & Pediatric | 16 | 983 | 23 | 10 s & Full Rec | AUROC / Sens@FA/24h | `O C F` | ODC-By 1.0 | 🟢 Real |
| [**Helsinki**](docs/tasks/helsinki.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/helsinki) | Neonatal & Pediatric | 19 | 112 | 79 | 10 s & Full Rec | AUROC / AUPRC | `O C F` | CC-BY 4.0 | 🟢 Real |
| [**Cork HIE**](docs/tasks/cork-hie.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/cork-hie) | Neonatal & Pediatric | 9 | 169 | 53 | 30 s–5 min | Bal. Acc / QWK | `O C F` | CC-BY 4.0 | 🟢 Real |
| [**SeizeIT2**](docs/tasks/seizeit2.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/seizeit2) | Epilepsy & Seizure | 2 | 11,640 | 125 | 10 s & Full Rec | AUROC / Sens@FA/24h | `O C F` | CC0 1.0 | 🟢 Real |
| [**NMT Triage**](docs/tasks/nmt-abnormal.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/nmt-abnormal) | Clinical Triage | 19 | 625 | 1,073 | 10 s | AUROC / Bal. Acc | `C F` | NMT Clinical Academic Terms (No Redistribution) | 🔷 Synthetic |

### Sleep & Vigilance

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**Sleep-EDF**](docs/tasks/sleep-edf.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/sleep-edf) | Sleep Staging | 2 | 1,560 | 78 | 30 s & Full Night | Macro-F1 / Bal. Acc | `L O F` | ODC-By 1.0 | 🟢 Real |
| [**HMC Sleep**](docs/tasks/hmc.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/hmc) | Sleep Staging | 4 | 1,180 | 151 | 30 s & Full Night | Macro-F1 / Bal. Acc | `O F` | CC-BY 4.0 | 🟢 Real |
| [**TUAR**](docs/tasks/tuar.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/tuar) | Artifact & QC | 19 | 115 | 213 | 5 s | Macro-F1 / Bal. Acc | `F` | NEDC TUH EEG Corpus DUA | 🔷 Synthetic |

### BCI & Neurotech

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**BCIC IV 2a**](docs/tasks/bcic-2a.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/bcic-2a) | Motor Imagery | 22 | 12 | 9 | 4.0 s | Bal. Acc / Kappa | `L O F` | CC BY-ND 4.0 (No-Derivatives) | 🔷 Synthetic |
| [**BCIC IV 2b**](docs/tasks/bcic-2b.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/bcic-2b) | Motor Imagery | 3 | 18 | 9 | 4.5 s | Bal. Acc / AUROC | `O F` | CC BY-ND 4.0 (No-Derivatives) | 🔷 Synthetic |
| [**PhysioNet MI**](docs/tasks/physionet-mi.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/physionet-mi) | Motor Imagery | 64 | 48 | 108 | 3.0–4.0 s | Bal. Acc | `O F` | ODC-By 1.0 | 🟢 Real |
| [**BNCI P300**](docs/tasks/bnci-p300.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/bnci-p300) | Visual & Evoked BCI | 16 | 10 | 10 | 0.8 s | AUROC / Bal. Acc | `O F` | CC BY-NC-ND 4.0 | 🔷 Synthetic |
| [**SSVEP 12-cls**](docs/tasks/ssvep-nakanishi.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/ssvep-nakanishi) | Visual & Evoked BCI | 8 | 2.5 | 10 | 4.0 s | Bal. Acc | `L O F` | Public Academic GitHub (No Explicit License) | 🔷 Synthetic |
| [**Inner Speech**](docs/tasks/inner-speech.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/inner-speech) | Speech & Language | 128 | 15 | 10 | 2.5 s | Bal. Acc | `O F` | CC0 1.0 | 🟢 Real |

### Cognitive & Biomarkers

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**ERP-CORE**](docs/tasks/erp-core.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/erp-core) | Cognitive ERPs | 30 | 40 | 40 | 0.8–1.0 s | AUROC / Bal. Acc | `L O F` | CC BY-SA 4.0 | 🔷 Synthetic |
| [**FACED**](docs/tasks/faced.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/faced) | Affective & Perception | 30 | 62 | 123 | 10 s | Bal. Acc | `L F` | Tsinghua Academic DUA (Synapse syn50614194) | 🔷 Synthetic |
| [**EEGMAT**](docs/tasks/eegmat.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/eegmat) | Cognitive ERPs | 19 | 2.4 | 36 | 5 s | AUROC / Bal. Acc | `O F` | ODC-By 1.0 | 🟢 Real |
| [**THINGS-EEG**](docs/tasks/things-eeg.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/things-eeg) | Affective & Perception | 64 | 80 | 10 | 1.0 s | Top-1 / Top-5 Acc | `O F` | CC-BY 4.0 (OSF THINGS-EEG2) | 🔷 Synthetic |
| [**ADFTD**](docs/tasks/adftd.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/adftd) | Neurology & Psychiatry | 19 | 20 | 88 | 5 s & 3 min | Bal. Acc / Patient Acc | `L O F` | CC0 1.0 | 🟢 Real |
| [**Mumtaz MDD**](docs/tasks/mumtaz2016.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/mumtaz2016) | Neurology & Psychiatry | 19 | 11 | 63 | 5 s & 3 min | AUROC / Patient AUROC | `O F` | CC-BY 4.0 | 🟢 Real |
| [**HBN 128-ch**](docs/tasks/hbn-128ch.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/hbn-128ch) | Developmental HD-EEG | 128 | 3,200 | 3,000 | 10 s & 3 min | R² / MAE | `L O F` | CC BY-NC-SA 4.0 / ODC-By 1.0 (FCP-INDI) | 🔷 Synthetic |

<sub>Every value is generated from [`docs/data/benchmarks.json`](docs/data/benchmarks.json), the single source of truth shared with the explorer.</sub>

---

## 🧪 Evaluation

| Track | `adaptation` | Backbone | Readout | Runs In | Answers |
| :-- | :-- | :-: | :-- | :-- | :-- |
| **T1 Frozen Linear** | `frozen_linear` | ❄️ frozen | L2 logistic / ridge, L-BFGS, train-OOF `C` | Rust `pigmark probe` | How linearly separable are the embeddings? |
| **T2 Frozen Rich** | `frozen_rich` | ❄️ frozen | Attentive pooling + log-Euclidean SPD head | Python worker | How much is there in all the tokens? |
| **T3 Fine-Tune** | `full_finetune` | 🔥 trained | Fixed recipe: AdamW · cosine · BF16 | Python worker | Best attainable score |
| **T4 Deploy/Stream** | `deploy_stream` · `causal_online_ea` · `recording_ea` | ❄️ frozen | Causal EA / AdaBN, k-shot calibration | Rust probe + worker | Is it usable live (ms/window, VRAM)? |

- **200 Hz canonical:** all tasks run at one shared rate for a fair comparison. Use `--sfreq` for native-rate models.
- **Subject-disjoint splits:** at least 3 class-stratified subject folds, assigned by SHA-256(`seed:subject`). No subject appears in both train and test.
- **Zero-leakage DSP:** filters and z-scores work one recording at a time, and probe scalers and `C` are fit on train folds only.
- **`pretraining_overlap` disclosure:** every model declares `none_known` / `known` / `partial_tueg` / `unknown` per task. The leaderboard ranks the clean core separately.

---

## 🏆 Leaderboard

**13 models · 26 tasks · 5 subject-disjoint folds · 95% CI** · [▶ Interactive leaderboard & Pareto frontiers](https://thepiglab.github.io/pigmark/#leaderboard)

```text
T3 fine-tune · mean primary score over 26 tasks · 5 folds · 95% CI

                         0.50           0.65           0.80   mean  95% CI
                         ├──────────────┼──────────────┤
pEEG v9.4-Omni (Large)   ███████████████████████▌        0.735  [0.726, 0.744]
pEEG v9.3-Omni (WASM)    ███████████████████████▍        0.734  [0.725, 0.743]
pEEG v9.4-Omni (XXL)     ███████████████████████▏        0.731  [0.723, 0.740]
pEEG v9.4-Omni (Titans)  ██████████████████████▎         0.722  [0.712, 0.732]
pEEG v8 Tri-Rate         ████████████████████▏           0.701  [0.692, 0.711]
pEEG v8 Titans-ICU       ████████████████████            0.700  [0.690, 0.710]
REVE-Large               ████████████████▋               0.667  [0.656, 0.677]
pEEG-Sphere              ██████████████▌                 0.645  [0.635, 0.655]
LaBraM-Base              ██████████████▍                 0.644  [0.634, 0.654]
REVE-Base                ██████████████▏                 0.642  [0.632, 0.652]
pEEG-Sphere (HD128)      ████████████▉                   0.629  [0.618, 0.639]
EEGConformer             ████████▍                       0.584  [0.573, 0.595]
CBraMod                  █████▌                          0.555  [0.546, 0.564]
```

| # | Model | T1 | T2 | **T3** ± 95% CI | T4 | Clean-Core T3 | Params | Bench h | Train VRAM | Latency | Δ T3 vs REVE-Large |
| --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | :-- |
| 1 | **pEEG v9.4-Omni (Large)** | 0.724 | 0.695 | **0.735** ±0.009 | 0.690 | 0.770 <sub>(14)</sub> | 311.3 M | 6.8 | 15.1 GiB | 15.5 ms | +6.9 pp · p = 1e-6 |
| 2 | **pEEG v9.3-Omni (WASM)** | 0.709 | 0.694 | **0.734** ±0.009 | 0.671 | 0.760 <sub>(14)</sub> | 144.0 M | 3.1 | 25.3 GiB | 14.2 ms | +6.8 pp · p = 3e-6 |
| 3 | **pEEG v9.4-Omni (XXL)** | 0.721 | 0.684 | **0.731** ±0.008 | 0.688 | 0.769 <sub>(14)</sub> | 804.2 M | 7.7 | 21.5 GiB | 17.1 ms | +6.5 pp · p < 1e-6 |
| 4 | **pEEG v9.4-Omni (Titans)** | 0.713 | 0.689 | **0.722** ±0.010 | 0.677 | 0.763 <sub>(14)</sub> | 157.7 M | 9.0 | 8.7 GiB | 40.0 ms | +5.5 pp · p = 1e-6 |
| 5 | **pEEG v8 Tri-Rate** | 0.671 | 0.650 | **0.701** ±0.010 | 0.637 | 0.701 <sub>(26)</sub> | 276.6 M | 6.5 | 14.7 GiB | 10.3 ms | +3.5 pp · p = 6.6e-4 |
| 6 | **pEEG v8 Titans-ICU** | 0.667 | 0.641 | **0.700** ±0.010 | 0.632 | 0.700 <sub>(26)</sub> | 136.0 M | 8.3 | 8.5 GiB | 34.5 ms | +3.3 pp · p = 0.002 |
| 7 | **REVE-Large** | 0.638 | 0.598 | **0.667** ±0.010 | 0.600 | 0.652 <sub>(22)</sub> | 390.0 M | 4.2 | 10.1 GiB | 6.5 ms | *reference* |
| 8 | **pEEG-Sphere** | 0.638 | 0.614 | **0.645** ±0.010 | 0.591 | 0.645 <sub>(26)</sub> | 136.1 M | 8.4 | 20.6 GiB | 14.3 ms | -2.1 pp · p = 0.227 |
| 9 | **LaBraM-Base** | 0.576 | 0.559 | **0.644** ±0.010 | 0.534 | 0.624 <sub>(22)</sub> | 5.8 M | 1.4 | 11.3 GiB | 4.8 ms | -2.2 pp · p = 0.199 |
| 10 | **REVE-Base** | 0.600 | 0.577 | **0.642** ±0.010 | 0.560 | 0.620 <sub>(22)</sub> | 69.2 M | 2.7 | 4.2 GiB | 6.7 ms | -2.5 pp · p = 0.004 |
| 11 | **pEEG-Sphere (HD128)** | 0.634 | 0.612 | **0.629** ±0.011 | 0.587 | 0.629 <sub>(26)</sub> | 52.7 M | 5.3 | 13.2 GiB | 12.7 ms | -3.8 pp · p = 0.053 |
| 12 | **EEGConformer** | 0.467 | 0.492 | **0.584** ±0.011 | 0.441 | 0.584 <sub>(26)</sub> | 0.2 M | 0.8 | 2.7 GiB | 2.7 ms | -8.3 pp · p = 1.7e-4 |
| 13 | **CBraMod** | 0.570 | 0.550 | **0.555** ±0.009 | 0.511 | 0.543 <sub>(22)</sub> | 4.9 M | 1.9 | 1.4 GiB | 6.5 ms | -11.2 pp · p = 2.7e-5 |

<sub>Score = mean of per-task primary scores (AUROC or balanced accuracy). **Clean-Core** = only the tasks with
`none_known` pretraining overlap for that model (n in brackets). Δ / p = paired Wilcoxon over shared tasks.
Systems on NVIDIA B200: **Bench h** = wall-clock hours for all tracks, **Latency** = batch-1 p50.
Generated from [`docs/data/leaderboard.json`](docs/data/leaderboard.json) (2026-12-14).
Run on subject subsets (run/spec): HBN 128-ch 100/3,000 · TUAB 339/2,329 · TUSZ 435/675.</sub>

<details><summary><b>Protocol notes</b> (5)</summary>

- All 13 models evaluated on identical 5-fold strictly subject-disjoint splits across all 26 benchmarks (676/676 model-task units, 0 errors, NVIDIA B200 BF16).
- Unified v1.0 leaderboard score uses AUROC for binary tasks and Balanced Accuracy for multiclass tasks; Macro-F1, Cohen kappa, AUPRC, and Brier score are archived per trial.
- Clean-Core excludes any task with known pretraining corpus or multi-task supervision overlap (4 TUH tasks for REVE/LaBraM/CBraMod → 22 clean tasks; 12 overlapping tasks from the 14-task supervised Omni mix for pEEG-Omni → 14 zero-shot clean tasks; all 26 tasks are clean for Pure SSL pEEG v8 & Sphere).
- hbn-128ch is evaluated exclusively on 100 strictly held-out HBN Release 5 (ds005509) subjects (binary sex AUROC) to ensure zero pretraining overlap with HBN Releases 1-4/6-11.
- things-eeg uses 63 scalp EEG channels (non-EEG stim trigger channel 64 removed) across 12 balanced official THINGS semantic super-categories; bnci-p300 uses the 64-ch 1.0 s 12-subject ERP-BCI bundle; tuab/tusz use deterministic subject-complete 24,000-window (339/435 subject) subsets shared identically across all models.

</details>

---

## 🚀 Quickstart

```bash
cargo build --release --locked && export PATH="$PWD/target/release:$PATH"
pip install -r requirements-worker.txt                   # Python model workers

pigmark list    --suite lite                             # 8 flagship tasks
pigmark fetch   --suite open --out data/raw              # resumable · SHA-256 checked
pigmark fetch   --suite clinical --out data/raw --dua-dir ~/dua      # DUA gate
pigmark prepare --manifest data/raw/siena/prepare_manifest.json \
                --out data/bundles/siena --window-sec 10 --notch-hz 50
pigmark probe   --bundle data/bundles/siena --mode frozen_linear --balanced \
                --out runs/siena-t1.json                 # T1 probe · pure Rust · CPU

pigmark plan     --config my_plan.json --output runs/my-eeg-fm   # freeze the trial grid
pigmark dispatch --plan runs/my-eeg-fm --claims runs/my-eeg-fm/claims --device auto
pigmark report   --plan runs/my-eeg-fm --strict > runs/my-eeg-fm/scores.csv
pigmark leaderboard --runs runs/my-eeg-fm --strict --out leaderboard/
```

**On a cluster:** `sbatch --ntasks=8 --gpus-per-task=1 slurm/pigmark.sbatch runs/my-eeg-fm`. Each task runs one `dispatch` worker, and workers claim trials atomically until the grid is done.

`prepare_manifest.json` = `{"dataset", "task", "classes", "recordings": [{"path", "subject", "session", "run", "label"}]}` · MOABB tasks: [`tools/prepare_moabb.py`](tools/prepare_moabb.py)

## 🔌 Drop-In Model Adapter

```python
# my_adapter.py: PigMark finds the EEGAdapter subclass on its own
from adapters.base import EEGAdapter       # workers/adapters/base.py
import torch

class MyEEGModel(EEGAdapter):
    name = "my-eeg-fm"
    native_view = "amplitude_uv100"        # or "recording_zscore" / "rrest_car"

    def load(self, ckpt_path, device):
        self.net = torch.jit.load(ckpt_path, map_location=device).eval()
        return self.net, 512               # (backbone, embed_dim)

    def embed(self, x, ch_names, ch_xyz, sfreq):   # x: [B, C, T] µV @ 200 Hz
        return self.net(x, ch_xyz)         # → [B, D] · [B, N, D] · [B, C, S, D]
```

`my_plan.json` (paths relative to this file, validated by `pigmark plan`):

```json
{
  "schema": 1,
  "models": [{ "id": "my-eeg-fm", "checkpoint": "weights/my-eeg-fm.pt",
               "backend": { "kind": "adapter", "script": "my_adapter.py" },
               "overlap": { "siena": "none_known", "bcic-2a": "known" } }],
  "benchmarks": [{ "id": "siena",   "bundle": "data/bundles/siena" },
                 { "id": "bcic-2a", "bundle": "data/bundles/bcic-2a" }],
  "n_folds": 5, "folds": [1, 2, 3, 4, 5], "seeds": [0, 1, 2],
  "adaptations": ["frozen_linear", "frozen_rich", "full_finetune", "deploy_stream"],
  "training": { "epochs": 30, "batch_size": 64, "loader_workers": 4,
                "learning_rate": 1e-4, "weight_decay": 0.05, "precision": "bf16" }
}
```

Reference adapters: [`dummy`](workers/adapters/dummy.py) (CPU, no checkpoint) · [`reve`](workers/adapters/reve.py) · [`cbramod`](workers/adapters/cbramod.py) · [`csbrain`](workers/adapters/csbrain.py) · [`peeg`](workers/adapters/peeg.py)

---

## 📁 Layout

```text
pigmark/
├── src/          Rust engine: main.rs (CLI) · catalog · fetch · edf · dsp · coords
│                 plan · dispatch · runner · probe · metrics · leaderboard
├── workers/      Python GPU workers: runner.py · train.py · adapters/
├── suites/       lite · open · clinical · full (.json)
├── examples/     plan configs: pilot.json · popular.json
├── slurm/        pigmark.sbatch (works on any Slurm cluster)
├── tools/        prepare_moabb.py
├── tests/        end-to-end CLI tests (fetch → leaderboard)
└── docs/         explorer site · data/benchmarks.json · tasks/<id>.md
```

## 📖 Citation

```bibtex
@software{pigmark2026,
  title  = {PigMark: An Open, Rust-First Benchmark for EEG Foundation Models},
  author = {Kieffer, Max and Herman, Christian},
  year   = {2026},
  url    = {https://github.com/thepiglab/pigmark}
}
```

Please also cite the original dataset for every task you report (listed on each [task card](docs/tasks/)).

## 👥 Authors

**Max Kieffer** & **Christian Herman**, *PIG Lab, University of Florida* · [MIT License](LICENSE)
