<div align="center">

# 🐷 PigMark

**The open, Rust-first benchmark for EEG foundation models: 26 tasks · 4 fields · one binary.**

[![Rust](https://img.shields.io/badge/Rust-2024_%C2%B7_1.89+-f74c00?style=flat-square&logo=rust&logoColor=white)](Cargo.toml)
[![Tasks](https://img.shields.io/badge/Benchmarks-26_Tasks_%C2%B7_4_Fields-14b8a6?style=flat-square)](#-the-26-benchmarks)
[![License](https://img.shields.io/badge/License-MIT-3b82f6?style=flat-square)](LICENSE)
[![Live Site](https://img.shields.io/badge/Live_Site-Explorer_%26_Leaderboard-8b5cf6?style=flat-square)](https://thepiglab.github.io/pigmark/)

### [▶ Interactive Atlas, EEG Explorer & Live Leaderboard](https://thepiglab.github.io/pigmark/)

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
| [**Lite**](https://thepiglab.github.io/pigmark/#suite/lite) · [`lite.json`](suites/lite.json) | **8** | 7,154 | 3,364 | 8 / 8 | 4 | Fast 100% open pass: 2 per field (r = 0.99 vs. Full) |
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
| [**Siena**](docs/tasks/siena.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/siena) | Epilepsy & Seizure | 19 | 128 | 14 | 10 s & Full Rec | AUROC / Sens@FA/24h | `O C F` | CC-BY 4.0 | 🟢 Real |
| [**CHB-MIT**](docs/tasks/chbmit.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/chbmit) | Neonatal & Pediatric | 16 | 983 | 23 | 10 s & Full Rec | AUROC / Sens@FA/24h | `L O C F` | ODC-By 1.0 | 🟢 Real |
| [**Helsinki**](docs/tasks/helsinki.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/helsinki) | Neonatal & Pediatric | 19 | 112 | 79 | 10 s & Full Rec | AUROC / AUPRC | `O C F` | CC-BY 4.0 | 🟢 Real |
| [**Cork HIE**](docs/tasks/cork-hie.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/cork-hie) | Neonatal & Pediatric | 9 | 169 | 53 | 30 s–5 min | Bal. Acc / QWK | `L O C F` | CC-BY 4.0 | 🟢 Real |
| [**SeizeIT2**](docs/tasks/seizeit2.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/seizeit2) | Epilepsy & Seizure | 2 | 11,640 | 125 | 10 s & Full Rec | AUROC / Sens@FA/24h | `O C F` | CC0 1.0 | 🟢 Real |
| [**NMT Triage**](docs/tasks/nmt-abnormal.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/nmt-abnormal) | Clinical Triage | 19 | 625 | 1,073 | 10 s | AUROC / Bal. Acc | `C F` | NMT Clinical Academic Terms (No Redistribution) | 🔷 Synthetic |

### Sleep & Vigilance

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**Sleep-EDF**](docs/tasks/sleep-edf.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/sleep-edf) | Sleep Staging | 2 | 1,560 | 78 | 30 s & Full Night | Macro-F1 / Bal. Acc | `L O F` | ODC-By 1.0 | 🟢 Real |
| [**HMC Sleep**](docs/tasks/hmc.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/hmc) | Sleep Staging | 4 | 1,180 | 151 | 30 s & Full Night | Macro-F1 / Bal. Acc | `L O F` | CC-BY 4.0 | 🟢 Real |
| [**TUAR**](docs/tasks/tuar.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/tuar) | Artifact & QC | 19 | 115 | 213 | 5 s | Macro-F1 / Bal. Acc | `F` | NEDC TUH EEG Corpus DUA | 🔷 Synthetic |

### BCI & Neurotech

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**BCIC IV 2a**](docs/tasks/bcic-2a.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/bcic-2a) | Motor Imagery | 22 | 12 | 9 | 4.0 s | Bal. Acc / Kappa | `L O F` | CC BY-ND 4.0 (No-Derivatives) | 🔷 Synthetic |
| [**BCIC IV 2b**](docs/tasks/bcic-2b.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/bcic-2b) | Motor Imagery | 3 | 18 | 9 | 4.5 s | Bal. Acc / AUROC | `O F` | CC BY-ND 4.0 (No-Derivatives) | 🔷 Synthetic |
| [**PhysioNet MI**](docs/tasks/physionet-mi.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/physionet-mi) | Motor Imagery | 64 | 48 | 108 | 3.0–4.0 s | Bal. Acc | `O F` | ODC-By 1.0 | 🟢 Real |
| [**BNCI P300**](docs/tasks/bnci-p300.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/bnci-p300) | Visual & Evoked BCI | 16 | 10 | 10 | 0.8 s | AUROC / Bal. Acc | `L O F` | CC BY-NC-ND 4.0 | 🔷 Synthetic |
| [**SSVEP 12-cls**](docs/tasks/ssvep-nakanishi.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/ssvep-nakanishi) | Visual & Evoked BCI | 8 | 2.5 | 10 | 4.0 s | Bal. Acc | `O F` | Public Academic GitHub (No Explicit License) | 🔷 Synthetic |
| [**Inner Speech**](docs/tasks/inner-speech.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/inner-speech) | Speech & Language | 128 | 15 | 10 | 2.5 s | Bal. Acc | `O F` | CC0 1.0 | 🟢 Real |

### Cognitive & Biomarkers

| Benchmark | Sub-Domain | Ch | Hours | Subj. | Window | Primary Metric | Suites | License | Waveform |
| :-- | :-- | --: | --: | --: | :-- | :-- | :-- | :-- | :-- |
| [**ERP-CORE**](docs/tasks/erp-core.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/erp-core) | Cognitive ERPs | 30 | 40 | 40 | 0.8–1.0 s | AUROC / Bal. Acc | `L O F` | CC BY-SA 4.0 | 🔷 Synthetic |
| [**FACED**](docs/tasks/faced.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/faced) | Affective & Perception | 30 | 62 | 123 | 10 s | Bal. Acc | `F` | Tsinghua Academic DUA (Synapse syn50614194) | 🔷 Synthetic |
| [**EEGMAT**](docs/tasks/eegmat.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/eegmat) | Cognitive ERPs | 19 | 2.4 | 36 | 5 s | AUROC / Bal. Acc | `O F` | ODC-By 1.0 | 🟢 Real |
| [**THINGS-EEG**](docs/tasks/things-eeg.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/things-eeg) | Affective & Perception | 64 | 80 | 10 | 1.0 s | Top-1 / Top-5 Acc | `O F` | CC-BY 4.0 (OSF THINGS-EEG2) | 🔷 Synthetic |
| [**ADFTD**](docs/tasks/adftd.md) · [Waveforms ↗](https://thepiglab.github.io/pigmark/#task/adftd) | Neurology & Psychiatry | 19 | 20 | 88 | 5 s & 3 min | Bal. Acc / Patient Acc | `O F` | CC0 1.0 | 🟢 Real |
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

Live scores, 5-fold 95% confidence intervals, Pareto frontiers (wall-hours, parameters, VRAM, latency, throughput), radar profiles, and the full model × benchmark matrix live on the website so the README never goes stale:

### [▶ View the Live PigMark Leaderboard](https://thepiglab.github.io/pigmark/#leaderboard)

- **Tracks:** `T1` Frozen Linear · `T2` Attentive + SPD · `T3` 5-Fold E2E Fine-Tune · `T4` Causal Online
- **Scopes:** `All Tasks` vs. `Clean-Core` (excluding known pretraining overlap per model)
- **Raw JSON:** [`docs/data/leaderboard.json`](docs/data/leaderboard.json)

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
  author = {{PIG Lab}},
  year   = {2026},
  url    = {https://github.com/thepiglab/pigmark}
}
```

Please also cite the original dataset for every task you report (listed on each [task card](docs/tasks/)).

## 🏛️ Organization

**PIG Lab**, *University of Florida* · [MIT License](LICENSE)
