# HMS-6 ICU Harmful Brain Activity · `hms-6`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/hms-6) · [Source ↗](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification)

> Classifies 6 critical-care ictal-interictal-injury continuum (IIIC) patterns and calibrates against multi-expert consensus vote distributions.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › ICU Critical Care |
| **Paradigm** | ICU IIIC Harmful Activity (6-cls + Soft Expert Votes) |
| **Channels · Montage** | `19` · 10-20 / Double Banana |
| **Rate · Window** | `200 Hz` · `10 s` |
| **Target** | 6-cls + soft votes: Seizure, LPD, GPD, LRDA, GRDA, Other |
| **Scale** | 240 h · 1,927 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `Bal. Acc / KL-Votes` |
| **Suites** | Clinical · Full |
| **License · Access** | Kaggle Competition Terms (MGH/HMS) · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Lateralized vs. generalized periodic discharges (LPD vs. GPD) at 0.5–2 Hz
- Rhythmic delta activity (LRDA / GRDA) vs. evolving electrographic seizures
- Hemispheric spatial asymmetry and true raw µV voltage scaling across bipolar chains

**Pretraining overlap (disclosed):** none flagged · *none known:* PEEG, REVE, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark hms-6 --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/hms-6/prepare_manifest.json --out data/bundles/hms-6 --window-sec 10
pigmark probe   --bundle data/bundles/hms-6 --mode frozen_linear --balanced --out runs/hms-6-t1.json
```

**Cite:** Jing et al. (2023), Development of Expert-Level Classification of Seizures and Rhythmic and Periodic Patterns During EEG Interpretation, Neurology / Kaggle HMS. · Source: Kaggle / Harvard Medical School & MGH
