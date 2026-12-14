# Siena Adult Scalp Seizure · `siena`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/siena) · [Source ↗](https://physionet.org/content/siena-scalp-eeg/1.0.0/)

> Evaluates open-access adult focal epilepsy seizure detection across 128 hours of continuous video-EEG with full-recording event FA/24h scoring.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Epilepsy & Seizure |
| **Paradigm** | Open Adult Scalp Video-EEG Seizure Detection |
| **Channels · Montage** | `19` · 10-20 |
| **Rate · Window** | `200 Hz` · `10 s & Full Rec` |
| **Target** | Binary / Event: Background, Seizure |
| **Scale** | 128 h · 14 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / Sens@FA/24h` |
| **Suites** | Lite · Open · Clinical · Full |
| **License · Access** | CC-BY 4.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Focal frontotemporal rhythmic theta/alpha buildup and harmonic evolution
- Repetitive high-amplitude sharp-and-slow wave discharges with hemispheric asymmetry
- Clean separation of prolonged interictal resting epochs from subtle focal onset

**Pretraining overlap (disclosed):** `REVE: known` · `CSBrain: known` · `LaBraM: known` · *none known:* PEEG, CBraMod, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark siena --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/siena/prepare_manifest.json --out data/bundles/siena --window-sec 10
pigmark probe   --bundle data/bundles/siena --mode frozen_linear --balanced --out runs/siena-t1.json
```

**Cite:** Detti, P., Vatti, G., & Zabalo Manrique de Lara, G. (2020). EEG Synchronization Analysis for Seizure Prediction: A Study on Data of Noninvasive Recordings. Processes, 8(7), 846. PhysioNet CC-BY 4.0. · Source: PhysioNet / University of Siena
