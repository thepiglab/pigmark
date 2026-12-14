# EEGMAT Cognitive Mental Workload · `eegmat`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/eegmat) · [Source ↗](https://physionet.org/content/eegmat/1.0.0/)

> Separates eyes-closed resting state from active serial-subtraction cognitive workload via frontoparietal oscillatory shifts.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Cognitive ERPs |
| **Paradigm** | Resting Baseline vs. Mental Arithmetic Cognitive Load |
| **Channels · Montage** | `19` · 10-20 |
| **Rate · Window** | `200 Hz` · `5 s` |
| **Target** | Binary: Rest, Mental Arithmetic |
| **Scale** | 2.4 h · 36 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `AUROC / Bal. Acc` |
| **Suites** | Open · Full |
| **License · Access** | ODC-By 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Pronounced posterior alpha (8–12 Hz) spindles on O1/O2 during relaxed baseline
- Frontal-midline theta (4–7 Hz) synchronization on Fz/Fp1 during working-memory load
- Global posterior alpha blocking replaced by low-amplitude fast beta activation

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark eegmat --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/eegmat/prepare_manifest.json --out data/bundles/eegmat --window-sec 5
pigmark probe   --bundle data/bundles/eegmat --mode frozen_linear --balanced --out runs/eegmat-t1.json
```

**Cite:** Zyma, I., Tukaev, S., Seleznov, I., Kiyono, K., Popov, A., Chernykh, M., & Shpenkov, O. (2019). Electroencephalograms during Mental Arithmetic Task Performance. Data, 4(1), 14. PhysioNet ODC-By 1.0. · Source: PhysioNet / Taras Shevchenko National University
