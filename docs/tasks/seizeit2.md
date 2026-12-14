# SeizeIT2 Ambulatory Wearable Seizure · `seizeit2`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/seizeit2) · [Source ↗](https://openneuro.org/datasets/ds005873)

> Stress-tests ultra-low-channel (2 behind-the-ear electrodes) home seizure monitoring across >11,000 hours of real ambulatory recordings.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Epilepsy & Seizure |
| **Paradigm** | 2-Channel Behind-the-Ear Wearable Seizure Monitoring |
| **Channels · Montage** | `2` · Wearable BTE_L, BTE_R |
| **Rate · Window** | `200 Hz` · `10 s & Full Rec` |
| **Target** | Binary / Event: Background, Seizure |
| **Scale** | 11,640 h · 125 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / Sens@FA/24h` |
| **Suites** | Open · Clinical · Full |
| **License · Access** | CC0 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Lateralized rhythmic 3–11 Hz ictal buildup captured on discreet BTE_L / BTE_R leads
- Left-vs-right amplitude and frequency asymmetry during focal temporal seizure spread
- Extreme robustness to everyday ambulatory movement and chewing artifacts over multi-day recordings

**Pretraining overlap (disclosed):** none flagged · *none known:* PEEG, REVE, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark seizeit2 --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/seizeit2/prepare_manifest.json --out data/bundles/seizeit2 --window-sec 10
pigmark probe   --bundle data/bundles/seizeit2 --mode frozen_linear --balanced --out runs/seizeit2-t1.json
```

**Cite:** Bhagubai, M., Chatzichristos, C., Swinnen, L., et al. (2025). SeizeIT2: Wearable Dataset of Patients with Focal Epilepsy. OpenNeuro ds005873, CC0 1.0. · Source: OpenNeuro ds005873 / KU Leuven
