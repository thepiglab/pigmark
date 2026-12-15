# CHB-MIT Pediatric Seizure (Bipolar) · `chbmit`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/chbmit) · [Source ↗](https://physionet.org/content/chbmit/1.0.0/)

> Benchmarks continuous 24/7 pediatric seizure detection on 983 hours of bipolar double-banana recordings from children with refractory epilepsy.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Neonatal & Pediatric |
| **Paradigm** | Pediatric Intractable Seizure Detection (Double Banana) |
| **Channels · Montage** | `16` · Double Banana Bipolar |
| **Rate · Window** | `200 Hz` · `10 s & Full Rec` |
| **Target** | Binary / Event: Background, Seizure |
| **Scale** | 983 h · 23 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / Sens@FA/24h` |
| **Suites** | Lite · Open · Clinical · Full |
| **License · Access** | ODC-By 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Rhythmic 3–6 Hz pediatric spike-and-wave bursts across bipolar chains
- Bilateral high-voltage ictal recruitment and phase reversals on adjacent pairs
- Long-horizon false-alarm control across 980+ hours of pediatric sleep/wake EEG

**Pretraining overlap (disclosed):** `REVE: known` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark chbmit --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/chbmit/prepare_manifest.json --out data/bundles/chbmit --window-sec 10
pigmark probe   --bundle data/bundles/chbmit --mode frozen_linear --balanced --out runs/chbmit-t1.json
```

**Cite:** Shoeb, A. (2009). Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment. PhD Thesis, MIT; Goldberger et al. (2000), PhysioNet ODC-By 1.0. · Source: PhysioNet / Boston Children's Hospital & MIT
