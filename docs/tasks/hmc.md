# HMC Hospital PSG Sleep Staging · `hmc`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/hmc) · [Source ↗](https://physionet.org/content/hmc-sleep-staging/1.1/)

> Evaluates clinical sleep staging in a heterogeneous sleep-disorder patient cohort with fragmented sleep architecture across 4 standard AASM EEG leads.

| | |
| :-- | :-- |
| **Field** | Sleep & Vigilance › Sleep Staging |
| **Paradigm** | 5-Stage Clinical Polysomnography Sleep Architecture |
| **Channels · Montage** | `4` · F4, C4, O2, C3 |
| **Rate · Window** | `200 Hz` · `30 s & Full Night` |
| **Target** | 5-cls: W, N1, N2, N3, REM |
| **Scale** | 1,180 h · 151 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `Macro-F1 / Bal. Acc` |
| **Suites** | Lite · Open · Full |
| **License · Access** | CC-BY 4.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Frontal-maximal delta waves (F4) vs. occipital alpha (O2) spatial sleep topography
- Central 12–15 Hz sleep spindles (C3/C4) and frontal K-complexes in N2
- Long-range circadian transitions across ~800 consecutive 30 s epochs per night

**Pretraining overlap (disclosed):** `REVE: unknown` · `CSBrain: known` · `LaBraM: known` · *none known:* PEEG, CBraMod, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark hmc --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/hmc/prepare_manifest.json --out data/bundles/hmc --window-sec 30
pigmark probe   --bundle data/bundles/hmc --mode frozen_linear --balanced --out runs/hmc-t1.json
```

**Cite:** Alvarez-Estevez, D., & Rijsman, R. M. (2021). Inter-database validation of a deep learning approach for automatic sleep scoring. PLoS ONE 16(8):e0256111. PhysioNet CC-BY 4.0. · Source: PhysioNet / Haaglanden Medisch Centrum
