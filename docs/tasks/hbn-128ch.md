# HBN 128-ch Developmental Brain Age & RT · `hbn-128ch`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/hbn-128ch) · [Source ↗](https://fcon_1000.projects.nitrc.org/indi/cmi_healthy_brain_network/)

> Evaluates large-scale 128-channel EGI HydroCel continuous regression of developmental brain age (ages 5–21) and behavioral reaction time across 3,000+ youths.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Developmental HD-EEG |
| **Paradigm** | 128-ch Pediatric Brain Age & Reaction-Time Regression |
| **Channels · Montage** | `128` · EGI HydroCel-128 |
| **Rate · Window** | `200 Hz` · `10 s & 3 min` |
| **Target** | Regression (Age, RT): Continuous Regression (Brain Age, Reaction Time) |
| **Scale** | 3,200 h · 3,000 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `R² / MAE` |
| **Suites** | Lite · Open · Full |
| **License · Access** | CC BY-NC-SA 4.0 / ODC-By 1.0 (FCP-INDI) · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Upward developmental shift in Individual Alpha Peak Frequency (~7.5 Hz at age 6 → 10.5 Hz at age 16)
- Progressive cortical amplitude reduction and aperiodic 1/f spectral flattening with maturation
- Pre-stimulus attentional beta elevation and alpha suppression predicting reaction time (RT)

**Pretraining overlap (disclosed):** `PEEG: known` · `REVE: known` · *none known:* CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark hbn-128ch --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/hbn-128ch/prepare_manifest.json --out data/bundles/hbn-128ch --window-sec 10
pigmark probe   --bundle data/bundles/hbn-128ch --mode frozen_linear --balanced --out runs/hbn-128ch-t1.json
```

**Cite:** Alexander, L. M., Escalera, J., Ai, L., et al. (2017). An open resource for transdiagnostic research in pediatric mental health and learning disorders. Scientific Data, 4, 170181. · Source: FCP-INDI / Child Mind Institute
