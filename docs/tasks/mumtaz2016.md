# Mumtaz2016 Psychiatry Biomarker (MDD) · `mumtaz2016`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/mumtaz2016) · [Source ↗](https://figshare.com/articles/dataset/EEG_Data_New/4244171)

> Screens resting-state scalp EEG for psychiatric biomarkers associated with Major Depressive Disorder at both 5 s epoch and whole-recording patient scales.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Neurology & Psychiatry |
| **Paradigm** | Major Depressive Disorder Resting-State Biomarker |
| **Channels · Montage** | `19` · 10-20 |
| **Rate · Window** | `200 Hz` · `5 s & 3 min` |
| **Target** | Binary: Healthy Control, Major Depressive Disorder |
| **Scale** | 11 h · 63 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / Patient AUROC` |
| **Suites** | Open · Full |
| **License · Access** | CC-BY 4.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Frontal alpha asymmetry (left F3 alpha elevation relative to right F4)
- Heightened anterior resting theta/alpha synchrony across prefrontal leads
- Inter-hemispheric coherence differences separating MDD patients from matched controls

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark mumtaz2016 --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/mumtaz2016/prepare_manifest.json --out data/bundles/mumtaz2016 --window-sec 5
pigmark probe   --bundle data/bundles/mumtaz2016 --mode frozen_linear --balanced --out runs/mumtaz2016-t1.json
```

**Cite:** Mumtaz, W., Xia, L., Ali, S. S. A., Yasin, M. A. M., Hussain, M., & Malik, A. S. (2017). Electroencephalogram (EEG)-based computer-aided technique to diagnose major depressive disorder (MDD). Biomed. Signal Process. Control, 31, 108-115. CC-BY 4.0. · Source: Figshare 4244171 / Universiti Teknologi PETRONAS
