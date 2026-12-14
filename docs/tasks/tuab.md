# TUAB Routine Clinical Abnormality · `tuab`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/tuab) · [Source ↗](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)

> Screens routine hospital EEGs for any clinically abnormal background slowing, focal asymmetry, or epileptiform pathology at window and patient level.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Clinical Triage |
| **Paradigm** | Normal vs. Abnormal Routine Clinical EEG |
| **Channels · Montage** | `19` · 10-20 |
| **Rate · Window** | `200 Hz` · `10 s & 5 min` |
| **Target** | Binary: Normal, Abnormal |
| **Scale** | 1,140 h · 2,329 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / Patient AUROC` |
| **Suites** | Clinical · Full |
| **License · Access** | NEDC TUH EEG Corpus DUA · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Well-organized symmetric 8–12 Hz posterior dominant alpha rhythm (Normal)
- Diffuse polymorphic delta/theta background slowing (Encephalopathy)
- Hemispheric voltage/frequency asymmetry and interictal sharp transients

**Pretraining overlap (disclosed):** `PEEG: partial_tueg` · `CBraMod: partial_tueg` · `CSBrain: partial_tueg` · `LaBraM: partial_tueg` · `EEGPT: partial_tueg` · *none known:* REVE

**Run**

```bash
pigmark fetch   --suite full --benchmark tuab --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/tuab/prepare_manifest.json --out data/bundles/tuab --window-sec 10
pigmark probe   --bundle data/bundles/tuab --mode frozen_linear --balanced --out runs/tuab-t1.json
```

**Cite:** Lopez et al. (2015), Automated Identification of Abnormal Adult EEGs, IEEE SPMB; Obeid & Picone (2016), Front. Neurosci. · Source: NEDC Temple University Hospital
