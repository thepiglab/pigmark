# TUSZ Adult Hospital Seizure Detection · `tusz`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/tusz) · [Source ↗](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)

> Detects focal and generalized electrographic seizures across long hospital recordings under strict clinical False Alarms per 24 Hours (FA/24h) budgets.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Epilepsy & Seizure |
| **Paradigm** | Adult Continuous Hospital Seizure Detection |
| **Channels · Montage** | `19` · 10-20 / TCP Bipolar |
| **Rate · Window** | `200 Hz` · `10 s & Full Rec` |
| **Target** | Binary / Event: Background, Seizure |
| **Scale** | 1,480 h · 675 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / Sens@FA/24h` |
| **Suites** | Clinical · Full |
| **License · Access** | NEDC TUH EEG Corpus DUA · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Abrupt low-voltage fast recruiting onset evolving into rhythmic spike-waves
- Spatiotemporal frequency evolution and progressive amplitude buildup
- Rejection of rhythmic chewing, movement, and ICU electrode pop mimics

**Pretraining overlap (disclosed):** `PEEG: partial_tueg` · `CBraMod: partial_tueg` · `CSBrain: partial_tueg` · `LaBraM: partial_tueg` · *none known:* REVE, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark tusz --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/tusz/prepare_manifest.json --out data/bundles/tusz --window-sec 10
pigmark probe   --bundle data/bundles/tusz --mode frozen_linear --balanced --out runs/tusz-t1.json
```

**Cite:** Shah et al. (2018), The Temple University Hospital Seizure Detection Corpus, Front. Neuroinform. 12:83. · Source: NEDC Temple University Hospital
