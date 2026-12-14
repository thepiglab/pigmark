# TUEV Epileptiform Event Morphology · `tuev`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/tuev) · [Source ↗](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)

> Distinguishes brief transient epileptiform discharges (SPSW, GPED, PLED) from ocular/technical artifacts and clinical background.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Epilepsy & Seizure |
| **Paradigm** | 6-Class Clinical Epileptiform Event Detection |
| **Channels · Montage** | `19` · 10-20 / TCP Bipolar |
| **Rate · Window** | `200 Hz` · `5 s` |
| **Target** | 6-cls: SPSW, GPED, PLED, EYEM, ARTF, BCKG |
| **Scale** | 120 h · 448 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `Bal. Acc / Macro-F1` |
| **Suites** | Clinical · Full |
| **License · Access** | NEDC TUH EEG Corpus DUA · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Sharp 3 Hz spike-and-slow-wave (SPSW) bursts (<70 ms spike + dome slow wave)
- Periodic generalized (GPED) vs. focal lateralized (PLED) epileptiform discharges
- Frontopolar eye-blink (EYEM) and high-frequency technical artifacts (ARTF)

**Pretraining overlap (disclosed):** `PEEG: partial_tueg` · `CBraMod: partial_tueg` · `CSBrain: partial_tueg` · `LaBraM: partial_tueg` · `EEGPT: partial_tueg` · *none known:* REVE

**Run**

```bash
pigmark fetch   --suite full --benchmark tuev --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/tuev/prepare_manifest.json --out data/bundles/tuev --window-sec 5
pigmark probe   --bundle data/bundles/tuev --mode frozen_linear --balanced --out runs/tuev-t1.json
```

**Cite:** Harati et al. (2015), Improved EEG Event Classification Using Differential Energy, IEEE SPMB; Obeid & Picone (2016), Front. Neurosci. · Source: NEDC Temple University Hospital
