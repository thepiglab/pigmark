# TUAR Clinical Artifact Recognition · `tuar`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/tuar) · [Source ↗](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)

> Identifies major non-cerebral clinical artifacts (ocular blinks, muscle EMG, chewing, shivering, electrode pops) to guard downstream clinical pipelines.

| | |
| :-- | :-- |
| **Field** | Sleep & Vigilance › Artifact & QC |
| **Paradigm** | 6-Class Clinical EEG Artifact Quality Control |
| **Channels · Montage** | `19` · 10-20 / TCP Bipolar |
| **Rate · Window** | `200 Hz` · `5 s` |
| **Target** | 6-cls: EYEM, MUSC, CHEW, SHIV, ELPP, Clean |
| **Scale** | 115 h · 213 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `Macro-F1 / Bal. Acc` |
| **Suites** | Full |
| **License · Access** | NEDC TUH EEG Corpus DUA · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Symmetric high-voltage slow frontopolar ocular blinks (EYEM)
- Dense broadband >22 Hz temporal/frontalis myogenic EMG thickening (MUSC)
- Periodic 1–2 Hz rhythmic chewing bursts (CHEW) mimicking focal seizures

**Pretraining overlap (disclosed):** `PEEG: partial_tueg` · `CBraMod: partial_tueg` · `CSBrain: partial_tueg` · `LaBraM: partial_tueg` · *none known:* REVE, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark tuar --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/tuar/prepare_manifest.json --out data/bundles/tuar --window-sec 5
pigmark probe   --bundle data/bundles/tuar --mode frozen_linear --balanced --out runs/tuar-t1.json
```

**Cite:** Hamid, A., Gagliano, K., Rahman, S., Tulin, N., Tchiong, V., Obeid, I., & Picone, J. (2020). The Temple University Artifact Corpus. IEEE SPMB. · Source: NEDC Temple University Hospital
