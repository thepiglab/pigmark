# NMT Non-US Hospital Triage · `nmt-abnormal`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/nmt-abnormal) · [Source ↗](https://dll.seecs.nust.edu.pk/downloads/)

> Tests geographic, demographic, and amplifier generalization for abnormal clinical EEG triage outside North American TUH cohorts.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Clinical Triage |
| **Paradigm** | Cross-Geography Hospital Normal vs. Pathological Triage |
| **Channels · Montage** | `19` · 10-20 |
| **Rate · Window** | `200 Hz` · `10 s` |
| **Target** | Binary: Normal, Abnormal |
| **Scale** | 625 h · 1,073 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `AUROC / Bal. Acc` |
| **Suites** | Clinical · Full |
| **License · Access** | NMT Clinical Academic Terms (No Redistribution) · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Symmetric waking posterior dominant rhythm (8–12 Hz) in normal recordings
- Diffuse encephalopathic delta/theta slowing disrupting background organization
- Paroxysmal interictal epileptiform spike-and-wave bursts on routine 19-ch clinical caps

**Pretraining overlap (disclosed):** none flagged · *none known:* PEEG, REVE, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark nmt-abnormal --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/nmt-abnormal/prepare_manifest.json --out data/bundles/nmt-abnormal --window-sec 10
pigmark probe   --bundle data/bundles/nmt-abnormal --mode frozen_linear --balanced --out runs/nmt-abnormal-t1.json
```

**Cite:** Khan, H. A., Ul Ain, R., Kamboh, A. M., Butt, H. T., Shafait, S., Alamgir, W., Stricker, D., & Shafait, F. (2022). The NMT Scalp EEG Dataset. Front. Neurosci. 15:755817. · Source: NUST Deep Learning Lab / NMT Hospital
