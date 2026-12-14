# ERP-CORE Canonical Cognitive ERPs · `erp-core`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/erp-core) · [Source ↗](https://osf.io/thsqg/)

> Probes millisecond-precision cognitive neuroscience across 5 gold-standard ERP paradigms: P3b oddball, N170 faces, MMN auditory deviance, ERN error monitoring, and LRP motor prep.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Cognitive ERPs |
| **Paradigm** | 5 Canonical Cognitive ERP Components (P3, N170, MMN, ERN, LRP) |
| **Channels · Montage** | `30` · 10-20 (30 ch) |
| **Rate · Window** | `200 Hz` · `0.8–1.0 s` |
| **Target** | Binary (×5): Standard / Control, Target / Condition (×5 ERPs) |
| **Scale** | 40 h · 40 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `AUROC / Bal. Acc` |
| **Suites** | Lite · Open · Full |
| **License · Access** | CC BY-SA 4.0 · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Parietal P3b positivity (~380 ms on Pz) for rare oddball targets
- Sharp occipitotemporal N170 negativity (~170 ms on PO8) for face perception
- Ultra-fast frontocentral ERN negativity (<100 ms on FCz) immediately after motor errors

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark erp-core --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/erp-core/prepare_manifest.json --out data/bundles/erp-core --window-sec 1
pigmark probe   --bundle data/bundles/erp-core --mode frozen_linear --balanced --out runs/erp-core-t1.json
```

**Cite:** Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open resource for human event-related potential research. NeuroImage, 225, 117465. CC BY-SA 4.0. · Source: OSF / UC Davis Center for Mind & Brain
