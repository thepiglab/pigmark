# ADFTD Dementia Biomarker (AD / FTD / CN) · `adftd`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/adftd) · [Source ↗](https://openneuro.org/datasets/ds004504)

> Differentiates Alzheimer's disease, Frontotemporal dementia, and healthy aging from eyes-closed resting EEG spectral slowing and spatial topography.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Neurology & Psychiatry |
| **Paradigm** | 3-Class Neurodegeneration Resting EEG (AD / FTD / Control) |
| **Channels · Montage** | `19` · 10-20 |
| **Rate · Window** | `200 Hz` · `5 s & 3 min` |
| **Target** | 3-cls: Cognitively Normal, Alzheimer's Disease, Frontotemporal Dementia |
| **Scale** | 20 h · 88 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `Bal. Acc / Patient Acc` |
| **Suites** | Lite · Open · Full |
| **License · Access** | CC0 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Crisp ~10 Hz posterior alpha peak over O1/O2 in Cognitively Normal controls
- Diffuse leftward spectral shift into 4–7 Hz theta/delta bands in Alzheimer's (AD)
- Anterior frontotemporal (F3/F4/T3/T4) slowing topography distinguishing FTD from global AD

**Pretraining overlap (disclosed):** `REVE: known` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark adftd --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/adftd/prepare_manifest.json --out data/bundles/adftd --window-sec 5
pigmark probe   --bundle data/bundles/adftd --mode frozen_linear --balanced --out runs/adftd-t1.json
```

**Cite:** Miltiadous, A., Tzimourta, K. D., Afrantou, T., et al. (2023). A Dataset of Scalp EEG Recordings of Alzheimer's Disease, Frontotemporal Dementia and Healthy Subjects from Routine EEG. Data, 8(6), 95. CC0 1.0. · Source: OpenNeuro ds004504 / AHEPA University Hospital
