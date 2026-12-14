# Helsinki Neonatal ICU Seizure · `helsinki`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/helsinki) · [Source ↗](https://zenodo.org/records/4940267)

> Tests transfer of adult-pretrained EEG models to term newborns, where seizures manifest as slow stereotyped 1–4 Hz focal discharges.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Neonatal & Pediatric |
| **Paradigm** | Term Newborn NICU Seizure Detection |
| **Channels · Montage** | `19` · 10-20 Neonatal |
| **Rate · Window** | `200 Hz` · `10 s & Full Rec` |
| **Target** | Binary / Event: Background, Seizure |
| **Scale** | 112 h · 79 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `AUROC / AUPRC` |
| **Suites** | Open · Clinical · Full |
| **License · Access** | CC-BY 4.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Stereotyped slow rhythmic 1–3.5 Hz neonatal focal epileptiform trains
- Repetitive sharp-wave complexes evolving in morphology over central/temporal leads
- Distinction from discontinuous physiologic neonatal sleep background (tracé alternant)

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark helsinki --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/helsinki/prepare_manifest.json --out data/bundles/helsinki --window-sec 10
pigmark probe   --bundle data/bundles/helsinki --mode frozen_linear --balanced --out runs/helsinki-t1.json
```

**Cite:** Stevenson, N. J., Tapani, K., Lauronen, L., & Vanhatalo, S. (2019). A dataset of neonatal EEG recordings with seizure annotations. Scientific Data, 6, 190039. CC-BY 4.0. · Source: Zenodo / Helsinki University Hospital
