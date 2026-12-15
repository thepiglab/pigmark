# Cork Neonatal HIE Severity Grading · `cork-hie`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/cork-hie) · [Source ↗](https://zenodo.org/records/7477575)

> Grades hypoxic-ischaemic encephalopathy severity from continuous healthy newborn background to burst-suppression and isoelectric inactivity — a key test of amplitude preservation.

| | |
| :-- | :-- |
| **Field** | Clinical & ICU › Neonatal & Pediatric |
| **Paradigm** | 4-Grade Hypoxic-Ischaemic Encephalopathy Background Grading |
| **Channels · Montage** | `9` · Neonatal 9-ch |
| **Rate · Window** | `200 Hz` · `30 s–5 min` |
| **Target** | 4-cls: Normal/Mild (G1), Moderate (G2), Severe (G3), Inactive (G4) |
| **Scale** | 169 h · 53 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `Bal. Acc / QWK` |
| **Suites** | Lite · Open · Clinical · Full |
| **License · Access** | CC-BY 4.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Continuous >25 µV mixed-frequency neonatal activity (Grade 1 Normal/Mild)
- Discontinuous high-amplitude bursts separated by <10 µV inter-burst suppression (Grade 3)
- Globally suppressed near-isoelectric tracing <10 µV (Grade 4 Inactive — destroyed by naive z-scoring!)

**Pretraining overlap (disclosed):** none flagged · *none known:* PEEG, REVE, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark cork-hie --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/cork-hie/prepare_manifest.json --out data/bundles/cork-hie --window-sec 30
pigmark probe   --bundle data/bundles/cork-hie --mode frozen_linear --balanced --out runs/cork-hie-t1.json
```

**Cite:** O'Toole, J. M., Mathieson, S. R., Raurale, S. A., Magarelli, F., Marnane, W. P., Lightbody, G., & Boylan, G. B. (2023). Neonatal EEG graded for severity of background abnormalities in hypoxic-ischaemic encephalopathy. Scientific Data, 10, 129. CC-BY 4.0. · Source: Zenodo / Cork University Maternity Hospital
