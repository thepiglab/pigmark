# PhysioNet 64-ch Motor Imagery · `physionet-mi`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/physionet-mi) · [Source ↗](https://physionet.org/content/eegmmidb/1.0.0/)

> Evaluates 108-subject zero-calibration inter-subject motor imagery decoding across a dense 64-channel 10-10 montage.

| | |
| :-- | :-- |
| **Field** | BCI & Neurotech › Motor Imagery |
| **Paradigm** | High-Density 64-ch 4-Class Motor Imagery |
| **Channels · Montage** | `64` · 10-10 (64 ch) |
| **Rate · Window** | `200 Hz` · `3.0–4.0 s` |
| **Target** | 4-cls: Left Fist, Right Fist, Both Fists, Both Feet |
| **Scale** | 48 h · 108 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `Bal. Acc` |
| **Suites** | Open · Full |
| **License · Access** | ODC-By 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Focal contralateral C3/FC3 vs. C4/FC4 mu-band event-related desynchronization
- Bilateral vs. midline Cz somatotopic spatial maps across 64 scalp sensors
- High inter-subject anatomical variability demanding cross-subject alignment

**Pretraining overlap (disclosed):** `REVE: known` · `LaBraM: known` · `EEGPT: known` · *none known:* PEEG, CBraMod, CSBrain

**Run**

```bash
pigmark fetch   --suite full --benchmark physionet-mi --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/physionet-mi/prepare_manifest.json --out data/bundles/physionet-mi --window-sec 4
pigmark probe   --bundle data/bundles/physionet-mi --mode frozen_linear --balanced --out runs/physionet-mi-t1.json
```

**Cite:** Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A General-Purpose Brain-Computer Interface System. IEEE Trans. Biomed. Eng. 51(6):1034-1043. PhysioNet ODC-By 1.0. · Source: PhysioNet / BCI2000
