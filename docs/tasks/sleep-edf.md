# Sleep-EDF Expanded (2-ch Staging) · `sleep-edf`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/sleep-edf) · [Source ↗](https://physionet.org/content/sleep-edfx/1.0.0/)

> Scores 30-second epochs and full-night sleep hypnogram trajectories across Wake, N1, N2, N3, and REM using minimal 2-channel PSG.

| | |
| :-- | :-- |
| **Field** | Sleep & Vigilance › Sleep Staging |
| **Paradigm** | 5-Stage AASM Sleep Staging (2 Bipolar Channels) |
| **Channels · Montage** | `2` · Bipolar FPZ-CZ, PZ-OZ |
| **Rate · Window** | `200 Hz` · `30 s & Full Night` |
| **Target** | 5-cls: W, N1, N2, N3, REM |
| **Scale** | 1,560 h · 78 subjects |
| **Protocols** | Inter-Subj · Continuous |
| **Primary Metric** | `Macro-F1 / Bal. Acc` |
| **Suites** | Lite · Open · Full |
| **License · Access** | ODC-By 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Occipital 8–12 Hz alpha rhythm during Wake (W) on PZ-OZ
- Thalamocortical 12–15 Hz sleep spindles and biphasic K-complexes defining N2
- High-amplitude (>75 µV) synchronized 0.5–2.5 Hz slow-wave delta defining N3

**Pretraining overlap (disclosed):** `REVE: known` · `EEGPT: known` · *none known:* PEEG, CBraMod, CSBrain, LaBraM

**Run**

```bash
pigmark fetch   --suite full --benchmark sleep-edf --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/sleep-edf/prepare_manifest.json --out data/bundles/sleep-edf --window-sec 30
pigmark probe   --bundle data/bundles/sleep-edf --mode frozen_linear --balanced --out runs/sleep-edf-t1.json
```

**Cite:** Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberye, J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback loop. IEEE Trans. Biomed. Eng. 47(9):1185-1194. PhysioNet ODC-By 1.0. · Source: PhysioNet / Sleep-EDFX
