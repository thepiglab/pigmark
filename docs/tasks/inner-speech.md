# Inner Speech 128-ch HD-EEG · `inner-speech`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/inner-speech) · [Source ↗](https://openneuro.org/datasets/ds003626)

> Challenges spatial scaling on 128-channel BioSemi HD-EEG to decode subtle covert internal speech commands ('Up', 'Down', 'Right', 'Left').

| | |
| :-- | :-- |
| **Field** | BCI & Neurotech › Speech & Language |
| **Paradigm** | 4-Command Covert Imagined Speech (BioSemi 128-ch) |
| **Channels · Montage** | `128` · BioSemi ABC-128 |
| **Rate · Window** | `200 Hz` · `2.5 s` |
| **Target** | 4-cls: Up, Down, Right, Left |
| **Scale** | 15 h · 10 subjects |
| **Protocols** | Inter-Subj · Cross-Sess |
| **Primary Metric** | `Bal. Acc` |
| **Suites** | Open · Full |
| **License · Access** | CC0 1.0 · Open |
| **Explorer Waveform** | 🟢 **Real**: de-identified excerpt taken from the **train split only** |

**What models look for**

- Distributed alpha/beta/low-gamma modulation over left perisylvian language leads
- Subtle covert articulatory motor-planning dynamics on high-density BioSemi coordinates
- Spatial scaling stress test where quadratic 128-ch channel attention becomes expensive

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark inner-speech --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/inner-speech/prepare_manifest.json --out data/bundles/inner-speech --window-sec 2.5
pigmark probe   --bundle data/bundles/inner-speech --mode frozen_linear --balanced --out runs/inner-speech-t1.json
```

**Cite:** Nieto, N., Peterson, V., Rufiner, H. L., Kamienkowski, J. E., & Spies, R. (2022). Thinking out loud, an open-access EEG-based BCI dataset for inner speech recognition. Scientific Data, 9, 52. CC0 1.0. · Source: OpenNeuro ds003626 / UNL & CONICET
