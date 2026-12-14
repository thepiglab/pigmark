# THINGS-EEG2 Visual Object Decoding · `things-eeg`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/things-eeg) · [Source ↗](https://osf.io/3jk45/)

> Evaluates high-resolution visual perceptual representations by retrieving exact image concepts among 200 unseen object categories from 1 s 64-ch RSVP EEG.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Affective & Perception |
| **Paradigm** | 200-Way Rapid Visual Object Retrieval (64 ch) |
| **Channels · Montage** | `64` · 10-10 (64 ch) |
| **Rate · Window** | `200 Hz` · `1.0 s` |
| **Target** | 200-way retrieval: 200 Held-Out Visual Object Concepts |
| **Scale** | 80 h · 10 subjects |
| **Protocols** | Cross-Sess · Inter-Subj |
| **Primary Metric** | `Top-1 / Top-5 Acc` |
| **Suites** | Open · Full |
| **License · Access** | CC-BY 4.0 (OSF THINGS-EEG2) · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Retinotopic early visual P100 (~100 ms) over primary occipital Oz/O1/O2
- Ventral-stream categorical N170/P220 waves (150–250 ms) over lateral occipitotemporal PO8
- Fine-grained spatiotemporal evoked trajectories aligning with vision-language embeddings

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark things-eeg --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/things-eeg/prepare_manifest.json --out data/bundles/things-eeg --window-sec 1
pigmark probe   --bundle data/bundles/things-eeg --mode frozen_linear --balanced --out runs/things-eeg-t1.json
```

**Cite:** Gifford, A. T., Dwivedi, K., Roig, G., & Cichy, R. M. (2022). A large and rich EEG dataset for modeling human visual object recognition. NeuroImage, 264, 119754. CC-BY 4.0. · Source: OSF 3jk45 / Gifford et al.
