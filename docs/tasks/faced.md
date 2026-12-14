# FACED 9-Class Affective Emotion · `faced`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/faced) · [Source ↗](https://www.synapse.org/Synapse:syn50614194)

> Decodes 9 discrete positive, negative, and neutral affective states across 123 subjects watching naturalistic emotional film clips.

| | |
| :-- | :-- |
| **Field** | Cognitive & Biomarkers › Affective & Perception |
| **Paradigm** | Fine-Grained 9-Emotion Affective Video Decoding |
| **Channels · Montage** | `30` · 10-10 (30 ch) |
| **Rate · Window** | `200 Hz` · `10 s` |
| **Target** | 9-cls: Anger, Disgust, Fear, Sadness, Neutral, Amusement, Inspiration, Joy, Tenderness |
| **Scale** | 62 h · 123 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `Bal. Acc` |
| **Suites** | Lite · Full |
| **License · Access** | Tsinghua Academic DUA (Synapse syn50614194) · DUA / Terms |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Frontal alpha asymmetry (F3 vs. F4) encoding positive approach vs. negative withdrawal valence
- High-arousal 30–45 Hz frontal/temporal low-gamma synchronization
- Midline frontal theta (4–7 Hz) modulation during intense emotional processing

**Pretraining overlap (disclosed):** none flagged · *none known:* PEEG, REVE, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark faced --out data/raw --dua-dir /path/to/dua
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/faced/prepare_manifest.json --out data/bundles/faced --window-sec 10
pigmark probe   --bundle data/bundles/faced --mode frozen_linear --balanced --out runs/faced-t1.json
```

**Cite:** Chen, J., Wang, X., Huang, C., Hu, X., Shen, X., & Zhang, D. (2023). A large finer-grained affective computing EEG dataset. Scientific Data, 10, 740. · Source: Synapse syn50614194 / Tsinghua University
