# BNCI P300 Visual Speller ERP · `bnci-p300`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/bnci-p300) · [Source ↗](https://bnci-horizon-2020.eu/database/data-sets)

> Detects fast, time-locked parietal P300 oddball deflections in 800 ms epochs — exposing temporal pooling blindness in foundation models.

| | |
| :-- | :-- |
| **Field** | BCI & Neurotech › Visual & Evoked BCI |
| **Paradigm** | Visual Matrix Speller P300 Target Detection |
| **Channels · Montage** | `16` · 10-20 (16 ch) |
| **Rate · Window** | `200 Hz` · `0.8 s` |
| **Target** | Binary: Non-Target, Target (P300) |
| **Scale** | 10 h · 10 subjects |
| **Protocols** | Inter-Subj · Cross-Sess |
| **Primary Metric** | `AUROC / Bal. Acc` |
| **Suites** | Lite · Open · Full |
| **License · Access** | CC BY-NC-ND 4.0 · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Positive centroparietal P300 deflection (+10–20 µV) peaking 300–420 ms post-flash
- Preceding visual P100/N100 response over occipital Oz present on both target and non-target
- Sharp millisecond-level phase alignment across Pz, Cz, and Fz

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark bnci-p300 --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/bnci-p300/prepare_manifest.json --out data/bundles/bnci-p300 --window-sec 0.8
pigmark probe   --bundle data/bundles/bnci-p300 --mode frozen_linear --balanced --out runs/bnci-p300-t1.json
```

**Cite:** Aricò, P., Aloise, F., Schettini, F., Salinari, S., Mattia, D., & Cincotti, F. (2014). Influence of P300 latency jitter on event related potential-based brain–computer interface performance. J. Neural Eng. 11(3):035008. CC BY-NC-ND 4.0. · Source: BNCI Horizon 2020 / IRCCS Fondazione Santa Lucia
