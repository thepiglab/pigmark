# BCIC IV 2b — 3-ch Motor Imagery · `bcic-2b`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/bcic-2b) · [Source ↗](https://bnci-horizon-2020.eu/database/data-sets)

> Tests minimal-channel (only C3, Cz, C4) left/right hand motor imagery transfer across 5 multi-session feedback days.

| | |
| :-- | :-- |
| **Field** | BCI & Neurotech › Motor Imagery |
| **Paradigm** | Low-Channel Binary Motor Imagery (C3, Cz, C4) |
| **Channels · Montage** | `3` · C3, Cz, C4 |
| **Rate · Window** | `200 Hz` · `4.5 s` |
| **Target** | Binary: Left Hand, Right Hand |
| **Scale** | 18 h · 9 subjects |
| **Protocols** | Inter-Subj · Cross-Sess |
| **Primary Metric** | `Bal. Acc / AUROC` |
| **Suites** | Open · Full |
| **License · Access** | CC BY-ND 4.0 (No-Derivatives) · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Direct C3 vs. C4 hemispheric 8–13 Hz mu power lateralization
- Contralateral 18–24 Hz beta desynchronization and post-imagery ERS rebound
- Cross-session drift adaptation (strictly causal EA/AdaBN on 3 electrodes)

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark bcic-2b --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/bcic-2b/prepare_manifest.json --out data/bundles/bcic-2b --window-sec 4.5
pigmark probe   --bundle data/bundles/bcic-2b --mode frozen_linear --balanced --out runs/bcic-2b-t1.json
```

**Cite:** Leeb, R., Lee, F., Keinrath, C., Scherer, R., Bischof, H., & Pfurtscheller, G. (2007). Brain–Computer Communication: Motivation, Aim, and Impact of Exploring a Virtual Apartment. IEEE TNSRE (BNCI 004-2014). CC BY-ND 4.0. · Source: BNCI Horizon 2020 / Graz University of Technology
