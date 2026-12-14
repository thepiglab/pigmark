# BCIC IV 2a — 4-Class Motor Imagery · `bcic-2a`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/bcic-2a) · [Source ↗](https://bnci-horizon-2020.eu/database/data-sets)

> Decodes 4 imagined limb movements from contralateral sensorimotor mu/beta spatial covariance across both unseen-subject and cross-session protocols.

| | |
| :-- | :-- |
| **Field** | BCI & Neurotech › Motor Imagery |
| **Paradigm** | 4-Class Sensorimotor Imagery (LH / RH / Feet / Tongue) |
| **Channels · Montage** | `22` · 10-20 Sensorimotor |
| **Rate · Window** | `200 Hz` · `4.0 s` |
| **Target** | 4-cls: Left Hand, Right Hand, Feet, Tongue |
| **Scale** | 12 h · 9 subjects |
| **Protocols** | Inter-Subj · Cross-Sess |
| **Primary Metric** | `Bal. Acc / Kappa` |
| **Suites** | Lite · Open · Full |
| **License · Access** | CC BY-ND 4.0 (No-Derivatives) · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Contralateral 8–13 Hz mu-rhythm ERD over C4 (Left Hand) vs. C3 (Right Hand)
- Midline vertex Cz mu attenuation plus 18–25 Hz post-imagery beta rebound (Feet)
- Spatial covariance patterns across 22 central/parietal channels (rewarding SPD & coordinate models)

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark bcic-2a --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/bcic-2a/prepare_manifest.json --out data/bundles/bcic-2a --window-sec 4
pigmark probe   --bundle data/bundles/bcic-2a --mode frozen_linear --balanced --out runs/bcic-2a-t1.json
```

**Cite:** Brunner, C., Leeb, R., Müller-Putz, G., Schlögl, A., & Pfurtscheller, G. (2008). BCI Competition 2008 – Graz data set A (BNCI 001-2014). CC BY-ND 4.0. · Source: BNCI Horizon 2020 / Graz University of Technology
