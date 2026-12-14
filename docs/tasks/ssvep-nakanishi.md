# Nakanishi 12-Class Sub-Hz SSVEP · `ssvep-nakanishi`

[← PigMark README](../../README.md) · [**▶ Waveforms ↗**](https://thepiglab.github.io/pigmark/#task/ssvep-nakanishi) · [Source ↗](https://github.com/mnakanishi/12JFPM_SSVEP)

> Tests ultra-fine sub-Hz frequency and phase selectivity across 12 flickering visual targets spaced only 0.5 Hz apart (9.25–14.75 Hz).

| | |
| :-- | :-- |
| **Field** | BCI & Neurotech › Visual & Evoked BCI |
| **Paradigm** | 12-Target Joint Frequency-Phase Modulated SSVEP |
| **Channels · Montage** | `8` · Occipital (PO7–O2) |
| **Rate · Window** | `200 Hz` · `4.0 s` |
| **Target** | 12-cls: 9.25 Hz, 9.75 Hz, 10.25 Hz, 10.75 Hz, 11.25 Hz, 11.75 Hz, 12.25 Hz, 12.75 Hz, 13.25 Hz, 13.75 Hz, 14.25 Hz, 14.75 Hz |
| **Scale** | 2.5 h · 10 subjects |
| **Protocols** | Inter-Subj |
| **Primary Metric** | `Bal. Acc` |
| **Suites** | Lite · Open · Full |
| **License · Access** | Public Academic GitHub (No Explicit License) · Open |
| **Explorer Waveform** | 🔷 **Synthetic**: neurophysics-matched illustration (original recordings not redistributed) |

**What models look for**

- Razor-sharp phase-locked steady-state occipital sinusoids spaced by 0.5 Hz
- Coherent 2nd harmonic peaks (18.5–29.5 Hz) boosting SNR over Oz, O1, O2, PO7
- Fine phase coherence preserved across multi-second windows (broken by coarse temporal patching!)

**Pretraining overlap (disclosed):** `REVE: unknown` · *none known:* PEEG, CBraMod, CSBrain, LaBraM, EEGPT

**Run**

```bash
pigmark fetch   --suite full --benchmark ssvep-nakanishi --out data/raw
# prepare_manifest.json lists recordings (path · subject · session · run · label), see README
pigmark prepare --manifest data/raw/ssvep-nakanishi/prepare_manifest.json --out data/bundles/ssvep-nakanishi --window-sec 4
pigmark probe   --bundle data/bundles/ssvep-nakanishi --mode frozen_linear --balanced --out runs/ssvep-nakanishi-t1.json
```

**Cite:** Nakanishi, M., Wang, Y., Wang, Y.-T., & Jung, T.-P. (2015). A Comparison Study of Canonical Correlation Analysis Based Methods for Detecting Steady-State Visual Evoked Potentials. PLoS ONE 10(10):e0140703. · Source: Swartz Center / UCSD (GitHub 12JFPM_SSVEP)
