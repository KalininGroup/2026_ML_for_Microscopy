# TRUST-SCAN

**Uncertainty-aware inpainting and adaptive rescan for AFM / PFM / KPFM / HAADF-STEM images.**
Machine Learning for Microscopy Hackathon 3 (Dec 15-17, 2026), challenge **1.27 "Trust the Fill"**.

Fill missing pixels in scanning-probe and electron-microscopy images, give a calibrated per-pixel uncertainty, and use that uncertainty to decide which scan lines to measure again.

> Work in progress. See [PROYECTO.md](PROYECTO.md) for the full project definition (in Spanish).

## Modules (`src/`)
| Module | Role |
|---|---|
| `data.py` | Loads the challenge datasets through the official scoring client |
| `masks.py` | Synthetic masks of the six missing-data types |
| `evaluate.py` | Local versions of the server metrics |
| `fillers.py` | Classical inpainting methods |
| `bench_fillers.py` | Compares fillers on synthetic holes |

## Run
```bash
python -m venv .venv
.venv/Scripts/pip install numpy scipy scikit-image matplotlib gradio_client scikit-learn
cd src
python fetch_data.py        # downloads the masked data from the scoring server
python bench_fillers.py     # compares the classical fillers
```

## Credits
- Challenge, data and scoring server: Aditya Raghavan and the Kalinin Group, University of Tennessee, Knoxville ([2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy)). `vendor/` holds the official files, MIT licensed.
- Released under the MIT license.

## Results (official scoring server)
| Dataset | n | NRMSE | SSIM | CRPS | Calib. error | Coverage 90% | Unc.-error corr. |
|---|---|---|---|---|---|---|---|
| AFM height | 21 | 0.026 | 0.84 | 0.014 | 0.144 | 0.89 | 0.40 |
| PFM amplitude | 21 | 0.060 | 0.67 | 0.033 | 0.102 | 0.88 | 0.32 |
| AFM topography | 51 | 0.045 | 0.72 | 0.024 | 0.120 | 0.87 | 0.28 |
| KPFM | 10 | 0.065 | 0.62 | 0.036 | 0.084 | 0.85 | 0.16 |
| HAADF-STEM | 19 | 0.091 | 0.66 | 0.053 | 0.097 | 0.87 | 0.08 |

Full write-up: [RESUMEN.md](RESUMEN.md). Rescan curves: `out/rescan_curves.png`.

Reproduce: `python run_m3.py <dataset> --n 12 --check` (calibrate and score), then `python rescan.py` and `python plot_rescan.py`.
Note: this repository was developed with the assistance of Claude (Anthropic).
