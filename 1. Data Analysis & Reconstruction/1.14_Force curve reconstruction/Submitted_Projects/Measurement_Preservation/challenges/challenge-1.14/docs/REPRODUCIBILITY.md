# Reproducibility — Challenge 1.14

## Environment
- Windows x64, Python 3.11.9 (isolated venv `G:\michack-afm\.venv`), NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, matplotlib 3.11.2, Pillow 13.0.0, h5py 3.16.0, NSFopen 2.5.1, pytest 9.2.0, nbformat 5.11.1, nbclient 0.11.0, shared `afm-nhf-io` 0.1.0. Pinned in `requirements.txt`.
- No network access is needed after datasets are downloaded.

## Dataset placement
Put the 9 official NHF files in `G:\michack-afm\datasets\1.14` (or pass `--data-dir`). The downloader used is `../execution-tracking/download_dataset.py` (reads official public Drive file IDs from `inventory-raw.json`; skips complete files, verifies exact byte size). Expected total 4,947,850,798 bytes. If files are absent, real-data tests skip cleanly; synthetic tests still run.

## Commands (PowerShell)
```powershell
Set-Location G:\michack-afm\challenge-1.14
$py = "G:\michack-afm\.venv\Scripts\python.exe"
& $py -m pytest tests -q
& $py run.py --describe
& $py run.py --all --no-resume          # full evaluation (~14 min on this 8-logical-core machine) + figures
& $py run.py --figures-only             # regenerate all 24 figure artifacts + source data from saved results
& $py scripts\validate_figures.py       # writes figures/FIGURE-MANIFEST.csv + results/figure_validation.json
```
Resume mode (`run.py --all` without `--no-resume`) reuses per-file cache only when config hash (SHA-256 of JSON config), file name and byte size match (`results/raw/Fxx_done.json`).

## Determinism
- All sampling is deterministic: evenly spaced chunks, fixed band boundaries, `np.linspace` uniform masks, deterministic QR pivoting and eigendecomposition sign convention.
- No random number generator affects the protocol (`random_seed` is recorded for completeness only).
- Exact file checksums (SHA-256) are recorded in `results/eval_metadata.json`.

## What each artifact proves
| Artifact | Provenance |
|---|---|
| `results/eval_strata.csv` | One row per file × direction × fold × fraction × sampling × method (9×2×4×4×2×4 = 2,304 rows) with counts, errors, runtimes, selected PCA hyperparameters |
| `results/summary_method.csv` | Pooled across 72 strata per condition; source for Figs. 3–5 and result tables |
| `results/pca_hyperparameters.csv` | Selected rank/ridge, validation RMSE, mask indices, explained variance for every stratum/fraction/mask |
| `results/paired_comparisons_strata.csv` / `paired_comparisons.csv` | Paired win counts on identical test curves |
| `results/per_curve_representative.csv` | Per-curve metrics and measurement pairs for F01 Forward test curves (source of Fig. 4 parity panels) |
| `results/failure_cases.csv` / `failure_curves.npz` | Worst held-out curve per stratum/bucket (source of Fig. 6) |
| `figures/source_data/*.csv` | Plot-ready data underlying each figure; checked numerically by `scripts/validate_figures.py` |
| `results/figure_validation.json`, `figures/FIGURE-MANIFEST.csv` | Format/DPI/vector/font/numeric checks and artifact checksums |

## Test inventory
`tests/test_sampling.py` (mask counts, endpoints, determinism, training-only signature/targeting), `tests/test_models.py` (PCA exact low-rank recovery, prediction only uses retained samples, linear exactness, PCHIP/cubic interpolation at observed points, validation-only hyperparameter selection), `tests/test_metrics.py` (peak/adhesion definitions, zero/known error values), `tests/test_data_split.py` (band coverage, deterministic non-overlapping chunks, disjoint train/validation, held-out band isolation), `tests/test_real_data.py` (real F01 curve block, nN scale, PCA reconstruction finite).
