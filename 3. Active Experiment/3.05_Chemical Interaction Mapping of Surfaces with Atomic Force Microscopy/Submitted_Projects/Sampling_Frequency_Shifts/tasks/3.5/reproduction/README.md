# 3.5 · Recorded-result replay (CoPc frequency-shift interpolation only)

<!-- release-reference -->
[Equal-budget interpolation code](../research/public-1217/equal.py) · [Grid-offset checks](../research/public-1217/review.py) · [Saved comparison](replay.py)

**Scope:** Frequency-shift (`df(z)`) height-schedule interpolation on **one** cleaned CoPc 3D scan (`40,000` lateral pixels, `31` heights per pixel = `1,240,000` measurements per arm). Near-surface power-1.5 PCHIP spacing lowers full-grid RMSE from `0.033650 Hz` (uniform PCHIP baseline) to `0.012840 Hz` on offset 0 (`2.621x`), and by `2.67x–3.43x` (`2.665`, `2.951`, `3.428`) across three shifted subgrids (offsets `1`, `5`, `9`). The hybrid SVD+ridge candidate (`0.053045 Hz`) loses to both PCHIP arms.

**Strict negative scope (preserved):**
- **Interpolation gains ONLY — no energy accuracy claim.** The `contrast_rel_l2` column is a laterally demeaned double trapezoidal integral of `df(z)` compared against the same transform of the cleaned cube; any laterally constant height-dependent signal vanishes, and apex + `g` vs bulk - `g` remain mathematically indistinguishable.
- **No apex vs bulk separation**, no calibrated potential-energy truth, and no uncertainty coverage.
- **No 10x RMSE gain** (`2.62x–3.43x` across the four grids) and **no universal height improvement**: power-1.5 worsens `195`, `193`, and `194` of `300` individual heights (and `6` of `10` depth bands: indices `3, 4, 6, 7, 8, 9`, worst ratio `~168x` near `29 Å`) despite lower aggregate RMSE because the first `3 Å` hold `97.5%–97.8%` of uniform squared error.
- **Single cleaned scan only:** shifted grids check height-placement sensitivity on the same scan, not independent specimens. Raw corner noise (`sigma_med`) does not bound cleaned interpolation residuals (`common_missing_rmse / sigma_med = 0.271–0.352`). No acquisition-time comparison (`1,240,000` values per arm).

## Offline check (no external data or third-party packages)

Requires Python 3.10+ (standard library only). Works from any working directory, including under `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

`replay.py` verifies the SHA-256 digests of `evidence.csv` (9 arm-by-offset rows) and `band_rmse.csv` (30 depth-band rows), checks equal budgets and common-missing counts, verifies `sqrt(mean(band_rmse^2)) == rmse_hz` to `1e-12` on every shifted arm, recalculates all headline ratios and degraded depth bands, confirms the hybrid SVD baseline loss, and prints `PASS 3.5 ...`.

## Deeper rerun with the public cleaned HDF5 input

Run in an isolated copy outside Git with Python 3.11+, `numpy`, `scipy`, and `h5py` (stock `h5py` bundles LZF filter 32000; no extra plugin required). Supply the external public cleaned CoPc HDF5 file from Zenodo record `25105350`:

| Input | Size (bytes) | SHA-256 | Source |
|---|---:|---|---|
| `CoPc_Current_FrequencyShift_clean.h5` | 286,240,479 | `441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398` | `https://zenodo.org/records/25105350` |

From the task root (`tasks/3.5/`):

```sh
python3 research/public-1217/equal.py /path/to/CoPc_Current_FrequencyShift_clean.h5
python3 research/public-1217/review.py /path/to/CoPc_Current_FrequencyShift_clean.h5 1 5 9
```

`equal.py` checks the HDF5 SHA-256 and reproduces offset 0 (`uniform`, `near_surface`/power-1.5, and `candidate`/hybrid SVD). `review.py` reproduces offsets `1`, `5`, and `9` with an independent Fritsch–Carlson PCHIP implementation cross-checked against `scipy.interpolate.PchipInterpolator` (`max_abs <= 2.66e-15 Hz`).

## Immutable original sources and SHA-256 digests

Compact files in this folder (`evidence.csv`, `band_rmse.csv`) are derived solely from the tracked JSON receipts in commit `4c8fc35` (unchanged since `34adb06` / `e104bcf`):

| File | Role | SHA-256 |
|---|---|---|
| `tasks/3.5/research/public-1217/evidence.json` | Immutable offset-0 receipt (`34adb06`) | `0be0d71157a16a75fd446e58bbdc88090e2cdd660dd902704210dcf3b00da88e` |
| `tasks/3.5/research/public-1217/review.json` | Immutable shifted-grid receipt (`e104bcf`) | `79f0a745238033b23c2584ed7a694ddc20f21c5642df5ba33c3b4e5d4e077312` |
| `tasks/3.5/research/public-1217/equal.py` | Existing offset-0 script | `c4864248f4c70e86e9989fd9556dd6e9514ecae3404d6087bf3993e7afc9a526` |
| `tasks/3.5/research/public-1217/review.py` | Existing shifted-grid script | `c7a9189214d13725f329432a6462d89c8f2cec581ad6245096cfdd815f091e96` |
| `evidence.csv` | Compact public-safe summary table (9 rows, LF) | `51c881503e9b881623bcd1e0de841e77090cd9f971bb000bcbf5612f943bed4c` |
| `band_rmse.csv` | Compact public-safe depth-band table (30 rows, LF) | `87c0db77e559f10e9a9d75eb3e6aff5eafed0fa2a3efc3d79ed3d510c7abfd15` |

No raw HDF5 data, private files, model checkpoints, or local paths are included.
