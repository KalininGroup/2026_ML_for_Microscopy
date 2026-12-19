# Fast, self-calibrated 3D tip–sample potential mapping (Hackathon 3 · Challenge 3.5)

**English** | [中文](README_CN.md)

Reconstruct the quantitative tip–sample potential energy U(x, y, z) of a CoPc molecule from the
[TipVoxel](https://github.com/yunusedogan/TipVoxel) dynamic AFM simulator in ~25 s of simulated
measurement time, with a data-only 95 % confidence band and a separation of the tip-apex and
bulk-tip contributions.

**Overview figure:** [reports/overview/overview.png](reports/overview/overview.png)

![overview](reports/overview/overview.png)

## Headline results (25.6 s simulated budget, single CoPc dataset + one synthetic sample)

| | Classic baseline | This work |
|---|---:|---:|
| Potential RMSE vs smoothed dense reference | 2.87 meV | **0.58 meV** (12.8 s: 0.85) |
| Same, with 0.01 Å/s Z drift and 0.01 Hz read noise | – | **0.76 meV** |
| 95 % whole-curve confidence band, no reference used | – | ±3–5 meV, 100 % coverage in 14/14 tests |
| Apex/bulk split error (synthetic, known truth) | 37–87 meV (corner median) | ~1 meV |
| Inversion error vs analytic truth (synthetic) | 10.8 meV (textbook Sader–Jarvis) | 0.0003 meV |

## Quick start

Python 3.12. From a fresh clone:

```bash
git submodule update --init --recursive
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt      # Linux/macOS: .venv/bin/python
curl -fL https://zenodo.org/records/25105350/files/CoPc_Current_FrequencyShift_clean.h5 \
     -o TipVoxel/CoPc_Current_FrequencyShift_clean.h5
python -m unittest discover                       # 87 tests, a few seconds
python src/pipeline.py --budget 25.6 --grid 16 32 --drift 0.01 --noise 0.01 --absolute
```

The first run builds a ~1.9 GB reference cache in `.cache/` (used **only** for scoring).
Each run writes `results/pipeline-<timestamp>/` with `fields.npz` (U, apex part, bulk part, apex
uncertainty, current map, all readings), `metrics.json` and `summary.png`.

## What `pipeline.py` does

Steps 1–7 use only the simulator's public readings; reference volumes are read afterwards for scoring.

1. **Current prescan** – settle to z = 0 and raster 64×64 tunnelling-current reads at 0.1 ms (the current has no instrument lag).
2. **Current–height calibration** – per-site ln I(z) at 64 sites, z = 0…1.2 Å.
3. **Settled, short-dwell Δf scan** – 16 quadratic layers, top-down; the Z stage is allowed to settle only at layer changes; each site is read three times and the cantilever/PLL dynamics give the equilibrium Δf (`transient.py`).
4. **Drift gauge** – re-read the 64 current sites, invert each site's ln I(z) → drift rate → corrected heights (`drift_study.py`).
5. **Height-aware GP** – per-layer Matérn GP whose prior allows long lengths/large noise far from the surface (`gp_xy.py`, variant `wide`); PCHIP along z. Without noise the gain over plain interpolation is modest (most of the accuracy comes from the extra sites); with read noise it is the key step, because a plain GP fits far-field noise as structure and the z integral accumulates it (25.6 s, 16×32: 1.18 → 0.78 meV at 0.01 Hz, 4.76 → 1.31 meV at 0.05 Hz; `reports/noise`). The GP variance is also the starting point of the confidence band.
6. **Inversion** – Sader–Jarvis (`physics.py`); with `--absolute`, an exponential Δf tail beyond 30 Å plus forward-model iteration removes the SJ bias (`bulk_model.tail_invert`, `inversion.py`).
7. **Apex/bulk split and confidence** – bulk tip fitted on the lowest-current pixels (`apex_bulk.py`); data-only 95 % band from cross-layer correlated Monte Carlo + length floor + Z-interpolation term (`confidence.robust_band`).

## Repository map

```
src/        all code: the pipeline, its building blocks and the per-stage study scripts
tests/      87 unit tests (python -m unittest discover, from the repository root)
reports/    one folder per development stage: README, figures, data CSVs
docs/       development log, status, physics notes, environment setup
TipVoxel/   simulator (git submodule, upstream)
```

Main files in `src/`:

| Path | Content |
|---|---|
| `src/pipeline.py` | end-to-end experiment, scoring, figure |
| `src/transient.py`, `src/density_scan.py` | short-dwell inversion, settled layer schedule |
| `src/gp_xy.py`, `src/layered.py` | per-layer GP, reconstruction, scoring targets |
| `src/physics.py`, `src/inversion.py`, `src/bulk_model.py` | SJ inversion, forward-model correction, far-tail and bulk models |
| `src/apex_bulk.py` | apex/bulk separation |
| `src/drift_study.py` | current gauge for Z drift |
| `src/confidence.py` | self-calibrated confidence bands |
| `src/synthetic_sample.py` | synthetic sample with analytic truth for end-to-end validation |
| `reports/<stage>/README.md` | one report per development stage, with data CSVs and reproduction commands |
| `README_CN.md` | Chinese version of this README |
| [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md), [`docs/STATUS.md`](docs/STATUS.md) | full development log (Chinese originals: `*_CN.md`) |

Modules in `src/` import each other by flat name; run scripts as `python src/<name>.py` from the repository root.

Stage reports (Chinese, with English figures and tables): baseline `joint`, GP and active sampling `active`,
transient inversion `transient`, dense XY `density`, error floor `floor`, current prescan `prescan`, read noise
`noise`, apex/bulk `apex_bulk`, drift `drift`, end-to-end `pipeline`, allocation `allocation` (not adopted),
synthetic sample `synthetic`, self-calibration `selfcal`, precision stopping `precision`, bulk model `bulk_model`,
inversion fix `inversion`, footprint prior `footprint`, robust band `holdout`.

## Scoring and honesty notes

- The dense CoPc reference is the same SJ inversion of the dense data, not independent truth. Its pixel-scale texture, correlated along z, contributes ~4.7 meV that no sparse method can predict, so we report a 2-pixel smoothed target alongside the original (original metric: classic 5.59 → ours 4.84 meV).
- Single real dataset; a synthetic sample with analytic truth is the independent check. The read-noise model is assumed, drift is constant velocity, current noise is not modelled.
- Tried and not adopted: GP-driven active XY selection, 3D GP, coarse-scan allocation, current as GP covariate. A scan-until-precision loop reaches a 4 meV target in 4–13 s; tighter targets are not reliable yet.
