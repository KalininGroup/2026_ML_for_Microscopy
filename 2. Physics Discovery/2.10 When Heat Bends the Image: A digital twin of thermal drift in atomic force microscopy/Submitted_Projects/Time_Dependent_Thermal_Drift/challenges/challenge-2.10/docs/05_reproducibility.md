# Reproducibility Guide — Challenge 2.10 (team MTC)

**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy  
**Working directory:** `G:\michack-afm\challenge-2.10\`  
**Status:** all results and figures in this repository were produced by the commands below using the existing virtual environment. No network access, paid API/model, or extra package installation is required.

---

## 1. Environment

Existing virtual environment used for every execution:

```
G:\michack-afm\.venv\Scripts\python.exe
Python 3.11.9
numpy 2.4.6
scipy 1.17.1
matplotlib 3.11.2
pandas 3.1.2
Pillow 13.0.0
pypdf 7.4.0
pytest 9.2.0
```

Optional notebook execution tools already present in the same environment: `nbformat 5.11.1`, `nbclient 0.11.0`, `ipykernel 7.4.0`, `jupyter-core 5.9.1`, `jupyter-client 8.10.0`. Pinned core/test requirements are in `requirements.txt`; no packages were installed or upgraded during this work.

---

## 2. One-command full reproduction

From the project root:

```powershell
cd G:\michack-afm\challenge-2.10
& 'G:\michack-afm\.venv\Scripts\python.exe' run.py --all
```

`run.py --all` performs, in order:

1. Load `configs/model.json`, `configs/programmes/nominal.json`, `heldout.json`, programme sweep files, `configs/sweeps.json`, `configs/scan*.json`.
2. Run nominal simulation (`results/nominal_timeseries.csv`, `nominal_sensors.csv`, `nominal_summary.json`, `nominal_scan_metadata.json`).
3. Run held-out simulation from the separate programme file (`results/heldout_*`).
4. Run heating-rate (3 conditions) and hold-duration (4 conditions) sweeps (`results/sweep_heating_rate_metrics.csv`, `sweep_hold_duration_metrics.csv`, `scenario_metrics.csv`).
5. Run validation suite (`results/validation_summary.json`).
6. Write plot-ready figure source data (`results/figure_data/`, 18 files).
7. Generate all 9 figures in PNG/TIFF/PDF/SVG (`figures/`), preview images (`results/figure_previews/`), `figures/FIGURE-MANIFEST.csv`, `results/figure_validation.json`, `results/figure_font_status.json`, `figures/FIGURE-VALIDATION-REPORT.md`.
8. Write `results/provenance.json` and `results/run_key_results.json`.

Expected console summary (actual values from the verified run):

```
Challenge 2.10 digital twin - full pipeline complete
Nominal: peak |dx|=0.2140 um, |dy|=0.1644 um, |dz|=166.99 nm; hold dz 110.15->166.96 nm
Held-out: peak |dx|=0.2695 um, |dy|=0.2069 um, |dz|=210.20 nm
Validation all pass: True
Figure export checks pass: True (36 files)
```

PDF/SVG files embed generation timestamps; their SHA-256 checksums can therefore change between reruns, while PNG/TIFF pixel data and all numerical results are deterministic (fixed seeds). The manifest regenerates checksums for the files actually present.

---

## 3. Reproduce tests

```powershell
& 'G:\michack-afm\.venv\Scripts\python.exe' -m pytest
```

- Last verified result: **27 passed** (latest run 19.49 s; observed ≈11–20 s across runs), zero failures/skips.
- `pytest.ini` sets `--basetemp=.pytest_tmp` inside the project and disables the cache provider, so tests write only inside the project directory.
- The CLI test uses a light 128×128 test scan config created under `.pytest_tmp`; it does not alter the main configs/results.
- Test coverage is itemised in `docs/04_validation_report.md` §1.

---

## 4. Independent single-run CLI reproduction

Model and programme are independent arguments:

```powershell
& 'G:\michack-afm\.venv\Scripts\python.exe' run.py `
  --model-config configs/model.json `
  --programme configs/programmes/heldout.json `
  --scan-config configs/scan_heldout.json `
  --out-dir results/single/heldout `
  --label heldout_run
```

Outputs in `--out-dir`: `heldout_run_timeseries.csv`, `heldout_run_sensors.csv`, `heldout_run_summary.json`, `heldout_run_scan_metadata.json`. Add `--plot` to export `heldout_run_overview.png/.tiff/.pdf/.svg` at 600 dpi in `--fig-dir` (default `figures/single_run/`). Scan-free run: omit `--scan-config`. Override scan timing with `--scan-start-s`.

Programme files contain only excitation waypoints/phases/provenance (no RC, mechanical or noise parameters; enforced by tests).

---

## 5. Regenerate figures and verify exports without rerunning simulations

```powershell
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\generate_figures.py
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\validate_figures.py
```

- `generate_figures.py` reads only `results/figure_data/` and writes all 9 figures (4 formats each), manifest, previews and validation report.
- `validate_figures.py` only validates existing exports and rewrites manifest/report/previews.
- Visual inspection record is read from `figures/VISUAL_INSPECTION_NOTES.json` when generating the report.

To rebuild configs from the declarative definitions (optional; committed JSONs already present):

```powershell
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\build_configs.py
```

Note: `build_configs.py` rewrites `scan_heldout.json`, `scan_sweep.json`, `sweeps.json` and all programme JSONs deterministically from `scan.json` + definitions.

---

## 6. Notebook

`notebooks/walkthrough.ipynb` is an executed walkthrough (engine API, key results, figure previews, validation summary, limitations). It expects `run.py --all` to have been run first. To re-execute after installing optional notebook tools:

```powershell
& 'G:\michack-afm\.venv\Scripts\python.exe' -m jupyter nbconvert --to notebook --execute --inplace notebooks/walkthrough.ipynb
```

(If the `nbconvert` executable shim is unavailable, use `nbclient` programmatically as done here; see `notebooks/README.md`.)

---

## 7. Determinism, seeds and provenance

| Source | Determinism control |
| --- | --- |
| Reference surface roughness | `seed = 20260210` in `configs/scan.json`; 640×640 extended grid; deterministic analytic features |
| Sensor AR(1) noise | seeds 1101, 1102, 1103, 1104 in `configs/model.json`; sample clock 1 s |
| Numerical propagation | exact matrix-exponential piecewise-linear integration; no random solver state |
| Sweep order | fixed by `configs/sweeps.json` order |
| Figure font | Times New Roman regular/bold verified at runtime; fallback would be recorded; not used |
| Checksums | `results/provenance.json` records SHA-256 of model, scan, sweep and all 9 programme configs; `figures/FIGURE-MANIFEST.csv` records SHA-256 and size of all 36 figure files |
| Versions | recorded in `results/provenance.json` (`python_and_packages`) and `results/run_key_results.json` |

Config SHA-256 values and package versions in `results/provenance.json` are regenerated by `run.py --all`; they are the authoritative record for the committed run.

---

## 8. Expected output inventory

```
results/
  nominal_timeseries.csv, nominal_sensors.csv, nominal_summary.json, nominal_scan_metadata.json
  heldout_timeseries.csv, heldout_sensors.csv, heldout_summary.json, heldout_scan_metadata.json
  sweep_heating_rate_metrics.csv, sweep_hold_duration_metrics.csv, scenario_metrics.csv
  validation_summary.json, run_key_results.json, provenance.json
  figure_validation.json, figure_font_status.json
  figure_data/ (18 plot-ready CSV/JSON files for figures 1-9)
  figure_previews/ (9 downscaled previews from actual PNG exports; audit only)
figures/
  fig01..fig09 .png .tiff .pdf .svg (36 files)
  FIGURE-MANIFEST.csv, FIGURE_CAPTIONS.md, DATA-DICTIONARY.md, FIGURE-DESIGN-STANDARD.md
  FIGURE-VALIDATION-REPORT.md, PROVENANCE_MAP.csv, VISUAL_INSPECTION_NOTES.json, README.md
docs/ (01_methodology.md .. 05_reproducibility.md)
notebooks/ (walkthrough.ipynb, README.md)
submission/ (PROJECT_SUMMARY.md)
```

All paths are relative to `G:\michack-afm\challenge-2.10\`; no files outside this directory are written by the project.
