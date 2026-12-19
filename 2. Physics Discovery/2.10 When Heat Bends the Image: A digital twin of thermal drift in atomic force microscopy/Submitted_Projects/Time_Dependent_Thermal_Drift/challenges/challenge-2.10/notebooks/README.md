# Notebooks — Challenge 2.10 (team MTC)

## `walkthrough.ipynb` (executed, runnable)

A lightweight executed walkthrough of the synthetic thermal-drift digital twin:

1. loads `configs/model.json` and the separate nominal/held-out programme files;
2. calls the reusable engine `simulate(...)` (scan-free for speed) and prints actual plateau-continuation and peak-drift numbers;
3. compares nominal vs independent held-out runs and cross-checks saved full-scan metrics;
4. displays the actual heating-rate and hold-duration sweep tables;
5. displays the validation residual/tolerance table;
6. demonstrates config separation (no model parameters inside programme files);
7. shows previews of all nine exported figures (downscaled from the actual 600-dpi PNGs; deliverables are in `figures/`).

All cells were executed with the project venv kernel; outputs are stored in the notebook. Notebook file size ≈5.4 MB (embedded figure previews). No experimental data are used; parameters are illustrative assumptions and uncalibrated.

## Run / re-execute

From `G:\michack-afm\challenge-2.10`:

```powershell
# 1. regenerate all results, figure source data and figures (prerequisite for tables/previews)
& 'G:\michack-afm\.venv\Scripts\python.exe' run.py --all

# 2. rebuild the notebook source (optional; committed notebook already present)
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\build_notebook.py

# 3. execute in place with nbclient (works even if the nbconvert CLI shim is unavailable)
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\execute_notebook.py
```

Jupyter UI alternative: open `walkthrough.ipynb` and choose “Restart & Run All” with the project environment kernel. The notebook locates the project root whether launched from `notebooks/` or the project root.

Optional packages used only for the notebook are already present in the environment: `nbformat==5.11.1`, `nbclient==0.11.0`, `ipykernel==7.4.0`; they are not required for `run.py`, tests, or figure regeneration.

## Primary deliverable

The official brief accepts a reproducible script or notebook. The **primary executable deliverable is `run.py --all`** plus the scientific engine in `src/thermal_drift/`; this notebook is a bonus walkthrough for readers and reviewers.
