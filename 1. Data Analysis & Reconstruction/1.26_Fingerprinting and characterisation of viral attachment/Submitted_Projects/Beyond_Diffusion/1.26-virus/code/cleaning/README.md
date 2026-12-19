# Trajectory cleaning & QC pipeline

Data cleaning, quality control and dataset preparation for the SARS-CoV-2 surface
dynamics single-particle-tracking hackathon dataset.

**Scope: cleaning / QC / dataset preparation only.** No fingerprint extraction,
dimensionality reduction or clustering. The original dataset is only ever read —
everything is written to a separate output directory.

## Run

```bash
python run_cleaning.py                                  # default thresholds
python run_cleaning.py --config path/to/config.json     # alternative thresholds
python run_cleaning.py --set MIN_SPOTS=30 --set MAX_GAP_FRAC=0.10
python run_cleaning.py --force                          # ignore the QC cache
python run_cleaning.py --skip-spot-export --no-plots    # fast sensitivity re-run
```

Requires `numpy`, `pandas`, `pyarrow`, `matplotlib`. Full run ≈ 100 s
(≈ 55 s of that is the one-off spot pass over 26.6 M localisations, which is cached).

Validate the numerical kernels against brute-force reference implementations:

```bash
python test_kernels.py
```

## Layout

| file | role |
|---|---|
| `run_cleaning.py` | orchestration, dataset assembly, consistency verification |
| `vtclean/config.py` | **all thresholds**, criterion order, sensitivity grid |
| `vtclean/gapqc.py` | vectorised numpy kernels for gap / sliding-window metrics |
| `vtclean/spotpass.py` | movie-by-movie spot pass (never loads the full spot set) |
| `vtclean/validate.py` | technical validation + application of the cleaning criteria |
| `vtclean/assemble.py` | All-vs-Land comparison, reclassification diagnostics, spot export |
| `vtclean/summaries.py` | retention tables, criterion impact, before/after statistics |
| `vtclean/plots.py` | QC figures |
| `vtclean/report.py` | markdown cleaning report |

## Changing thresholds

Every numerical threshold lives in `CleaningConfig`. Threshold-independent QC
(frame-sequence metrics, segment metrics) is cached in `<out>/_cache`. The cache
key includes `LOCAL_WINDOW_S` and `BAD_WINDOW_GAP_THRESHOLD`, so changing either
forces a correct recomputation rather than reuse of incompatible results.
Changing only `MIN_SPOTS`, `MIN_DURATION_S`, `MAX_GAP_FRAC`,
`MAX_UNCLASSIFIED_FRAC` or `MAX_BAD_WINDOW_FRAC` reuses the cache and re-runs in
seconds.

The grid reserved for the planned sensitivity analysis is in
`vtclean/config.py::SENSITIVITY_GRID` (not executed here).

## Output

See `<out>/reports/cleaning_report.md` for the full write-up, and
`<out>/qc/trajectory_qc.parquet` for the comprehensive per-trajectory QC table
(every original trajectory, retained and excluded, with all criterion flags, all
exclusion reasons and all recomputed gap metrics).
