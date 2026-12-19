# legacy_v6 — superseded v6 submission, kept for history

**Status: superseded.** This folder preserves the earlier v6 build of our Challenge 3.10
submission for provenance only. Nothing here is used by the FastStep-Fusion detector in
[`../submission_v7/`](../submission_v7/), and the numbers in these documents
are **not** current results. The current results are in [`../README.md`](../README.md)
and [`../reports/`](../reports/).

## v6 compared with the current detector

| | earlier own detector (v6, this folder) | FastStep-Fusion (current, `submission_v7/`) |
|---|---|---|
| validation valid / premature / missed | 26 / 2 / 12 | **31 / 3 / 6** |
| validation mean / median latency (lines) | 200.25 / 168.5 | **106.7 / 1.0** |
| validation macro-F1 | 0.610 | **0.639** |
| validation radius / surface RMSE | 6.00 / 3.19 nm | **5.66 / 3.23 nm** |
| threshold | 0.9752 | 0.19943460553660383 |
| inference dependencies | joblib + scikit-learn + pandas (NOT in the organizer-pinned runtime) | **NumPy/SciPy-only inference (no PyTorch, no scikit-learn, no joblib at inference time)** |
| causality | streaming features, same constraint | streaming features, decoy-replay audit passed 80/80 |

v6 relied on six scikit-learn `.joblib` models and a pandas-based feature path, so it could
not run in the organizers' pinned participant runtime. The current detector exports every
learned model to NumPy arrays, adds the FastStep physics branch plus Fusion2, and keeps v6
only as an internal baseline and for compatibility features.

## What is here

- `README_v6.md`, `RESULTS.md`, `SUMMARY_3.10.md`, `VIDEO_SCRIPT_3.10.md`,
  `3.10_walkthrough.ipynb` — the v6 public documents. Any statement in them about the
  "final" detector, numbers, files or instructions refers to v6.
- `code_v6/` — v6 runtime code (`detector.py` = adapted official baseline functions,
  `detector_v6.py` = v6 detector, `featlib_*.py`, `stream_features.py`, and the v6
  analysis scripts) plus `training_v6/` (v6 HistGBDT / radius / classifier training scripts,
  which need scikit-learn, pandas, joblib and the official participant package).
- `models/` — the six v6 joblib models (detector v1/v2/v3, radius v1/v2, classifier v3).
  These are scikit-learn pickles; they are kept for provenance only.
- `history/` — earlier v6-line detector builds (v2-v5) and their joblib models.
- `reports_v6/` — v6 official score and calibration JSONs.
- `figures_v6/` — v6 result figures.
- `demo_quickstart_v6.py`, `make_figures_310.py`, `make_notebook_310.py`, `rigor_report.py`
  — v6 demo and figure/report helpers (v6 environment required).

## Licence and attribution

Same as the rest of the repository: our v6 code and models are MIT-licensed; the official
challenge materials are not redistributed, and `code_v6/detector.py` adapts mathematical
definitions from the official baseline (see [`../ATTRIBUTION.md`](../ATTRIBUTION.md)).
