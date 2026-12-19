# Figures — Challenge 1.14 (AFM Force-Curve Reconstruction)

Six scientific figures covering sampling/reconstruction methodology, original vs reconstructed curves, reconstruction error vs retained fraction, data reduction vs physical-measurement accuracy, baseline/mask comparisons and representative failure cases. Everything here is generated from actual held-out WaveMode NMA force curves by `src/force_recon/figures.py` via `python run.py --figures-only`.

| Figure | Files | Source data | Purpose |
|---|---|---|---|
| Fig. 1 | `Fig01_methodology.{png,tiff,pdf,svg}` | none (protocol schematic) | Physical/statistical workflow |
| Fig. 2 | `Fig02_force_curves.{png,tiff,pdf,svg}` | `source_data/Fig02_force_curves.csv` | Original vs reconstructed held-out curves under masks/fractions |
| Fig. 3 | `Fig03_error_vs_fraction.{png,tiff,pdf,svg}` | `source_data/Fig03_error_vs_fraction.csv` | Curve RMSE vs retained fraction, uniform vs importance |
| Fig. 4 | `Fig04_measurement_accuracy.{png,tiff,pdf,svg}` | `source_data/Fig04_measurement_vs_fraction.csv`, `Fig04_parity_peak.csv`, `Fig04_parity_adhesion.csv` | Data reduction vs peak/adhesion accuracy + parity plots |
| Fig. 5 | `Fig05_baseline_comparison.{png,tiff,pdf,svg}` | `source_data/Fig05_baseline_bars.csv` | Method/mask bars at 10% and 5% |
| Fig. 6 | `Fig06_failure_cases.{png,tiff,pdf,svg}` | `source_data/Fig06_failure_cases.csv` | Four actual worst-case failures at 5% uniform |

- Captions: `CAPTIONS.md`.
- Export/typography standard: `FIGURE-DESIGN-STANDARD.md` (Times New Roman Bold, white background, four-sided frames, panel labels, 600 dpi PNG/TIFF, vector PDF/SVG).
- Source column definitions/units: `DATA-DICTIONARY.md`.
- Artifact checksums, sizes, DPI, format/vector/font checks: `FIGURE-MANIFEST.csv`; automated report `results/figure_validation.json`.
- QA and visual inspection record: `FIGURE-VALIDATION-REPORT.md`.
- Regenerate: `python run.py --figures-only` then `python scripts/validate_figures.py`.

Note: figure source CSVs are derived measurements/curves from the official dataset. Per `../execution-tracking/ELIGIBILITY_AND_RIGHTS.md`, raw redistribution/publication permission is not established; keep these local for user review before any public upload or official submission.
