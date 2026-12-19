# Phase 3A.2 deliverables

This directory contains physics-feature development and controlled synthetic validation only. It contains no model
training, test predictions, or hidden test labels.

Key files:

- `PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md`: methodology, validation, development-only interpretation, and limitations.
- `development_features_phase3a2.csv`: teammate exchange table with 20 preserved Phase 2 and six retained Phase 3A
  features; no labels or predictions.
- `phase3a2_feature_dictionary.csv`: equations, units, parameters, validation results, limitations, and decisions.
- `synthetic_validation_cases.csv` and `synthetic_validation_summary.csv`: controlled sequence-level evidence.
- `feature_correlation_spearman.csv` and `feature_redundancy_summary.csv`: development-only redundancy audit.
- `figures/`: six figure sets in high-resolution PNG, SVG, and PDF.

From the project root, reproduce the frozen workflow in this order:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a2.synthetic_validation
.\.venv\Scripts\python.exe -m src.phase3a2.document_features
.\.venv\Scripts\python.exe -m src.phase3a2.extract_development
.\.venv\Scripts\python.exe -m src.phase3a2.visualize_phase3a2
.\.venv\Scripts\python.exe -m src.phase3a2.write_report
.\.venv\Scripts\python.exe -m src.phase3a2.validate_features
.\.venv\Scripts\python.exe -m src.phase3a2.verify_phase3a2
```

Optical validation additionally requires Node.js and a local TEM-view checkout at `_external/TEM-view`, pinned to
`54f8bba11a448ea0872020695580ede2923d27b8`. The ignored checkout is not committed. See the root README for exact
setup commands. `--skip-temview` runs only the documented array-perturbation suite and does not reproduce the frozen
optical validation table.
