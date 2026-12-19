# Phase 3A.1 deliverables

This directory contains the development-only physical audit of the ten labeled instrument cases.

- `PHASE3A1_PHYSICAL_AUDIT_REPORT.md`: methods, case interpretations, limitations and recommendations.
- `physical_audit_summary.csv`: observation/interpretation/hypothesis table for all instrument cases.
- `proposed_feature_dictionary.csv`: seven prioritized feature proposals; none is implemented here.
- `physical_audit_measurements.csv` and `frame_diagnostics.csv`: reproducible diagnostic measurements.
- `case_selection.csv`: complete instrument census and fixed comparison controls.
- `figures/cases/`: original/registered sequences, valid-overlap differences, Fourier and temporal diagnostics.
- `figures/summary/`: cross-case signature matrix in PNG, SVG and PDF.
- `audit_manifest.json`: provenance and scope assertions.

Reproduce and verify from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a1.audit_instrument_failures
.\.venv\Scripts\python.exe -m src.phase3a1.write_audit_report
.\.venv\Scripts\python.exe -m src.phase3a1.verify_audit
```

The scripts use labeled development cases only. They do not retrain a model, modify Phase 2 features, access hidden test
labels or create competition predictions.
