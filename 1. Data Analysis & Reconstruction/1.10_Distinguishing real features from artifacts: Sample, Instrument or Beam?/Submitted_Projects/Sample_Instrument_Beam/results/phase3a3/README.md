# Phase 3A.3 final physics audit

This directory freezes the six Phase 3A measurements and documents their end-to-end operating limits. Phase 3A.2
outputs and numerical definitions are unchanged. No classifier or official test prediction is included.

Primary deliverables:

- `PHASE3A3_FINAL_PHYSICS_REPORT.md`: final scientific validation and limitations.
- `PHYSICS_HANDOVER_TO_ML.md`: exact 26-feature integration contract for Asma and Umar.
- `frozen_feature_schema.json`: authoritative numeric feature order, exclusions, parameters, and checksums.
- `reproducibility_manifest.json`: pinned repositories, compatibility patch and environment versions.
- `feature_exchange_integrity.json`: case-ID, value-preservation, missingness, and leakage checks.
- `end_to_end_registration_cases.csv` and `registration_method_comparison.csv`: actual Phase 2 registration recovery.
- `detector_robustness_*`, `temporal_robustness_*`, and `quadrupole_azimuth_*`: focused audit tables.
- `figures/`: four figure sets in PNG, SVG, and PDF.

Reproduce from the project root:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a3.validation
.\.venv\Scripts\python.exe -m src.phase3a3.freeze_and_verify
.\.venv\Scripts\python.exe -m src.phase3a3.visualize_phase3a3
.\.venv\Scripts\python.exe -m src.phase3a3.write_reports
.\.venv\Scripts\python.exe -m src.phase3a3.verify_phase3a3
```

The validation run is deterministic and takes approximately two minutes on the recorded environment.
