# Physics handover to Asma and Umar

## Frozen input

Use `results/phase3a2/development_features_phase3a2.csv` as the development exchange table. Join strictly on the
string `case` identifier. The table has one row per official development case.

Load `results/phase3a3/frozen_feature_schema.json` and use `numeric_feature_order` as the authoritative ordered list
of 26 numeric model inputs:

- 20 unchanged Phase 2 physical features.
- Six frozen Phase 3A features.

Do not infer numeric columns by dtype or by taking every non-ID column.

## Columns that are not part of the 26-feature numeric matrix

- `case`: unique join key.
- `specimen`: metadata. Include it only in an explicitly metadata-aware experiment and compare against a metadata-free
  model.
- `phase3a_valid` and `phase3a_missing_reason`: extraction status, not model inputs.
- Development labels must be joined separately by the evaluation owner after feature extraction.
- `development_feature_diagnostics.csv` and `development_temporal_traces.csv` are scientific diagnostics, not direct
  model matrices.

The exchange table contains no labels, predictions, scaling, imputation, or selected thresholds.

## Fold containment

All imputation, scaling, transformations, feature selection, specimen encoding, threshold selection, and
hyperparameter tuning must be fitted only on each training fold. Repeated stratified and leave-one-specimen-out
protocols remain separate. Because feature design was informed by development error analysis, all development
cross-validation results remain exploratory.

## Single-case extraction

Call `src.phase3a2.physics_features.extract_phase3a_features` with:

```python
values, traces = extract_phase3a_features(
    frames=frames,
    stage_nm=stage_nm,
    pixel_a=pixel_a,
    frame_interval_s=frame_interval_s,
    dose_rate_e_per_a2_per_s=dose_rate,
)
```

Select only the six names in `retained_phase3a_numeric_features` from the frozen schema. The function calls the frozen
Phase 2 registration when `registered` is omitted. Do not pass ground-truth or hand-corrected registration in the
production pipeline.

The automated single-case check in `single_case_interface_test.json` demonstrates extraction without loading
development labels.

## Interpretation constraints

- `ctf_radial_step_score`: radial optical-transfer evidence; not defocus.
- `fourier_quadrupole_step`: two-fold Fourier redistribution; not calibrated astigmatism and azimuth-sensitive.
- `unlogged_drift_velocity_evidence`: coherent registration residual in pixels s⁻¹; pixel-size and alias dependent.
- `step_vs_dose_trajectory_evidence`: five-frame BIC-inspired shape heuristic. Dose rate is diagnostic only and does
  not affect the score.
- `detector_coordinate_log_likelihood_ratio`: compatibility name for a continuous coordinate-persistence evidence
  score; not a likelihood, probability, or hard detector decision.
- `robust_global_gain_step`: abrupt spatially uniform log-intensity ratio; can be confounded by global specimen
  composition changes.

Treat the six features as complementary, uncertain evidence. Do not create hard physical labels from individual
values without a separately justified validation protocol.

## Reproduction order

From the repository root and pinned environment:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a3.validation
.\.venv\Scripts\python.exe -m src.phase3a3.freeze_and_verify
.\.venv\Scripts\python.exe -m src.phase3a3.visualize_phase3a3
.\.venv\Scripts\python.exe -m src.phase3a3.write_reports
.\.venv\Scripts\python.exe -m src.phase3a3.verify_phase3a3
```

The validation manifest records the actual suite sizes. The reproducibility manifest records pinned Git revisions,
compatibility patch hashes, Python/Node/package versions, and frozen file checksums.

## Test extraction and predictions

No official test features or predictions were generated in Phase 3A.3. Apply the frozen extractor to test sequences
only after the team completes model selection and explicitly authorizes final inference. Preserve case ordering and
join predictions by case ID, never row position.
