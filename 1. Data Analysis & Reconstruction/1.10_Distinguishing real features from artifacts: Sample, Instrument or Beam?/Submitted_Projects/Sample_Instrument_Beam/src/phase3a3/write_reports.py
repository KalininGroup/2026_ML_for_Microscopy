"""Write the final Phase 3A.3 physics report and ML handover from audit outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a3"


def main() -> None:
    methods = pd.read_csv(RESULTS / "registration_method_comparison.csv").set_index("method")
    auc = pd.read_csv(RESULTS / "drift_auc_comparison.csv").set_index("method")
    e2e = pd.read_csv(RESULTS / "end_to_end_registration_cases.csv")
    detector = pd.read_csv(RESULTS / "detector_robustness_summary.csv")
    temporal = pd.read_csv(RESULTS / "temporal_robustness_summary.csv").set_index("mechanism")
    azimuth = pd.read_csv(RESULTS / "quadrupole_azimuth_summary.csv").set_index("texture")
    integrity = json.loads((RESULTS / "feature_exchange_integrity.json").read_text(encoding="utf-8"))
    reproducibility = json.loads((RESULTS / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    estimated = e2e[e2e.method.eq("estimated")]
    inside_rmse = estimated.loc[~estimated.outside_search_radius, "registration_rmse_px"].median()
    outside_rmse = estimated.loc[estimated.outside_search_radius, "registration_rmse_px"].median()

    def det(scenario: str, stage: str, field: str) -> float:
        row = detector[
            detector.scenario.eq(scenario)
            & detector.stage_path.eq(stage)
            & detector.registration.eq("estimated")
        ].iloc[0]
        return float(row[field])

    report = f"""# Phase 3A.3 — Final physics validation and feature freeze

## Executive conclusion

The six conditionally approved Phase 3A features are frozen without numerical or schema changes. The independent
audit did not identify a critical implementation defect requiring a correction. It did identify important operating
limits that must accompany modeling: image-estimated registration reduces drift discrimination relative to the ideal
benchmark, detector-coordinate evidence is not identifiable without sufficient relative motion, small-range temporal
normalization amplifies five-frame noise, and the quadrupole score has specimen- and azimuth-dependent sensitivity.

No classifier was trained or tuned, no feature threshold was optimized against development errors, no hidden test
label was accessed, and no competition prediction was generated. Phase 3A.2 outputs remain unchanged.

## 1. End-to-end registration validation

The focused suite contains 64 unique five-frame sequences and three registration comparators (192 method rows).
It spans crystalline and amorphous textures; 300 and 3,000 count levels; static and moving stage paths; 0.02 nm
stage-readout noise; coherent drift, abrupt displacement, optical steps, slow optical evolution, progressive damage
surrogates, and unperturbed controls. Residuals both inside and outside the frozen registration search radius are
included. A 160×160 source was translated and then cropped to a 96×96 detector field, avoiding zero-filled
translation boundaries.

Ground-truth displacement was used only for evaluation and for the explicitly labelled ideal comparator. The actual
end-to-end branch calls the frozen Phase 2 `register_series()` on noisy frames and logged stage positions.

| Registration input | Median RMSE (px) | 90th percentile RMSE (px) | Coherent-drift AUC |
|---|---:|---:|---:|
| Ground truth / ideal | {methods.loc['ideal', 'median_registration_rmse_px']:.3f} | {methods.loc['ideal', 'p90_registration_rmse_px']:.3f} | {auc.loc['ideal', 'drift_auc_all_noncoherent_controls']:.3f} |
| Logged stage only | {methods.loc['stage_only', 'median_registration_rmse_px']:.3f} | {methods.loc['stage_only', 'p90_registration_rmse_px']:.3f} | {auc.loc['stage_only', 'drift_auc_all_noncoherent_controls']:.3f} |
| Phase 2 estimated | {methods.loc['estimated', 'median_registration_rmse_px']:.3f} | {methods.loc['estimated', 'p90_registration_rmse_px']:.3f} | {auc.loc['estimated', 'drift_auc_all_noncoherent_controls']:.3f} |

The estimated method improves median RMSE substantially over stage-only registration, but its tail is heavy. Median
estimated RMSE is {inside_rmse:.3f} px for cases inside the search radius and {outside_rmse:.3f} px outside it. The
new ideal AUC of {auc.loc['ideal', 'drift_auc_all_noncoherent_controls']:.3f} is lower than the frozen Phase 3A.2
ideal AUC of 1.000 because this audit deliberately adds abrupt-displacement and optical/damage confounders. The
end-to-end AUC falls further to {auc.loc['estimated', 'drift_auc_all_noncoherent_controls']:.3f}. Confidence gaps are
useful reliability modifiers but do not guarantee correct recovery outside the search domain.

These results validate the intended conditional interpretation: `unlogged_drift_velocity_evidence` is evidence for a
coherent residual trajectory after the frozen registration procedure, not proof of physical instrument drift. It is
expressed in pixels s⁻¹, so the same physical velocity yields pixel-size-dependent numerical values.

## 2. Detector-coordinate robustness

The 80-sequence detector audit includes unperturbed crystalline images, bright specimen-fixed spots, positive and
negative gain columns, persistent hot pixels, two count levels, and static/small stage paths. Every sequence was
evaluated with ideal and estimated registration. The component table records persistence in raw detector coordinates
before alignment and in specimen coordinates after alignment.

For estimated registration, unperturbed small-motion controls have median evidence
{det('unperturbed_crystalline', 'small', 'median_evidence'):.3f} and 0% exceed the descriptive +0.1 operating point.
Static controls have median {det('unperturbed_crystalline', 'static', 'median_evidence'):.3f}, but
{100 * det('unperturbed_crystalline', 'static', 'evidence_gt_0p1_rate'):.1f}% exceed +0.1. Bright specimen-fixed
small-motion cases reach {100 * det('bright_specimen_fixed', 'small', 'evidence_gt_0p1_rate'):.1f}% above +0.1,
showing that interpolation and imperfect alignment can create positive detector-coordinate evidence in individual
cases even when the median remains specimen-favoring. These +0.1/+0.5 points are descriptive summaries, not fitted
or calibrated decision thresholds.

Hot pixels are most visible with small coordinate motion: median evidence is
{det('hot_pixel', 'small', 'median_evidence'):.3f}, with
{100 * det('hot_pixel', 'small', 'evidence_gt_0p1_rate'):.1f}% above +0.1. Both positive and negative columns produce
evidence under small motion, confirming same-sign absolute persistence, but static columns are essentially
unidentifiable because detector and specimen coordinate systems coincide.

The compatibility name `detector_coordinate_log_likelihood_ratio` is retained. Its value is a continuous evidence
score—not a calibrated likelihood ratio, probability, or standalone artifact decision.

## 3. Temporal trajectory robustness

The 80-sequence temporal suite covers unperturbed low-count data, persistent optical steps, reversible optical
changes, slow optical evolution, and progressive damage surrogates at 100 and 300 counts. The score remains the
frozen fixed-template, BIC-inspired temporal-shape comparison.

| Mechanism | Median score | 10th–90th percentile | Median smallest raw range |
|---|---:|---:|---:|
| Unperturbed | {temporal.loc['negative', 'median_score']:.3f} | {temporal.loc['negative', 'q10_score']:.3f} to {temporal.loc['negative', 'q90_score']:.3f} | {temporal.loc['negative', 'median_minimum_nonzero_raw_signal_range']:.4f} |
| Persistent optical step | {temporal.loc['optical_step', 'median_score']:.3f} | {temporal.loc['optical_step', 'q10_score']:.3f} to {temporal.loc['optical_step', 'q90_score']:.3f} | {temporal.loc['optical_step', 'median_minimum_nonzero_raw_signal_range']:.4f} |
| Reversible optical | {temporal.loc['reversible_optical', 'median_score']:.3f} | {temporal.loc['reversible_optical', 'q10_score']:.3f} to {temporal.loc['reversible_optical', 'q90_score']:.3f} | {temporal.loc['reversible_optical', 'median_minimum_nonzero_raw_signal_range']:.4f} |
| Slow optical | {temporal.loc['slow_optical', 'median_score']:.3f} | {temporal.loc['slow_optical', 'q10_score']:.3f} to {temporal.loc['slow_optical', 'q90_score']:.3f} | {temporal.loc['slow_optical', 'median_minimum_nonzero_raw_signal_range']:.4f} |
| Progressive damage surrogate | {temporal.loc['progressive_damage', 'median_score']:.3f} | {temporal.loc['progressive_damage', 'q10_score']:.3f} to {temporal.loc['progressive_damage', 'q90_score']:.3f} | {temporal.loc['progressive_damage', 'median_minimum_nonzero_raw_signal_range']:.4f} |

The unperturbed 90th percentile of {temporal.loc['negative', 'q90_score']:.3f} confirms that normalizing each retained
trajectory by its range can promote low-amplitude noise into an apparently step-like shape. The score still separates
progressive damage in median, but individual distributions overlap. It must therefore be treated as a heuristic
evidence channel, not a calibrated likelihood or a direct physical dose-response model.

Changing the supplied dose rate from 0.5 to 5.0 e⁻ Å⁻² s⁻¹ changes the score by exactly
{temporal.maximum_abs_dose_rate_difference.max():.1f}. Dose rate is recorded in traces for interpretation but does
not enter the retained temporal score.

## 4. Fourier limitations

The 48-sequence azimuth audit rotates a documented anisotropic-transfer surrogate through 0–165°. Quadrupole response
has azimuth coefficient of variation {azimuth.loc['crystalline', 'azimuth_coefficient_of_variation']:.3f} for
crystalline texture and {azimuth.loc['amorphous', 'azimuth_coefficient_of_variation']:.3f} for amorphous texture.
The detector-axis exclusion suppresses column streaks but introduces directional sensitivity; static crystalline
anisotropy compounds that bias.

The radial and quadrupole calculations use bands defined as fractions of each image's Nyquist frequency. They are
calibrated to reciprocal-space axes within a case, but the selected fractions are not identical absolute Å⁻¹ bands
across specimens with different pixel sizes. Neither score is a calibrated estimate of defocus or two-fold
astigmatism.

## 5. Simulator and environment reproducibility

- Official challenge revision: `{reproducibility['official_challenge_revision']}` (verified).
- TEM-view revision: `{reproducibility['temview_revision']}` (verified).
- Compatibility patch: `0001-scripted-damage-sim-time.patch`, SHA-256
  `{reproducibility['compatibility_patches'][0]['sha256']}`.
- Patched TEM-view files: {', '.join(reproducibility['temview_modified_files_after_patch'])}.
- Python {reproducibility['python']['version']}; Node.js {reproducibility['node_version']}; package versions are
  recorded in `reproducibility_manifest.json`.

The Phase 3A.2 optical calibration and validation splits use disjoint Poisson/noise seeds but share the underlying
TEM-view optical acquisitions. They are not independent specimen-level optical validation. None of these simulated
results demonstrates generalization to experimental TEM.

## 6. Feature exchange and freeze

Integrity verification found exactly {integrity['row_count']} rows and {integrity['unique_case_count']} unique case
IDs with exact correspondence to the official development split. The 20 Phase 2 values are preserved to a maximum
serialization difference of {integrity['max_absolute_phase2_serialization_difference']:.3g}; six Phase 3A features
are finite for every row. There are no label or prediction columns, and no dataset-level scaling or imputation.

`frozen_feature_schema.json` fixes the ordered 26-column numeric interface, metadata/status exclusions, units,
parameters, and checksums. A single-case test extracts all six Phase 3A values and five trace rows using only
`cases.csv` metadata and the case NPZ—without reading development labels.

No feature definition changed between Phase 3A.2 and Phase 3A.3. The historical names and numerical outputs remain
compatible with Umar's and Asma's work.

## 7. Scientific safeguards and unresolved limitations

1. The Phase 3A design was informed by development-set classification errors. Later development cross-validation is
   exploratory and cannot erase that selection history.
2. End-to-end drift recovery degrades outside the fixed search radius; confidence does not fully detect all aliases.
3. Detector-coordinate evidence requires relative coordinate motion and is vulnerable to interpolation and bright
   specimen structure when registration is imperfect.
4. Five time points and range normalization make temporal shape evidence noisy at low signal.
5. Nyquist-relative Fourier bands, detector-axis exclusion, specimen anisotropy, and pixel calibration limit physical
   comparability.
6. Simulator seeds do not provide independent specimen-level validation, and simulated data do not establish real
   experimental generalization.

## Presentation-ready scientific summary

We froze 26 interpretable case-level measurements: 20 Phase 2 features and six complementary Phase 3A features. A
64-sequence end-to-end audit reduced the coherent-drift AUC from {auc.loc['ideal', 'drift_auc_all_noncoherent_controls']:.2f}
with ideal registration to {auc.loc['estimated', 'drift_auc_all_noncoherent_controls']:.2f} with actual image-based
registration, while median RMSE remained {methods.loc['estimated', 'median_registration_rmse_px']:.2f} px. Detector
evidence was informative only with coordinate motion, temporal evidence was noise-sensitive over five frames, and
quadrupole response depended on azimuth and specimen texture. These results support using the six features as
uncertain, complementary evidence channels under grouped validation—not as direct artifact measurements.

Phase 3A.3 stops here pending team review.
"""

    handover = """# Physics handover to Asma and Umar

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
.\\.venv\\Scripts\\python.exe -m src.phase3a3.validation
.\\.venv\\Scripts\\python.exe -m src.phase3a3.freeze_and_verify
.\\.venv\\Scripts\\python.exe -m src.phase3a3.visualize_phase3a3
.\\.venv\\Scripts\\python.exe -m src.phase3a3.write_reports
.\\.venv\\Scripts\\python.exe -m src.phase3a3.verify_phase3a3
```

The validation manifest records the actual suite sizes. The reproducibility manifest records pinned Git revisions,
compatibility patch hashes, Python/Node/package versions, and frozen file checksums.

## Test extraction and predictions

No official test features or predictions were generated in Phase 3A.3. Apply the frozen extractor to test sequences
only after the team completes model selection and explicitly authorizes final inference. Preserve case ordering and
join predictions by case ID, never row position.
"""

    (RESULTS / "PHASE3A3_FINAL_PHYSICS_REPORT.md").write_text(report, encoding="utf-8")
    (RESULTS / "PHYSICS_HANDOVER_TO_ML.md").write_text(handover, encoding="utf-8")
    print("Wrote Phase 3A.3 final report and ML handover.")


if __name__ == "__main__":
    main()
