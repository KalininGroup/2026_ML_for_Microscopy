# Phase 3A.3 — Final physics validation and feature freeze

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
| Ground truth / ideal | 0.000 | 0.000 | 0.839 |
| Logged stage only | 1.224 | 2.651 | 0.500 |
| Phase 2 estimated | 0.273 | 2.069 | 0.758 |

The estimated method improves median RMSE substantially over stage-only registration, but its tail is heavy. Median
estimated RMSE is 0.215 px for cases inside the search radius and 2.051 px outside it. The
new ideal AUC of 0.839 is lower than the frozen Phase 3A.2
ideal AUC of 1.000 because this audit deliberately adds abrupt-displacement and optical/damage confounders. The
end-to-end AUC falls further to 0.758. Confidence gaps are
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
-0.056 and 0% exceed the descriptive +0.1 operating point.
Static controls have median -0.074, but
25.0% exceed +0.1. Bright specimen-fixed
small-motion cases reach 50.0% above +0.1,
showing that interpolation and imperfect alignment can create positive detector-coordinate evidence in individual
cases even when the median remains specimen-favoring. These +0.1/+0.5 points are descriptive summaries, not fitted
or calibrated decision thresholds.

Hot pixels are most visible with small coordinate motion: median evidence is
0.497, with
87.5% above +0.1. Both positive and negative columns produce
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
| Unperturbed | 0.071 | -0.036 to 0.324 | 0.0037 |
| Persistent optical step | 0.166 | -0.071 to 0.287 | 0.0087 |
| Reversible optical | 0.410 | -0.042 to 1.011 | 0.0070 |
| Slow optical | -0.165 | -0.364 to 0.242 | 0.0053 |
| Progressive damage surrogate | -0.316 | -1.261 to -0.158 | 0.0301 |

The unperturbed 90th percentile of 0.324 confirms that normalizing each retained
trajectory by its range can promote low-amplitude noise into an apparently step-like shape. The score still separates
progressive damage in median, but individual distributions overlap. It must therefore be treated as a heuristic
evidence channel, not a calibrated likelihood or a direct physical dose-response model.

Changing the supplied dose rate from 0.5 to 5.0 e⁻ Å⁻² s⁻¹ changes the score by exactly
0.0. Dose rate is recorded in traces for interpretation but does
not enter the retained temporal score.

## 4. Fourier limitations

The 48-sequence azimuth audit rotates a documented anisotropic-transfer surrogate through 0–165°. Quadrupole response
has azimuth coefficient of variation 0.531 for
crystalline texture and 0.111 for amorphous texture.
The detector-axis exclusion suppresses column streaks but introduces directional sensitivity; static crystalline
anisotropy compounds that bias.

The radial and quadrupole calculations use bands defined as fractions of each image's Nyquist frequency. They are
calibrated to reciprocal-space axes within a case, but the selected fractions are not identical absolute Å⁻¹ bands
across specimens with different pixel sizes. Neither score is a calibrated estimate of defocus or two-fold
astigmatism.

## 5. Simulator and environment reproducibility

- Official challenge revision: `8cc3755640e0c2b881a4c56113390a2a989ed2cc` (verified).
- TEM-view revision: `54f8bba11a448ea0872020695580ede2923d27b8` (verified).
- Compatibility patch: `0001-scripted-damage-sim-time.patch`, SHA-256
  `89a34a8da4f6c85dedb91c8bf2ea126489dfcc2644f1697158ae0eec84708727`.
- Patched TEM-view files: js/main.js, js/sim.js, tools/temview-py/tests/test_headless.py.
- Python 3.13.3; Node.js v22.16.0; package versions are
  recorded in `reproducibility_manifest.json`.

The Phase 3A.2 optical calibration and validation splits use disjoint Poisson/noise seeds but share the underlying
TEM-view optical acquisitions. They are not independent specimen-level optical validation. None of these simulated
results demonstrates generalization to experimental TEM.

## 6. Feature exchange and freeze

Integrity verification found exactly 30 rows and 30 unique case
IDs with exact correspondence to the official development split. The 20 Phase 2 values are preserved to a maximum
serialization difference of 2.84e-14; six Phase 3A features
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
64-sequence end-to-end audit reduced the coherent-drift AUC from 0.84
with ideal registration to 0.76 with actual image-based
registration, while median RMSE remained 0.27 px. Detector
evidence was informative only with coordinate motion, temporal evidence was noise-sensitive over five frames, and
quadrupole response depended on azimuth and specimen texture. These results support using the six features as
uncertain, complementary evidence channels under grouped validation—not as direct artifact measurements.

Phase 3A.3 stops here pending team review.
