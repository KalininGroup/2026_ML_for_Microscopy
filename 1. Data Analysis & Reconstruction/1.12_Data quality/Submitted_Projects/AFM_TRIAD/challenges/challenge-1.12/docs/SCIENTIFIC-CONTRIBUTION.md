# Scientific Contribution — Challenge 1.12 (Data Quality, module ASSESS)

All numbers from `docs/EVALUATION_REPORT.md` / `results/`. Real data: 40 Nanosurf NHF scans (500 × 500 px, 1 µm × 1 µm, 4 sessions).
Corruptions: synthetic, applied in memory to those real scans.

## Problem
AFM images mix genuine topography with noise, scan-line artefacts, spikes and over-smoothing. Single metrics fail: smoothness/roughness
(Rq) rewards blur; sharpness (Laplacian variance, Brenner) rewards noise and spikes. No quality labels exist for the dataset.

## Contribution
A label-free, interpretable 0–100 score `Q` built from four sub-scores that exploit the instrument's paired Forward/Backward scans:
coherent band-limited Detail (cross-direction product cancels independent noise), robust half-difference Noise, Line/Artifact
(row/column offset excess + 6σ spikes) and trace–retrace Consistency, combined by a weighted geometric mean (0.40/0.20/0.15/0.25) so
no pillar can compensate for another. Constants are cohort medians of the 40 clean scans; no labels or corruption outcomes used.
Includes an empirical Forward/Backward orientation audit (same orientation highest for 40/40 scans).

## What was evaluated
- All 40 real scans (descriptive; no ground truth): Q median 75.53, range 64.09–79.25.
- 1,480 controlled corruptions (37 levels × 7 families × 40 scans): noise, row offsets, row gain, spike density, spike amplitude, blur,
  plus a diagnostic shared-stripe family; 4 baselines (−Rq, SNR, Laplacian variance, Brenner) on the same runs.
- Detail preservation with independent metrics (SSIM, mid-band RMS ratio/correlation) over a blur sweep σ = 0.5–8 px.

## What the results show
- Sensitivity and monotonic response to synthetic noise, direction-specific line artefacts and spikes above the detection limit
  (clean > corrupted 1.00 at the highest level of each primary family, in all four sessions).
- Detail is not confused with noise (Detail Δ ≈ 0 under added noise).
- Heavy blur is penalised (σ = 8 px: Detail 74.9 → 15.4, Q −37.1%, 40/40) while Rq falls 0.387 → 0.255 nm, i.e. a smoothness
  baseline would call blur "better".

## What the results do not show
- No agreement with expert or physical quality ground truth (no labels exist).
- No verified tip-degradation detection.
- No validation on other instruments, probes, scan sizes or imaging modes.

## Limitations
- Cohort-relative score (75 = cohort median); clean scans span only 64.1–79.3.
- Mild blur (σ 0.5–1.5 px) raises Q by +1.6% to +3.5% for all 40 scans.
- Shared F/B stripes at γ ≤ 0.2 are treated as structure (clean > corrupted only 0.05–0.125).
- Spike detection limit ≈ 12σ_n (≈ 1.1 nm at cohort-median noise).
- Corruptions are synthetic perturbations, not experimental artefacts.

## Evidence
`results/real_scores.csv`, `results/corruption_summary.csv`, `results/corruption_summary_by_session.csv`,
`results/detail_preservation.csv`, `results/metric_severity_correlation.csv`, `figures/fig01–fig08`, `docs/EVALUATION_REPORT.md`,
`docs/LIMITATIONS.md`, `tests/` (48 tests per README).

## Experimental validation still needed
Expert-graded or blinded quality rankings; repeated scans with controlled tip wear / known tip state; physically induced artefacts
(feedback-gain, scan-speed, vibration) on reference samples; tests on other instruments and scan sizes.
