"""Write the reproducible Phase 3A.2 technical report from frozen CSV outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a2"


def fmt(value: float) -> str:
    return f"{value:.3f}"


def main() -> None:
    decisions = pd.read_csv(RESULTS / "feature_decisions.csv")
    validation = pd.read_csv(RESULTS / "synthetic_validation_summary.csv")
    dev = pd.read_csv(RESULTS / "development_feature_diagnostics.csv")
    redundancy = pd.read_csv(RESULTS / "feature_redundancy_summary.csv")
    audit = pd.read_csv(ROOT / "results" / "phase3a1" / "case_selection.csv")

    retained = decisions.loc[decisions.recommendation.eq("retain")].merge(validation, on="feature", suffixes=("", "_v"))
    rejected = decisions.loc[decisions.recommendation.eq("reject")]
    instruments = dev.loc[dev.origin.eq("instrument")].merge(
        audit[["case", "phase2_prediction"]], on="case", how="left"
    )

    validation_rows = "\n".join(
        f"| `{r.feature}` | {fmt(r.validation_auc)} | {fmt(r.magnitude_spearman)} | "
        f"{fmt(r.count_level_relative_spread)} | {fmt(r.median_extraction_time_s)} |"
        for r in retained.itertuples()
    )
    instrument_rows = "\n".join(
        f"| {r.case} | {r.specimen} | {r.phase2_prediction} | {fmt(r.ctf_radial_step_score)} | "
        f"{fmt(r.fourier_quadrupole_step)} | {fmt(r.unlogged_drift_velocity_evidence)} | "
        f"{fmt(r.step_vs_dose_trajectory_evidence)} | {fmt(r.detector_coordinate_log_likelihood_ratio)} |"
        for r in instruments.sort_values("case").itertuples()
    )
    redundancy_rows = "\n".join(
        f"| `{r.phase3a_feature}` | `{r.closest_phase2_feature}` | {fmt(r.absolute_spearman)} |"
        for r in redundancy.itertuples()
    )
    rejected_text = "; ".join(f"`{r.feature}` — {r.decision_rationale}" for r in rejected.itertuples())

    report = r"""# Phase 3A.2 — Physics-based feature development and synthetic validation

## Executive summary

Phase 3A.2 implemented the five prespecified physical measurements and evaluated two optional candidates without
training or tuning a classifier. Six measurements are retained for later fold-contained model evaluation. The
`difference_field_participation_ratio` is rejected because its held-out synthetic discrimination and magnitude
response were weak. The exchange table preserves all 20 Phase 2 features and appends six finite Phase 3A features
for each of the 30 labeled development cases; it contains neither labels nor predictions.

The strongest controlled results were coherent residual velocity (AUC 1.000), step-versus-dose trajectory evidence
(AUC 0.941), and robust global gain step (AUC 0.916). Radial optical-transfer and detector-coordinate evidence were
only moderately discriminative (AUC 0.692 and 0.703) and must be interpreted conditionally. These are mechanism-
specific synthetic tests, not estimates of multiclass classification performance or real-experiment generalization.

## Scope and safeguards

- Work used only public labeled development cases and controlled synthetic sequences. No hidden test label was
  accessed or inferred, and no official test prediction was generated.
- No classifier was trained, retrained, selected, or evaluated. Development labels appear only in a separate
  diagnostic table and figures; the teammate exchange CSV is label-free.
- Phase 1, Phase 2, and Phase 3A.1 outputs remain unchanged.
- The TEM-view simulator was pinned at commit `54f8bba11a448ea0872020695580ede2923d27b8` for supported optical
  perturbations. Array-level filters and blur trajectories are explicitly treated as surrogates, not physical TEM
  defocus, astigmatism, or damage simulations.

## Methods

All image-domain measurements use raw counts where absolute intensity matters and Anscombe-stabilized or mean-
normalized images where Poisson variance or multiplicative exposure would otherwise dominate. Registration is the
Phase 2 stage-constrained subpixel method, and comparisons use only common valid overlap.

### 1. Radial optical-transfer step

For frame $t$, radial power is normalized inside the valid frequency support and represented as
$p_t(q)=\\log[(P_t(q)+\\epsilon)/\\sum_q(P_t(q)+\\epsilon)]$, with calibrated $q$ in Å⁻¹. Candidate persistent
onsets compare balanced pre/post means over 0.04–0.85 Nyquist:

$$S_{{rad}}=\\max_k \\|\\bar p_{{<k}}-\\bar p_{{\\ge k}}\\|_2
\\frac{B_k}{B_k+W_k+0.01}.$$

This dimensionless score is evidence for radial transfer redistribution, not a direct defocus estimate. It can also
respond to thickness, damage, cropping, low counts, or anisotropic transfer changes.

### 2. Complex Fourier quadrupole step

Within calibrated frequency annuli,
$Q_2(t)=\\sum P_t(q,\\theta)e^{{2i\\theta}}/\\sum P_t(q,\\theta)$. The feature is the largest stability-weighted
pre/post complex distance $|\\bar Q_{{2,<k}}-\\bar Q_{{2,\\ge k}}|$. Magnitude and orientation are preserved in
diagnostic traces, and three frequency sub-bands are retained. A narrow detector-axis wedge is excluded to reduce
column-streak contamination. Directional specimen changes and weak-anisotropy orientation instability remain
confounders; this is not a calibrated astigmatism estimate.

### 3. Unlogged drift velocity evidence

Residual displacement is refined registration minus the displacement predicted from logged stage position. Weighted
two-dimensional regression against time gives velocity $v$ and $R^2$. The reported evidence is

$$S_{{drift}}=|v|\\sqrt{{R^2}}CW,$$

in pixels s⁻¹, where $C$ is directional consistency and $W$ is registration reliability. Abrupt residual steps and
lattice-alias risk are separate diagnostics. Pixel calibration error, periodic lattice aliases, and damage-biased
registration can mimic drift.

### 4. Competing temporal models

Fixed constant, persistent-step, reversible-step, progressive-linear, and saturating templates are compared for
radial, complex-quadrupole, and structural-change trajectories. No unconstrained nonlinear fit is performed with only
five frames. The dimensionless score is

$$S_{{traj}}=[\\min BIC_{{dose}}-\\min BIC_{{step/reversible}}]/5,$$

including a family multiplicity penalty. Positive values favor step/reversible behavior; negative values favor
progressive or saturating behavior. Abrupt beam events and slow optical drift remain intrinsically ambiguous.

### 5. Detector-coordinate evidence

Anscombe residuals identify same-sign, at-least-two-frame pixel and column excesses in the common valid crop. The
score is a motion- and reliability-weighted difference between the strongest detector-coordinate and specimen-
aligned excesses. Positive values favor detector-fixed structure and negative values favor specimen-following
structure. The historical interface name `detector_coordinate_log_likelihood_ratio` is retained, but the output is a
continuous evidence score—not a statistically calibrated likelihood ratio or probability. Static or very small
stage motion is a fundamental identifiability limitation.

### 6. Robust global gain step

For adjacent registered frames, the robust log-ratio median $m_t$ and MAD measure spatial uniformity:

$$S_{{gain}}=\\max_t |m_t|\\frac{{|m_t|}}{{|m_t|+1.4826\\,MAD_t}},\quad
m_t=median\\left[\\log\\frac{{I_t+3/8}}{{I_{{t-1}}+3/8}}\\right].$$

Units are log intensity ratio. Global specimen composition changes can still confound this detector/illumination
measurement.

## Synthetic validation design

The frozen suite contains 1,280 five-frame sequences spanning crystalline and amorphous textures, 300 and 3,000
electron count levels, multiple perturbation magnitudes, static and moving stage paths, subpixel drift, abrupt
displacement, hot pixels, gain columns, optical steps, reversible optics, progressive/saturating damage surrogates,
localized specimen changes, and negative controls. Calibration and validation seed ranges are disjoint.

TEM-view itself generated focus and two-fold astigmatism acquisitions for graphene-like crystalline and biological
amorphous specimens. Poisson resampling and stage translation were applied afterward. Unsupported mechanisms used
documented array perturbations. In particular, radial/anisotropic filters and blurred trajectories are controlled
surrogates and must not be equated with physical defocus, astigmatism, or radiation damage.

| Retained feature | Held-out AUC | Magnitude Spearman ρ | Count-level relative spread | Median extraction s |
|---|---:|---:|---:|---:|
{validation_rows}

The AUC columns answer narrowly defined mechanism-versus-control questions specified in
`synthetic_validation_summary.csv`; they are not directly comparable to challenge accuracy. Count-level spread
exposes substantial low-count sensitivity for the quadrupole, trajectory, and detector measurements. Median feature
extraction time was about 0.02–0.03 s per synthetic sequence when registration was supplied.

## Development-only physical findings

The following table is exploratory and must not be treated as independent validation. OOF predictions are reproduced
only to identify the seven previously audited Phase 2 instrument errors; they were never used to fit thresholds.

| Case | Specimen | Phase 2 OOF | Radial | Quadrupole | Drift | Step–dose | Detector evidence |
|---|---|---|---:|---:|---:|---:|---:|
{instrument_rows}

Interpretation of the seven errors is heterogeneous:

- `case-017` has positive detector-coordinate evidence, consistent with the Phase 3A.1 persistent-pixel observation,
  but only modest global optical evidence.
- `case-020` has radial/quadrupole redistribution and strong step-over-dose evidence, supporting an abrupt global
  transfer change rather than a simple progressive-damage signature.
- `case-021` remains ambiguous: its optical and detector scores are weak or specimen-favoring despite an abrupt
  registered change.
- `case-045` has strong radial/quadrupole redistribution but a slightly dose-favoring temporal score; slow optical
  evolution and progressive specimen change cannot be resolved from five frames.
- `case-055` has the largest instrument-case quadrupole step but dose-favoring temporal evidence and no detector-fixed
  support; the optical-versus-beam interpretation remains uncertain.
- `case-011` is weak across the new measurements and remains a difficult low-signal crystalline case.
- `case-079` has a large quadrupole change but negative detector evidence; reversible optical evolution is plausible,
  yet specimen-following change remains a confounder.

Correctly classified instrument cases act as descriptive positive controls: `case-048` has strong step-versus-dose
evidence plus positive detector evidence, `case-067` retains coherent-motion evidence, and `case-073` has the largest
radial and detector-coordinate signals. These observations support complementary evidence channels rather than a
single instrument threshold.

Specimen-stratified plots reveal material dependence in several measurements, especially Fourier quadrupole and gain
step. Therefore later model evaluation must compare metadata-free and metadata-aware variants and keep all scaling,
imputation, selection, and tuning inside training folds.

## Redundancy and decisions

| Phase 3A feature | Closest preserved Phase 2 feature | |ρ| on 30 development cases |
|---|---|---:|
{redundancy_rows}

No retained feature crosses the predeclared near-duplicate threshold of |ρ| ≥ 0.80. The optional gain score is kept
because its controlled mechanism response is strong and it represents an abrupt spatially uniform log-ratio rather
than a temporal intensity slope. Correlation on 30 development cases is descriptive and does not establish
independence.

Rejected: {rejected_text}

## Feature exchange contract

`development_features_phase3a2.csv` is keyed by `case`, has exactly one row for each of 30 development cases,
preserves the exact 20 Phase 2 model features, appends six retained measurements, and explicitly records validity and
missing reasons. All 30 measurements are currently valid. The table contains specimen metadata for controlled
metadata-ablation work but contains no origin label, OOF prediction, inferred test label, scaling, or imputation.
`extract_phase3a_features` is reusable on a single five-frame case and does not access labels.

## Remaining limitations

1. Five frames provide little temporal identifiability; persistent steps, slow drift, and saturating change can share
   similar trajectories.
2. TEM-view validates supported optical changes in simulation, but simulator realism and the limited specimen family
   do not establish validity for experimental TEM.
3. Radial and quadrupole scores are transfer-change evidence, not calibrated defocus/astigmatism parameters.
4. Detector-versus-specimen evidence becomes weak when stage displacement is small or uncertain.
5. Periodic crystals can create registration aliases; confidence weighting reduces but cannot eliminate them.
6. Count-level robustness is uneven, particularly for quadrupole and detector evidence.
7. Development class plots reuse the 30 labeled cases and are exploratory; they cannot justify feature thresholds or
   claims of performance improvement.

## Recommendation for the next review gate

Freeze the six retained extractors and their parameters, then let the Phase 3B modeling work evaluate them with
preprocessing and selection wholly inside repeated stratified and leave-one-specimen-out folds. Before any final test
extraction, the team should review the static-stage detector limitation, periodic-alias diagnostics, and exact TEM-view
checkout procedure. Phase 3A.2 stops here: no model development or competition prediction is included.
"""
    report = (
        report.replace("{validation_rows}", validation_rows)
        .replace("{instrument_rows}", instrument_rows)
        .replace("{redundancy_rows}", redundancy_rows)
        .replace("{rejected_text}", rejected_text)
        .replace("{{", "{")
        .replace("}}", "}")
        .replace("\\\\", "\\")
    )
    (RESULTS / "PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md").write_text(report, encoding="utf-8")
    print(f"Wrote {RESULTS / 'PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md'}")


if __name__ == "__main__":
    main()
