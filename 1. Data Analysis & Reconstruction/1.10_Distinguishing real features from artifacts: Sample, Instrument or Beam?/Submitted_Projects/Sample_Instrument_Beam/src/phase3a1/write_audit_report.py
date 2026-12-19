"""Write the reproducible Phase 3A.1 case audit table and technical report.

This module performs no feature extraction, fitting, classification, or prediction.
It converts the fixed diagnostic measurements and human-reviewed image observations
into documented Phase 3A.1 deliverables.
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a1"


CASE_NOTES = {
    "case-011": {
        "observation": "Frames 1-3 and 4-5 form two contrast/position regimes; the largest registered change appears at frame 4.",
        "coordinate_behavior": "No detector-fixed pixel or column evidence; a coherent residual displacement remains after logged-stage registration.",
        "temporal_mode": "Abrupt at frame 4 and persistent through frame 5.",
        "spatial_extent": "Predominantly global over the valid overlap.",
        "fourier_observation": "Radial and directional power change at frame 4, while high-q power is non-monotonic.",
        "detector_observation": "0 detector-fixed hot pixels and 0 detector columns.",
        "feature_failure": "Phase 2 retained residual RMS but not the direction, persistence, or change-point structure of the residual trajectory.",
        "interpretation": "The behavior is more consistent with an unlogged rigid displacement plus a global transfer-function change than with a localized specimen event.",
        "hypothesis": "Unlogged drift or stage-readout error; an accompanying optical step is possible but not identified.",
        "confidence": "moderate",
        "recommended_measurement": "Robust residual-velocity/step evidence combined with radial optical-step evidence.",
    },
    "case-017": {
        "observation": "A modest global contrast/spectral change develops across the sequence; geometric residuals remain small.",
        "coordinate_behavior": "One outlier persists in detector coordinates and none persists after specimen alignment.",
        "temporal_mode": "Weak progressive/global component with a persistent point defect.",
        "spatial_extent": "Global weak change plus one localized detector-fixed pixel.",
        "fourier_observation": "Small radial and directional redistribution, with no large high-q loss.",
        "detector_observation": "1 detector-fixed hot pixel, detector/specimen excess log evidence 2.18; no column.",
        "feature_failure": "A single modest defect can be diluted by global texture and specimen metadata when represented only by thresholded counts.",
        "interpretation": "The detector-coordinate comparison supplies direct instrument evidence even though the image-wide signature is subtle.",
        "hypothesis": "Persistent hot pixel with an additional weak optical or gain evolution.",
        "confidence": "moderate for the pixel; low for the global mechanism",
        "recommended_measurement": "Detector-versus-specimen coordinate log-likelihood ratio rather than a hard defect count.",
    },
    "case-020": {
        "observation": "The crystalline contrast changes globally between frames 2 and 3, with a pronounced change in apparent lattice orientation/transfer.",
        "coordinate_behavior": "No detector-fixed defect evidence; residual registration is sizable but not a clean monotone drift trajectory.",
        "temporal_mode": "Abrupt near frame 3 and persistent.",
        "spatial_extent": "Global across the registered field.",
        "fourier_observation": "Large radial redistribution and the largest directional/orientation change among the misclassified sample-like instrument cases.",
        "detector_observation": "0 detector-fixed hot pixels and 0 detector columns.",
        "feature_failure": "Phase 2 summarized Fourier endpoints and anisotropy range but did not encode a persistent radial or quadrupolar change point.",
        "interpretation": "A global optical transfer change explains the simultaneous real-space and Fourier redistribution without detector-fixed defects.",
        "hypothesis": "Defocus and/or two-fold astigmatism step; the five images do not uniquely separate them.",
        "confidence": "moderate",
        "recommended_measurement": "Radial CTF-step score plus complex second angular Fourier harmonic step.",
    },
    "case-021": {
        "observation": "Lattice contrast changes throughout the field and the residual displacement changes sign over the sequence.",
        "coordinate_behavior": "Candidate bright outliers are more specimen-following than detector-fixed; no detector column is selected.",
        "temporal_mode": "Early abrupt spectral change followed by non-monotone evolution.",
        "spatial_extent": "Global periodic contrast rather than isolated damage.",
        "fourier_observation": "Radial onset occurs at frame 2 and directional onset at frame 3; high-q power is nearly conserved overall.",
        "detector_observation": "0 detector-fixed versus 9 specimen-coordinate hot candidates; no column.",
        "feature_failure": "Periodic-lattice ambiguity and endpoint summaries obscure the onset ordering and sign-changing residual trajectory.",
        "interpretation": "The evidence favors a global imaging/registration change over a detector defect, but the exact optical mechanism is underdetermined.",
        "hypothesis": "Optical step with periodic registration ambiguity or an unlogged displacement.",
        "confidence": "low to moderate",
        "recommended_measurement": "Stage-constrained trajectory evidence with uncertainty plus radial/directional change-point timing.",
    },
    "case-045": {
        "observation": "Gold contrast and spatial-frequency content evolve across several frames without a large rigid residual.",
        "coordinate_behavior": "No detector-fixed defect; many specimen-coordinate bright candidates follow atomic contrast.",
        "temporal_mode": "Mostly progressive, which resembles dose response.",
        "spatial_extent": "Global to broadly distributed.",
        "fourier_observation": "Strong radial/directional redistribution and a roughly 6% high-q increase rather than monotone high-q loss.",
        "detector_observation": "0 detector-fixed versus 122 specimen-coordinate hot candidates; no column.",
        "feature_failure": "Phase 2 temporal monotonicity can map any progressive structural trajectory to beam even when the spectral sign is inconsistent with degradation.",
        "interpretation": "The change is specimen-following but globally modifies transfer; progression alone is insufficient evidence for beam damage.",
        "hypothesis": "Slow defocus/astigmatism drift or another instrument transfer evolution.",
        "confidence": "low to moderate",
        "recommended_measurement": "Competing optical-drift versus monotone-dose trajectory evidence using signed band-power changes.",
    },
    "case-048": {
        "observation": "Frames 4-5 show a large abrupt, persistent global contrast change relative to frames 1-3.",
        "coordinate_behavior": "No persistent hot pixel; one strong detector-coordinate column is absent in specimen coordinates.",
        "temporal_mode": "Abrupt at frame 4 and persistent.",
        "spatial_extent": "Global optical contrast plus a full detector column.",
        "fourier_observation": "Large radial and directional steps at frame 4 with increased high-q power.",
        "detector_observation": "1 detector column with detector score 31.39 and specimen score 0; no persistent pixel.",
        "feature_failure": "This case was correctly classified; it illustrates the value of explicit detector-coordinate column evidence and abruptness.",
        "interpretation": "Independent detector-column and global spectral evidence make the instrument origin comparatively unambiguous.",
        "hypothesis": "Column gain artifact accompanied by a global optical or gain step.",
        "confidence": "high for column; moderate for accompanying global change",
        "recommended_measurement": "Detector-coordinate column likelihood plus global gain/CTF step decomposition.",
    },
    "case-055": {
        "observation": "Biological contrast changes globally near frame 3 and remains altered, with little residual rigid motion.",
        "coordinate_behavior": "No detector-fixed pixels or columns.",
        "temporal_mode": "Abrupt persistent step that appears progressive under coarse five-frame summaries.",
        "spatial_extent": "Global across nearly the full valid overlap.",
        "fourier_observation": "Very large directional redistribution and anisotropy change, without monotone high-q loss.",
        "detector_observation": "0 detector-fixed hot pixels and 0 detector columns.",
        "feature_failure": "Endpoint and monotonicity features conflate an early persistent optical step with cumulative beam damage.",
        "interpretation": "The abrupt global anisotropy change is stronger evidence for an imaging-condition change than progressive structural loss.",
        "hypothesis": "Two-fold astigmatism and/or defocus step.",
        "confidence": "moderate",
        "recommended_measurement": "Complex quadrupole change point and explicit step-versus-dose model evidence.",
    },
    "case-067": {
        "observation": "Gold contrast evolves as the registered residual follows a coherent path, reaching its largest displacement late in the sequence.",
        "coordinate_behavior": "No detector-fixed defects; remaining motion is coherent after stage correction.",
        "temporal_mode": "Progressive/coherent rather than a single localized event.",
        "spatial_extent": "Global rigid/spectral evolution.",
        "fourier_observation": "Moderate radial/directional redistribution with approximately 6% high-q loss.",
        "detector_observation": "0 detector-fixed hot pixels and 0 detector columns.",
        "feature_failure": "This case was correctly classified, but residual RMS alone cannot distinguish coherent instrument drift from damage-biased registration.",
        "interpretation": "Directionally consistent residual motion supplies instrument evidence despite a beam-like high-q decline.",
        "hypothesis": "Unlogged drift, possibly with slow focus evolution.",
        "confidence": "moderate",
        "recommended_measurement": "Residual velocity magnitude, robust R-squared, and sign consistency with registration-confidence weighting.",
    },
    "case-073": {
        "observation": "A bright vertical line and multiple point outliers appear at fixed detector locations in frames 4-5.",
        "coordinate_behavior": "The dominant column and excess point persistence are substantially stronger in detector than specimen coordinates.",
        "temporal_mode": "Abrupt onset at frame 4 and persistent.",
        "spatial_extent": "One detector column plus sparse localized pixels; the column affects the full image height.",
        "fourier_observation": "The column introduces a horizontal Fourier streak and a large high-q increase at frame 4.",
        "detector_observation": "124 detector-fixed versus 58 specimen candidates; 1 detector column; detector column score 838.94.",
        "feature_failure": "This correctly classified case is the clearest positive control for coordinate-aware detector diagnostics.",
        "interpretation": "The coordinate-fixed line and points directly support detector origin; the Fourier streak is a consequence, not a specimen lattice change.",
        "hypothesis": "Detector column gain failure with hot pixels.",
        "confidence": "high",
        "recommended_measurement": "Uncertainty-marginalized detector-coordinate pixel/column likelihood ratio.",
    },
    "case-079": {
        "observation": "Biological texture changes globally: frames 3-4 have stronger fine contrast, while frame 5 returns toward a lower-contrast state.",
        "coordinate_behavior": "No convincing detector-fixed persistence and only subpixel non-monotone residual motion.",
        "temporal_mode": "Abrupt, non-monotone and partially reversible.",
        "spatial_extent": "Global rather than localized.",
        "fourier_observation": "Large radial and directional changes; anisotropy collapses after frame 2 and high-q power rises rather than progressively decaying.",
        "detector_observation": "0 detector-fixed hot pixels/columns; isolated specimen-coordinate candidates are not detector evidence.",
        "feature_failure": "Endpoint structural magnitude resembles sample variation, while Phase 2 lacks reversibility and optical change-point descriptors.",
        "interpretation": "A reversible global transfer change is more compatible with imaging optics than irreversible specimen damage.",
        "hypothesis": "Defocus/astigmatism switching; exact aberration cannot be identified from these five frames alone.",
        "confidence": "moderate",
        "recommended_measurement": "Radial CTF and complex quadrupole trajectories with step persistence/reversal encoding.",
    },
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_summary(measurements: list[dict[str, str]]) -> list[dict[str, str]]:
    instruments = [row for row in measurements if row["audit_role"] == "instrument"]
    rows: list[dict[str, str]] = []
    for measurement in instruments:
        case = measurement["case"]
        note = CASE_NOTES[case]
        rows.append(
            {
                "case": case,
                "specimen": measurement["specimen"],
                "phase2_oof_prediction": measurement["phase2_prediction"],
                "phase2_correct": measurement["phase2_correct"],
                **note,
            }
        )
    destination = RESULTS / "physical_audit_summary.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def fmt(value: str, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def write_report(measurements: list[dict[str, str]], summary: list[dict[str, str]]) -> None:
    by_case = {row["case"]: row for row in measurements}
    correct = [row for row in summary if row["phase2_correct"] == "True"]
    as_sample = [row for row in summary if row["phase2_oof_prediction"] == "sample"]
    as_beam = [row for row in summary if row["phase2_oof_prediction"] == "beam"]

    case_lines = []
    for row in summary:
        measure = by_case[row["case"]]
        case_lines.extend(
            [
                f"### {row['case']} — {row['specimen']} — Phase 2 OOF: {row['phase2_oof_prediction']}",
                "",
                f"**Observation.** {row['observation']} {row['coordinate_behavior']} "
                f"The temporal behavior is {row['temporal_mode'].lower()} The spatial extent is {row['spatial_extent'].lower()}",
                "",
                f"**Measured evidence.** Residual-shift RMS is {fmt(measure['residual_shift_rms_px'])} px; "
                f"endpoint radial/directional profile distances are {fmt(measure['radial_profile_l1_end'])}/"
                f"{fmt(measure['directional_profile_l1_end'])}; high-frequency change is "
                f"{100 * float(measure['high_frequency_change']):+.1f}%. {row['fourier_observation']} "
                f"{row['detector_observation']}",
                "",
                f"**Interpretation.** {row['interpretation']}",
                "",
                f"**Hypothesis ({row['confidence']} confidence).** {row['hypothesis']}",
                "",
                f"**Why the 20 features can fail / next measurement.** {row['feature_failure']} "
                f"Prioritize {row['recommended_measurement'].lower()}",
                "",
            ]
        )

    report = rf"""# Phase 3A.1 — Physical audit of instrument classification failures

## Scope and conclusion

This audit examines all ten labeled development cases whose ground-truth origin is `instrument`, using the frozen
Phase 2 registration and detector diagnostics plus seven fixed sample/beam controls. It does not fit a classifier,
implement any proposed feature, access hidden test labels, or generate competition predictions.

The Phase 2 repeated-stratified out-of-fold (OOF) LDA-with-specimen model correctly identifies {len(correct)}/10
instrument cases. Five are assigned to sample ({', '.join(row['case'] for row in as_sample)}) and two to beam
({', '.join(row['case'] for row in as_beam)}). The failures do not have one common cause. The audit supports three
measurement gaps:

1. **Optical change points:** abrupt global radial and/or directional Fourier redistribution is not represented by an
   explicit contrast-transfer-function (CTF) or two-fold astigmatism trajectory.
2. **Trajectory shape:** the existing endpoint, slope and monotonicity summaries do not cleanly distinguish a persistent
   step, a reversible switch, coherent drift and a cumulative dose response.
3. **Soft coordinate evidence:** detector pixel/column counts are useful when strong, but near-threshold evidence should
   be compared probabilistically in detector and specimen coordinates.

The exact instrument mechanism is not provided by the labels. Accordingly, observations, physical interpretations and
mechanism hypotheses are separated below. Defocus and two-fold astigmatism are not claimed as ground truth.

## Data provenance and frozen analysis choices

- Development labels and five-frame sequences come from the pinned official checkout recorded at the Phase 2 checkpoint.
- Instrument census: `011, 017, 020, 021, 045, 048, 055, 067, 073, 079`.
- Fixed controls: sample `003, 004, 009, 031, 070`; beam `001, 051`.
- Phase 2 predictions are aggregated repeated-stratified OOF predictions for `lda_with_specimen`, not fitted-development
  predictions.
- Images are analyzed in raw counts and after the Phase 2 Anscombe transform and stage-constrained registration.
- All registered comparisons use the valid common-overlap mask; spatial frequency is reported in inverse ångström from
  the supplied pixel-size calibration.

## Diagnostic methodology

For raw counts \(I_t(x)\), Poisson variance is stabilized as

\[
A_t(x)=2\sqrt{{\max(I_t(x),0)+3/8}}.
\]

The logged-stage displacement supplies the registration prior. Phase-correlation refinement yields the total shift;
the residual displacement shown in the figures is the refined shift minus the logged-stage prediction. Registered
difference maps are \(D_t=A_t^{{reg}}-A_1^{{reg}}\) on the pairwise valid overlap only.

A Hann-windowed, mean-subtracted registered frame gives power

\[
P_t(q_x,q_y)=|\mathcal{{F}}\{{w(x)[A_t^{{reg}}(x)-\bar A_t]\}}|^2,
\]

normalized by total power. Radial profiles average \(P_t\) in physical \(|q|\) bins; directional profiles average it in
angle modulo 180 degrees. Detector persistence compares robust Poisson-corrected outlier tracks before registration
(detector coordinates) with the same analysis after specimen alignment.

These diagnostics validate candidate measurements; they are not new model inputs in this phase.

## Case-by-case audit

{chr(10).join(case_lines)}
## Cross-case physical interpretation

- **Direct detector evidence:** case 073 is the strongest positive control, with a fixed column, fixed point outliers and
  the expected Fourier streak. Case 048 has strong detector-coordinate column evidence without persistent pixels.
  Case 017 contains one modest detector-fixed pixel that a hard-count representation can underweight.
- **Optical-transfer candidates:** cases 020, 055 and 079 show global radial/directional redistribution with abrupt or
  reversible temporal structure. These patterns are compatible with defocus/astigmatism changes, but aberration
  parameters cannot be uniquely recovered from five intensity images.
- **Residual-motion candidates:** cases 011 and 067 retain coherent motion after logged-stage correction. Case 021 also
  has residual ambiguity, but its periodic lattice makes a discrete registration alias a serious confounder.
- **Beam-like instrument evolution:** cases 045 and 055 explain the two instrument-to-beam errors. Their changes extend
  over time, but signed high-q and directional behavior do not provide a simple monotone-loss signature. Explicit
  competition between step/optical-drift and dose-response trajectories is needed.

The sample and beam controls establish that large registered differences alone are not diagnostic: specimen changes
can follow the aligned specimen, and beam cases can be progressive and spatially heterogeneous. Instrument evidence
must therefore combine coordinate frame, spatial extent, Fourier symmetry and temporal form.

## Prioritized proposed measurements (not implemented)

The full definitions, expected class responses, confounders, validation experiments and cost estimates are in
`proposed_feature_dictionary.csv`. The priority order is:

1. `ctf_radial_step_score` — robust persistent radial Fourier change point.
2. `fourier_quadrupole_step` — magnitude and phase step of the second angular harmonic.
3. `unlogged_drift_velocity_evidence` — robust velocity, fit quality, step and sign consistency.
4. `robust_global_gain_step` — overlap-restricted median log-ratio and spatial MAD.
5. `detector_coordinate_log_likelihood_ratio` — soft detector-versus-specimen persistence evidence.
6. `step_vs_dose_trajectory_evidence` — direct step-model versus monotone-dose-model comparison.
7. `difference_field_participation_ratio` — multiscale spatial support of change energy.

The first three target the five sample-like instrument failures most directly. Features 4–7 should be added only if
their synthetic validation demonstrates non-redundant information.

## Required synthetic validation before implementation

1. Render fixed specimens with controlled defocus steps and independent two-fold astigmatism magnitude/azimuth sweeps;
   include crystalline and amorphous specimens, several count levels, pixel sizes and stage paths.
2. Inject subpixel constant-velocity drift, abrupt displacement and stage-readout error; quantify bias and lattice-alias
   failures relative to known motion.
3. Inject hot pixels and signed gain columns over amplitude, persistence and stage-motion grids; verify that coordinate
   likelihood remains calibrated when bright atomic columns are present.
4. Compare matched persistent-step, reversible-step, linear-dose, saturating-dose and delayed-damage trajectories using
   only five frames. Reject trajectory features whose sign is unstable under noise.
5. Inject global gain, global blur/CTF, localized defects and diffuse damage at matched difference energy to validate
   spatial participation and confounding by field-of-view changes.

## Limitations

- Only ten instrument cases and five time points per case are available; the audit is descriptive, not an estimate of
  population prevalence.
- The simulator's class label identifies origin, not the exact aberration or detector mechanism.
- Pixel calibration supports reciprocal-space axes, but calibration error and changing valid support remain confounders.
- Some periodic crystalline cases admit multiple plausible subpixel registrations.
- OOF probabilities are used only to identify Phase 2 errors; no post-hoc reclassification or performance estimate is
  reported here.
- Findings from simulated data do not establish generalization to experimental TEM.

## Reproducibility and Phase 3A.2 gate

Run from the project root with the Phase 2 environment:

```powershell
.\.venv\Scripts\python.exe -m src.phase3a1.audit_instrument_failures
.\.venv\Scripts\python.exe -m src.phase3a1.write_audit_report
.\.venv\Scripts\python.exe -m src.phase3a1.verify_audit
```

Phase 3A.1 stops at the audit and feature proposals. No proposed feature should be implemented until team review and
explicit authorization to begin Phase 3A.2.
"""
    (RESULTS / "PHASE3A1_PHYSICAL_AUDIT_REPORT.md").write_text(report, encoding="utf-8")


def write_readme() -> None:
    text = r"""# Phase 3A.1 deliverables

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
"""
    (RESULTS / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    measurements = read_rows(RESULTS / "physical_audit_measurements.csv")
    summary = write_summary(measurements)
    write_report(measurements, summary)
    write_readme()
    print(f"Wrote {len(summary)} instrument audit rows and Phase 3A.1 report to {RESULTS}")


if __name__ == "__main__":
    main()
