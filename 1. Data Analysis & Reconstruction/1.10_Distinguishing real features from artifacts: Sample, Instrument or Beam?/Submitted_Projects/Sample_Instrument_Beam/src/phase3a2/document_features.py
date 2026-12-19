"""Create the Phase 3A.2 retention decisions and complete feature dictionary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a2"


DEFINITIONS = [
    {
        "priority": 1,
        "feature": "ctf_radial_step_score",
        "physical_motivation": "Detect a persistent global radial redistribution of Fourier power compatible with a contrast-transfer change.",
        "mathematical_definition": "Maximum balanced pre/post regime distance of smoothed log normalized radial power profiles over 0.04-0.85 Nyquist, multiplied by between/(between+within+0.01).",
        "units": "dimensionless log-power distance",
        "parameters": "64 radial bins; Gaussian profile smoothing sigma=1 bin; physical q axis from pixel_A; candidate onsets frames 2-4.",
        "expected_response": "Large for a persistent radial optical transfer step; smaller for constant behavior; may respond to damage, thickness, or astigmatism.",
        "limitations": "Not a defocus estimate. Low-count sensitivity is limited and other global spectral changes are confounders.",
        "recommendation": "retain",
        "decision_rationale": "Retained as conditional radial optical evidence because TEM-view focus-step magnitude response is monotone, despite only moderate held-out discrimination at low counts.",
    },
    {
        "priority": 2,
        "feature": "fourier_quadrupole_step",
        "physical_motivation": "A change in two-fold optical anisotropy changes the complex second angular harmonic while static specimen anisotropy cancels temporally.",
        "mathematical_definition": "Maximum balanced persistent pre/post change in Q2=sum(P exp(2 i theta))/sum(P), with stability penalty.",
        "units": "dimensionless complex-harmonic distance",
        "parameters": "0.10-0.78 Nyquist annulus; detector-axis wedge |qy|<=0.035 Nyquist excluded; three diagnostic q sub-bands.",
        "expected_response": "Large for persistent astigmatism magnitude or orientation changes; small for fixed anisotropy.",
        "limitations": "Directional specimen change, low anisotropy, cropping, and residual detector streaks can confound it; it is not a calibrated astigmatism estimate.",
        "recommendation": "retain",
        "decision_rationale": "Retained after held-out TEM-view astigmatism discrimination and positive magnitude response.",
    },
    {
        "priority": 3,
        "feature": "unlogged_drift_velocity_evidence",
        "physical_motivation": "Instrument drift produces a coherent residual trajectory after subtracting logged stage motion.",
        "mathematical_definition": "|v| sqrt(R2) C W from weighted two-dimensional residual-versus-time regression, where C is directional consistency and W is registration reliability.",
        "units": "pixels per second",
        "parameters": "Five frames; reliability=confidence_gap/(confidence_gap+0.01); weighted least squares; separate abrupt-step diagnostic retained.",
        "expected_response": "Rises with coherent unlogged velocity; suppressed for incoherent or low-confidence residuals.",
        "limitations": "Periodic lattice aliases, calibration errors, and damage-biased registration can imitate motion; evidence is not proof of stage drift.",
        "recommendation": "retain",
        "decision_rationale": "Retained after perfect held-out separation and near-monotone response to injected subpixel velocity.",
    },
    {
        "priority": 4,
        "feature": "step_vs_dose_trajectory_evidence",
        "physical_motivation": "Instrument interventions are often persistent or reversible steps, whereas beam damage more often accumulates with dose.",
        "mathematical_definition": "(best BIC of linear/saturating dose templates - best BIC of persistent/reversible step templates)/number of observations, using radial-PC, complex Q2, and structural-change trajectories.",
        "units": "dimensionless BIC evidence per observation",
        "parameters": "Fixed enumerated templates only; family multiplicity penalty; no unconstrained nonlinear fitting; four signed/unsigned signals where nonconstant.",
        "expected_response": "Positive favors step/reversible optics; negative favors progressive/saturating dose response.",
        "limitations": "Only five frames; abrupt beam events and slow optical drift remain ambiguous; BIC evidence is not a posterior probability.",
        "recommendation": "retain",
        "decision_rationale": "Retained after strong held-out separation of TEM-view optical sequences from progressive and saturating damage surrogates.",
    },
    {
        "priority": 5,
        "feature": "detector_coordinate_log_likelihood_ratio",
        "physical_motivation": "Detector defects remain fixed before specimen alignment, while atomic or specimen features remain coherent after alignment.",
        "mathematical_definition": "Motion/reliability-weighted difference of continuous same-sign two-frame excess scores for the strongest detector- versus specimen-coordinate pixels and columns.",
        "units": "dimensionless continuous evidence score",
        "parameters": "Pixel excess threshold 4.5 stabilized-z, top 32; column threshold 5, top 8; common valid crop; column contribution weight 0.65.",
        "expected_response": "Positive values favor detector-fixed pixels/columns; negative values favor specimen-following structure.",
        "limitations": "Historical interface name retained, but the score is not a calibrated likelihood ratio or probability. Static/very small stage motion is intrinsically weak evidence.",
        "recommendation": "retain",
        "decision_rationale": "Retained after held-out moving-stage hot-pixel/column validation; static-stage cases are explicitly marked low-identifiability.",
    },
    {
        "priority": 6,
        "feature": "robust_global_gain_step",
        "physical_motivation": "A beam-current, exposure, or detector-gain change creates a spatially uniform adjacent-frame log-ratio.",
        "mathematical_definition": "Maximum |median log((I_t+3/8)/(I_t-1+3/8))| times |median|/(|median|+1.4826 MAD), on valid aligned overlap.",
        "units": "log intensity ratio",
        "parameters": "Four adjacent-frame comparisons; onset and signed ratio retained as diagnostics.",
        "expected_response": "Large for abrupt global gain changes and suppressed for spatially heterogeneous change.",
        "limitations": "Abrupt mass-thickness or field-of-view composition changes can look global; interpolation affects ratio-map MAD.",
        "recommendation": "retain",
        "decision_rationale": "Retained as a physically distinct optional measurement after strong held-out gain-step discrimination and monotone magnitude response.",
    },
    {
        "priority": 7,
        "feature": "difference_field_participation_ratio",
        "physical_motivation": "Global optical changes distribute difference energy broadly, while localized defects concentrate it.",
        "mathematical_definition": "Maximum over adjacent frames of (sum E)^2/(N sum E^2), E=max(delta^2-nu,0), on valid overlap.",
        "units": "fraction of valid pixels",
        "parameters": "Anscombe images smoothed at sigma=1 pixel; Phase 2 stabilized-noise floor nu.",
        "expected_response": "Higher for broad change and lower for sparse local change.",
        "limitations": "Diffuse damage and residual misregistration are broad; low signal leaves unstable support; response to magnitude is weak.",
        "recommendation": "reject",
        "decision_rationale": "Rejected because held-out mechanism discrimination and magnitude response were insufficient; it adds complexity without reliable specificity.",
    },
]


def main() -> None:
    summary = pd.read_csv(RESULTS / "synthetic_validation_summary.csv")
    definitions = pd.DataFrame(DEFINITIONS)
    dictionary = definitions.merge(summary, on="feature", how="left")
    dictionary.to_csv(RESULTS / "phase3a2_feature_dictionary.csv", index=False)
    dictionary[
        [
            "priority", "feature", "recommendation", "decision_rationale",
            "validation_auc", "magnitude_spearman", "count_level_relative_spread",
        ]
    ].to_csv(RESULTS / "feature_decisions.csv", index=False)
    print(dictionary[["priority", "feature", "recommendation", "validation_auc", "magnitude_spearman"]].to_string(index=False))


if __name__ == "__main__":
    main()
