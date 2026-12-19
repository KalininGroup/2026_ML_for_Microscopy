"""Repeated-stratified feature-family ablations for the logistic model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import MODEL_FEATURES
from .modeling import add_physics_scores, challenge_metrics, nested_predictions, ORIGINS


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase2"

FAMILIES = {
    "registration": [
        "stage_alignment_gain",
        "unlogged_shift_rms_px",
        "registration_confidence_median",
        "registered_ncc_end",
    ],
    "detector": [
        "detector_hot_log",
        "detector_hot_excess_log",
        "detector_column_log",
        "detector_column_excess_log",
    ],
    "fourier": [
        "fft_power_redistribution",
        "fft_high_frequency_loss",
        "fft_anisotropy_change",
        "fft_orientation_change_deg",
    ],
    "temporal_intensity": [
        "noise_corrected_change_end",
        "structural_change_slope",
        "structural_change_monotonicity",
        "change_abruptness",
        "change_localization",
        "intensity_fractional_slope",
        "contrast_fractional_slope",
        "damage_rate_per_1000_eA2",
    ],
}


def main() -> None:
    data = pd.read_csv(RESULTS / "features_v2_all_cases.csv", keep_default_na=False)
    dev = add_physics_scores(data[data.split == "dev"].copy()).reset_index(drop=True)
    y = dev.origin.to_numpy()
    groups = dev.specimen.to_numpy()
    rows = []
    for family, removed in FAMILIES.items():
        features = [name for name in MODEL_FEATURES if name not in removed]
        probabilities, _ = nested_predictions(
            dev[features],
            y,
            groups,
            model_name="logistic",
            with_metadata=False,
            protocol="repeated_stratified",
            feature_names_override=features,
        )
        predictions = ORIGINS[np.argmax(probabilities, axis=1)]
        metrics = challenge_metrics(y, predictions, dev.specimen.to_numpy())
        rows.append(
            {
                "ablation": f"remove_{family}",
                "n_features": len(features),
                "accuracy_percent": metrics["accuracy_percent"],
                "macro_f1_percent": metrics["macro_f1_percent"],
                "contested_macro_f1_percent": metrics["contested_macro_f1_percent"],
                "challenge_style_score": metrics["challenge_style_score"],
            }
        )
        print(rows[-1], flush=True)
    full = pd.read_csv(RESULTS / "model_performance.csv")
    reference = full[(full.model == "logistic_no_specimen") & (full.protocol == "repeated_stratified")].iloc[0]
    rows.append(
        {
            "ablation": "full_feature_set",
            "n_features": len(MODEL_FEATURES),
            "accuracy_percent": reference.accuracy_percent,
            "macro_f1_percent": reference.macro_f1_percent,
            "contested_macro_f1_percent": reference.contested_macro_f1_percent,
            "challenge_style_score": reference.challenge_style_score,
        }
    )
    pd.DataFrame(rows).sort_values("challenge_style_score", ascending=False).to_csv(
        RESULTS / "feature_family_ablation.csv", index=False
    )


if __name__ == "__main__":
    main()
