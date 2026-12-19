"""Fast deterministic sanity checks for the Phase 3A feature extractor."""

from __future__ import annotations

import numpy as np

from src.phase3a2.physics_features import PHASE3A_FEATURES, extract_phase3a_features
from src.phase3a2.synthetic_validation import (
    STAGE_PATHS_PX,
    base_texture,
    perturb_states,
    render_sequence,
    stage_nm_from_px,
)


def extract(mechanism: str, magnitude: float, seed: int) -> dict:
    base = base_texture("amorphous", 1234)
    states, unlogged = perturb_states(base, mechanism, magnitude)
    stage = STAGE_PATHS_PX["moving"]
    hot = magnitude if mechanism == "hot_pixel" else 0.0
    frames, registered = render_sequence(
        states, 1000.0, stage, unlogged, seed, hot_z=hot
    )
    values, _ = extract_phase3a_features(
        frames, stage_nm_from_px(stage, 0.8929), 0.8929, 2.0, 1.0, registered
    )
    return values


def main() -> None:
    clean = extract("negative", 0.0, 80)
    drift = extract("drift", 0.4, 80)
    hot = extract("hot_pixel", 18.0, 80)
    for values in (clean, drift, hot):
        assert all(name in values for name in PHASE3A_FEATURES)
        assert all(np.isfinite(float(values[name])) for name in PHASE3A_FEATURES)
    assert drift["unlogged_drift_velocity_evidence"] > clean["unlogged_drift_velocity_evidence"] + 0.05
    assert hot["detector_coordinate_log_likelihood_ratio"] > clean["detector_coordinate_log_likelihood_ratio"]
    assert clean["minimum_valid_overlap"] > 0.8
    print("Phase 3A.2 feature sanity checks passed.")


if __name__ == "__main__":
    main()
