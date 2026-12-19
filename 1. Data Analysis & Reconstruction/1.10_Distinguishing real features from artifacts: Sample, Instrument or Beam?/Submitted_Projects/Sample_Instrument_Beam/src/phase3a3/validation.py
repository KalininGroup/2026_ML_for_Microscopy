"""Focused independent validation of the frozen Phase 3A.2 feature pipeline.

This module does not change Phase 2 registration or Phase 3A.2 features.  It
adds separate end-to-end, detector, temporal, and azimuth audit datasets.
Ground-truth displacement is used only for evaluation and for the explicitly
labelled ideal-registration comparator.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.metrics import roc_auc_score

from src.phase2.detector import column_coherence, column_z, local_positive_z
from src.phase2.registration import common_valid_mask, register_series
from src.phase3a2.physics_features import _crop_from_mask, _soft_track_score, extract_phase3a_features
from src.phase3a2.synthetic_validation import (
    anisotropic_transfer_surrogate,
    base_texture,
    known_registration,
    radial_transfer_surrogate,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a3"
FOV_SHAPE = (96, 96)
SOURCE_SHAPE = (160, 160)
FRAME_INTERVAL_S = 2.0
STAGE_PATHS = {
    "static": np.zeros((5, 2), dtype=float),
    "moving": np.array([[0, 0], [0.5, -0.25], [1.0, 0.4], [0.3, 0.8], [-0.5, 0.2]], dtype=float),
    "small": np.array([[0, 0], [0.10, -0.05], [0.20, 0.05], [0.12, 0.15], [-0.05, 0.08]], dtype=float),
}


def _crop_shifted(source: np.ndarray, shift_xy: np.ndarray) -> np.ndarray:
    """Translate by cropping a larger source, so the detector FOV has no padded boundary."""
    h, w = FOV_SHAPE
    y0 = (source.shape[0] - h) / 2.0
    x0 = (source.shape[1] - w) / 2.0
    yy, xx = np.indices(FOV_SHAPE, dtype=float)
    coordinates = np.array([yy + y0 + shift_xy[1], xx + x0 + shift_xy[0]])
    return map_coordinates(source, coordinates, order=3, mode="reflect", prefilter=True)


def _states(base: np.ndarray, mechanism: str, angle_deg: float = 35.0) -> tuple[list[np.ndarray], np.ndarray]:
    residual = np.zeros((5, 2), dtype=float)
    if mechanism == "negative":
        states = [base] * 5
    elif mechanism == "coherent_drift_in":
        states = [base] * 5
        residual[:, 0] = np.arange(5) * 0.28
        residual[:, 1] = np.arange(5) * 0.10
    elif mechanism == "coherent_drift_out":
        states = [base] * 5
        residual[:, 0] = np.arange(5) * 0.90
        residual[:, 1] = np.arange(5) * 0.30
    elif mechanism == "abrupt_in":
        states = [base] * 5
        residual[2:] = [1.15, -0.35]
    elif mechanism == "abrupt_out":
        states = [base] * 5
        residual[2:] = [3.30, -0.80]
    elif mechanism == "optical_step":
        values = [0.0, 0.0, 0.55, 0.55, 0.55]
        states = [radial_transfer_surrogate(base, value) for value in values]
    elif mechanism == "slow_optical":
        states = [radial_transfer_surrogate(base, value) for value in np.linspace(0, 0.55, 5)]
    elif mechanism == "progressive_damage":
        blurred = gaussian_filter(base, 1.8)
        states = [(1.0 - value) * base + value * blurred for value in np.linspace(0, 0.55, 5)]
    elif mechanism == "anisotropic_step":
        values = [0.0, 0.0, 0.55, 0.55, 0.55]
        states = [anisotropic_transfer_surrogate(base, value, angle_deg) for value in values]
    else:
        raise ValueError(mechanism)
    return states, residual


def _render(
    states: list[np.ndarray],
    count_level: float,
    stage_true_px: np.ndarray,
    residual_px: np.ndarray,
    pixel_a: float,
    seed: int,
    stage_sigma_nm: float = 0.02,
    detector_effect: str = "none",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_shifts = stage_true_px + residual_px
    errors_nm = rng.normal(0.0, stage_sigma_nm, size=(5, 2))
    logged_stage_nm = stage_true_px * pixel_a / 10.0 + errors_nm
    expected_px = (logged_stage_nm - logged_stage_nm[0]) * 10.0 / pixel_a
    frames = []
    for index, (state, shift) in enumerate(zip(states, true_shifts)):
        view = _crop_shifted(state, shift)
        view = np.clip(view / max(float(view.mean()), 1e-12), 0.02, None)
        raw = rng.poisson(view * count_level).astype(float)
        if detector_effect == "column_positive":
            raw[:, 70] *= 1.30
        elif detector_effect == "column_negative":
            raw[:, 70] *= 0.70
        elif detector_effect == "hot_pixel":
            raw[22, 67] += 18.0 * np.sqrt(count_level)
        frames.append(raw)
    return np.stack(frames), logged_stage_nm, true_shifts, expected_px


def _rmse(shifts: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((np.asarray(shifts) - np.asarray(truth)) ** 2, axis=1))))


def end_to_end_registration_suite() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    records: list[dict] = []
    mechanisms = [
        "negative", "coherent_drift_in", "coherent_drift_out", "abrupt_in",
        "abrupt_out", "optical_step", "slow_optical", "progressive_damage",
    ]
    started = time.perf_counter()
    sequence_id = 0
    for texture_index, texture in enumerate(("crystalline", "amorphous")):
        pixel_a = 0.267857142857 if texture == "crystalline" else 1.785714285714
        base = base_texture(texture, 51000 + texture_index, SOURCE_SHAPE)
        for count_level in (300.0, 3000.0):
            for stage_name in ("static", "moving"):
                for mechanism_index, mechanism in enumerate(mechanisms):
                    seed = 52000 + texture_index * 1000 + int(count_level) + 100 * (stage_name == "moving") + mechanism_index
                    states, residual = _states(base, mechanism)
                    frames, logged_nm, truth, expected = _render(
                        states, count_level, STAGE_PATHS[stage_name], residual, pixel_a, seed
                    )
                    estimated = register_series(frames, logged_nm, pixel_a)
                    ideal = known_registration(frames, expected, truth)
                    stage_only = known_registration(frames, expected, expected)
                    common = {
                        "sequence_id": f"e2e-{sequence_id:03d}",
                        "texture": texture,
                        "count_level": count_level,
                        "stage_path": stage_name,
                        "mechanism": mechanism,
                        "drift_positive": mechanism.startswith("coherent_drift"),
                        "outside_search_radius": mechanism in {"coherent_drift_out", "abrupt_out"},
                        "stage_readout_sigma_nm": 0.02,
                        "true_endpoint_residual_px": float(np.linalg.norm(residual[-1])),
                        "estimated_confidence_median": float(np.median([r.confidence_gap for r in estimated.pair_results])),
                        "estimated_search_radius_max_px": float(max(r.search_radius_px for r in estimated.pair_results)),
                    }
                    for method, registered in (("ideal", ideal), ("stage_only", stage_only), ("estimated", estimated)):
                        values, _ = extract_phase3a_features(
                            frames, logged_nm, pixel_a, FRAME_INTERVAL_S, 1.0, registered=registered
                        )
                        records.append(
                            {
                                **common,
                                "method": method,
                                "registration_rmse_px": _rmse(registered.shifts_px, truth),
                                "drift_evidence_px_per_s": values["unlogged_drift_velocity_evidence"],
                                "registration_reliability": values["registration_reliability"],
                                "residual_abrupt_step_px": values["residual_abrupt_step_px"],
                            }
                        )
                    sequence_id += 1
                    print(f"[end-to-end {sequence_id:02d}/64] {texture} {count_level:.0f} {stage_name} {mechanism}", flush=True)
    table = pd.DataFrame(records)
    method_summary = (
        table.groupby("method")
        .agg(
            n_rows=("sequence_id", "size"),
            median_registration_rmse_px=("registration_rmse_px", "median"),
            p90_registration_rmse_px=("registration_rmse_px", lambda x: x.quantile(0.90)),
            median_registration_reliability=("registration_reliability", "median"),
        )
        .reset_index()
    )
    auc_rows = []
    for method, group in table.groupby("method"):
        y = group.drift_positive.astype(int)
        auc_rows.append(
            {
                "method": method,
                "n_sequences": len(group),
                "drift_auc_all_noncoherent_controls": float(roc_auc_score(y, group.drift_evidence_px_per_s)),
                "median_positive_evidence": float(group.loc[y.eq(1), "drift_evidence_px_per_s"].median()),
                "median_negative_evidence": float(group.loc[y.eq(0), "drift_evidence_px_per_s"].median()),
            }
        )
    elapsed = time.perf_counter() - started
    method_summary["suite_elapsed_s"] = elapsed
    return table, method_summary, pd.DataFrame(auc_rows)


def _detector_components(registered) -> dict[str, float]:
    common = common_valid_mask(registered.valid_masks)
    crop = _crop_from_mask(common)
    detector_stack = registered.stabilized[(slice(None),) + crop]
    specimen_stack = registered.aligned_stabilized[(slice(None),) + crop]
    detector_z = local_positive_z(detector_stack)
    specimen_z = local_positive_z(specimen_stack)
    return {
        "detector_pixel_before_registration": _soft_track_score(detector_z, 4.5),
        "specimen_pixel_after_registration": _soft_track_score(specimen_z, 4.5),
        "detector_column_before_registration": _soft_track_score(
            column_z(detector_stack), 5.0, column_coherence(detector_stack), top_k=8
        ),
        "specimen_column_after_registration": _soft_track_score(
            column_z(specimen_stack), 5.0, column_coherence(specimen_stack), top_k=8
        ),
    }


def detector_robustness_suite() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    scenarios = ["unperturbed_crystalline", "bright_specimen_fixed", "column_positive", "column_negative", "hot_pixel"]
    for count_level in (300.0, 3000.0):
        for stage_name in ("static", "small"):
            for replicate in range(4):
                base = base_texture("crystalline", 61000 + replicate, SOURCE_SHAPE)
                for scenario_index, scenario in enumerate(scenarios):
                    state = base.copy()
                    if scenario == "bright_specimen_fixed":
                        yy, xx = np.indices(SOURCE_SHAPE)
                        state *= 1.0 + 1.8 * np.exp(-((xx - 88) ** 2 + (yy - 73) ** 2) / (2 * 1.8**2))
                    effect = scenario if scenario in {"column_positive", "column_negative", "hot_pixel"} else "none"
                    seed = 62000 + int(count_level) + 100 * (stage_name == "small") + 10 * replicate + scenario_index
                    frames, logged_nm, truth, expected = _render(
                        [state] * 5, count_level, STAGE_PATHS[stage_name], np.zeros((5, 2)),
                        0.267857142857, seed, detector_effect=effect,
                    )
                    estimated = register_series(frames, logged_nm, 0.267857142857)
                    ideal = known_registration(frames, expected, truth)
                    for method, registered in (("ideal", ideal), ("estimated", estimated)):
                        values, _ = extract_phase3a_features(
                            frames, logged_nm, 0.267857142857, FRAME_INTERVAL_S, 1.0, registered=registered
                        )
                        rows.append(
                            {
                                "scenario": scenario,
                                "count_level": count_level,
                                "stage_path": stage_name,
                                "replicate": replicate,
                                "registration": method,
                                "detector_evidence": values["detector_coordinate_log_likelihood_ratio"],
                                "coordinate_identifiability": values["detector_coordinate_identifiability"],
                                "registration_rmse_px": _rmse(registered.shifts_px, truth),
                                **_detector_components(registered),
                            }
                        )
    table = pd.DataFrame(rows)
    summary = (
        table.groupby(["scenario", "stage_path", "registration"])
        .agg(
            n=("detector_evidence", "size"),
            median_evidence=("detector_evidence", "median"),
            p90_evidence=("detector_evidence", lambda x: x.quantile(0.90)),
            evidence_gt_0p1_rate=("detector_evidence", lambda x: float(np.mean(x > 0.1))),
            evidence_gt_0p5_rate=("detector_evidence", lambda x: float(np.mean(x > 0.5))),
            median_identifiability=("coordinate_identifiability", "median"),
        )
        .reset_index()
    )
    return table, summary


def temporal_robustness_suite() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    mechanisms = ["negative", "optical_step", "reversible_optical", "slow_optical", "progressive_damage"]
    for texture_index, texture in enumerate(("crystalline", "amorphous")):
        pixel_a = 0.267857142857 if texture == "crystalline" else 1.785714285714
        for count_level in (100.0, 300.0):
            for replicate in range(4):
                base = base_texture(texture, 71000 + 100 * texture_index + replicate, SOURCE_SHAPE)
                for mechanism_index, mechanism in enumerate(mechanisms):
                    if mechanism == "reversible_optical":
                        values = [0.0, 0.55, 0.55, 0.0, 0.0]
                        states = [radial_transfer_surrogate(base, value) for value in values]
                        residual = np.zeros((5, 2))
                    else:
                        mapped = {"optical_step": "optical_step", "slow_optical": "slow_optical", "progressive_damage": "progressive_damage", "negative": "negative"}[mechanism]
                        states, residual = _states(base, mapped)
                    seed = 72000 + texture_index * 1000 + int(count_level) + 10 * replicate + mechanism_index
                    frames, logged_nm, truth, expected = _render(
                        states, count_level, STAGE_PATHS["static"], residual, pixel_a, seed, stage_sigma_nm=0.0
                    )
                    registered = known_registration(frames, expected, truth)
                    low_dose, traces = extract_phase3a_features(
                        frames, logged_nm, pixel_a, FRAME_INTERVAL_S, 0.5, registered=registered
                    )
                    high_dose, _ = extract_phase3a_features(
                        frames, logged_nm, pixel_a, FRAME_INTERVAL_S, 5.0, registered=registered
                    )
                    trace = pd.DataFrame(traces)
                    signal_ranges = [
                        float(np.ptp(trace.radial_pc)), float(np.ptp(trace.quadrupole_real)),
                        float(np.ptp(trace.quadrupole_imag)), float(np.ptp(trace.structural_change)),
                    ]
                    rows.append(
                        {
                            "texture": texture,
                            "count_level": count_level,
                            "replicate": replicate,
                            "mechanism": mechanism,
                            "temporal_shape_score": low_dose["step_vs_dose_trajectory_evidence"],
                            "score_at_dose_rate_0p5": low_dose["step_vs_dose_trajectory_evidence"],
                            "score_at_dose_rate_5p0": high_dose["step_vs_dose_trajectory_evidence"],
                            "dose_rate_score_difference": high_dose["step_vs_dose_trajectory_evidence"] - low_dose["step_vs_dose_trajectory_evidence"],
                            "maximum_raw_signal_range": max(signal_ranges),
                            "minimum_nonzero_raw_signal_range": min(x for x in signal_ranges if x > 0),
                            "trajectory_signal_count": low_dose["trajectory_signal_count"],
                            "best_template": low_dose["trajectory_best_model"],
                        }
                    )
    table = pd.DataFrame(rows)
    summary = (
        table.groupby("mechanism")
        .agg(
            n=("temporal_shape_score", "size"),
            median_score=("temporal_shape_score", "median"),
            q10_score=("temporal_shape_score", lambda x: x.quantile(0.10)),
            q90_score=("temporal_shape_score", lambda x: x.quantile(0.90)),
            median_maximum_raw_signal_range=("maximum_raw_signal_range", "median"),
            median_minimum_nonzero_raw_signal_range=("minimum_nonzero_raw_signal_range", "median"),
            maximum_abs_dose_rate_difference=("dose_rate_score_difference", lambda x: float(np.max(np.abs(x)))),
        )
        .reset_index()
    )
    return table, summary


def quadrupole_azimuth_suite() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for texture_index, texture in enumerate(("crystalline", "amorphous")):
        for replicate in range(2):
            base = base_texture(texture, 81000 + texture_index * 100 + replicate, SOURCE_SHAPE)
            for angle in range(0, 180, 15):
                states, residual = _states(base, "anisotropic_step", float(angle))
                seed = 82000 + texture_index * 1000 + replicate * 200 + angle
                frames, logged_nm, truth, expected = _render(
                    states, 3000.0, STAGE_PATHS["static"], residual, 0.8929, seed, stage_sigma_nm=0.0
                )
                registered = known_registration(frames, expected, truth)
                values, _ = extract_phase3a_features(
                    frames, logged_nm, 0.8929, FRAME_INTERVAL_S, 1.0, registered=registered
                )
                rows.append(
                    {
                        "texture": texture,
                        "replicate": replicate,
                        "astigmatism_surrogate_azimuth_deg": angle,
                        "quadrupole_step": values["fourier_quadrupole_step"],
                        "measured_orientation_step_deg": values["quadrupole_orientation_step_deg"],
                        "axis_exclusion_fraction_of_nyquist": 0.035,
                    }
                )
    table = pd.DataFrame(rows)
    summary = (
        table.groupby("texture")
        .agg(
            n=("quadrupole_step", "size"),
            minimum_step=("quadrupole_step", "min"),
            maximum_step=("quadrupole_step", "max"),
            mean_step=("quadrupole_step", "mean"),
            azimuth_coefficient_of_variation=("quadrupole_step", lambda x: float(np.std(x) / (np.mean(x) + 1e-12))),
        )
        .reset_index()
    )
    return table, summary


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    end_to_end, method_summary, auc = end_to_end_registration_suite()
    detector, detector_summary = detector_robustness_suite()
    temporal, temporal_summary = temporal_robustness_suite()
    azimuth, azimuth_summary = quadrupole_azimuth_suite()
    outputs = {
        "end_to_end_registration_cases.csv": end_to_end,
        "registration_method_comparison.csv": method_summary,
        "drift_auc_comparison.csv": auc,
        "detector_robustness_cases.csv": detector,
        "detector_robustness_summary.csv": detector_summary,
        "temporal_robustness_cases.csv": temporal,
        "temporal_robustness_summary.csv": temporal_summary,
        "quadrupole_azimuth_sensitivity.csv": azimuth,
        "quadrupole_azimuth_summary.csv": azimuth_summary,
    }
    for name, table in outputs.items():
        table.to_csv(RESULTS / name, index=False)
    (RESULTS / "validation_manifest.json").write_text(
        json.dumps(
            {
                "end_to_end_sequence_count": int(end_to_end.sequence_id.nunique()),
                "end_to_end_methods": sorted(end_to_end.method.unique()),
                "detector_sequence_count": int(len(detector) / 2),
                "temporal_sequence_count": len(temporal),
                "azimuth_sequence_count": len(azimuth),
                "stage_readout_sigma_nm": 0.02,
                "image_generation": "160x160 source translated then cropped to 96x96 detector FOV; no zero-filled translation boundary",
                "phase2_registration_modified": False,
                "phase3a2_features_modified": False,
                "ground_truth_use": "evaluation and explicitly labelled ideal comparator only",
                "hidden_test_labels_accessed": False,
                "classifier_trained": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote Phase 3A.3 validation outputs to {RESULTS}")


if __name__ == "__main__":
    main()
