"""Controlled synthetic validation for Phase 3A physics features.

Optical focus and astigmatism sequences use the pinned TEM-view simulator when
available.  All other mechanisms are explicit array-level perturbations.  The
array-level radial and anisotropic filters are named transfer surrogates and
are never described as physically correct TEM defocus or astigmatism.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

from src.phase2.registration import (
    RegisteredSeries,
    RegistrationResult,
    anscombe,
    mean_normalize,
    shift_with_valid_mask,
)
from src.phase3a2.physics_features import (
    CANDIDATE_ADDITIONAL_FEATURES,
    PHASE3A_FEATURES,
    extract_phase3a_features,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "phase3a2"
TEMVIEW_COMMIT = "54f8bba11a448ea0872020695580ede2923d27b8"
STAGE_PATHS_PX = {
    "static": np.zeros((5, 2), dtype=float),
    "moving": np.array([[0, 0], [0.5, -0.2], [1.0, 0.3], [0.2, 0.7], [-0.4, 0.2]], dtype=float),
}


def base_texture(kind: str, seed: int, shape: tuple[int, int] = (96, 96)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape, dtype=float)
    if kind == "crystalline":
        period = 7.5
        angles = np.deg2rad([0, 60, 120])
        field = sum(np.cos(2 * np.pi * (np.cos(a) * xx + np.sin(a) * yy) / period) for a in angles)
        field += 0.35 * gaussian_filter(rng.normal(size=shape), 1.0)
    elif kind == "amorphous":
        field = gaussian_filter(rng.normal(size=shape), 1.1)
        field += 0.35 * gaussian_filter(rng.normal(size=shape), 3.5)
    else:
        raise ValueError(kind)
    field = (field - np.mean(field)) / (np.std(field) + 1e-12)
    return np.clip(1.0 + 0.18 * field, 0.2, None)


def radial_transfer_surrogate(image: np.ndarray, magnitude: float) -> np.ndarray:
    """Documented radial Fourier filter; not a physical defocus simulation."""
    h, w = image.shape
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    r = np.hypot(xx, yy) / 0.5
    transfer = np.exp(-magnitude * r**2) * (1.0 + 0.18 * magnitude * np.cos(5 * np.pi * r**2))
    out = np.fft.ifft2(np.fft.fft2(image - image.mean()) * transfer).real + image.mean()
    return np.clip(out, 0.05, None)


def anisotropic_transfer_surrogate(image: np.ndarray, magnitude: float, angle_deg: float) -> np.ndarray:
    """Documented anisotropic Fourier filter; not physical astigmatism."""
    h, w = image.shape
    fy = np.fft.fftfreq(h)
    fx = np.fft.fftfreq(w)
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    angle = np.deg2rad(angle_deg)
    u = xx * np.cos(angle) + yy * np.sin(angle)
    v = -xx * np.sin(angle) + yy * np.cos(angle)
    transfer = np.exp(-magnitude * (0.25 * u**2 + 2.2 * v**2) / 0.25**2)
    out = np.fft.ifft2(np.fft.fft2(image - image.mean()) * transfer).real + image.mean()
    return np.clip(out, 0.05, None)


def stage_nm_from_px(stage_px: np.ndarray, pixel_a: float) -> np.ndarray:
    return np.asarray(stage_px) * pixel_a / 10.0


def known_registration(
    frames: np.ndarray,
    expected_shifts: np.ndarray,
    true_shifts: np.ndarray,
    confidence_gap: float = 0.08,
) -> RegisteredSeries:
    raw = np.asarray(frames, dtype=float)
    normalized = mean_normalize(raw)
    stabilized = anscombe(raw)

    def align(stack: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
        values, masks = [], []
        for frame, (dx, dy) in zip(stack, true_shifts):
            value, mask = shift_with_valid_mask(frame, dx, dy, order=order)
            values.append(value)
            masks.append(mask)
        return np.stack(values), np.stack(masks)

    aligned_raw, valid = align(raw, 3)
    aligned_normalized, _ = align(normalized, 3)
    aligned_stabilized, _ = align(stabilized, 3)
    results = []
    for index in range(1, 5):
        residual = true_shifts[index] - expected_shifts[index]
        results.append(
            RegistrationResult(
                dx=float(true_shifts[index, 0]),
                dy=float(true_shifts[index, 1]),
                expected_dx=float(expected_shifts[index, 0]),
                expected_dy=float(expected_shifts[index, 1]),
                residual_dx=float(residual[0]),
                residual_dy=float(residual[1]),
                score=0.95,
                stage_only_score=0.80,
                confidence_gap=confidence_gap,
                search_radius_px=2.5,
                overlap_fraction=float(valid[index].mean()),
            )
        )
    return RegisteredSeries(
        raw=raw,
        normalized=normalized,
        stabilized=stabilized,
        aligned_raw=aligned_raw,
        aligned_normalized=aligned_normalized,
        aligned_stabilized=aligned_stabilized,
        valid_masks=valid,
        shifts_px=np.asarray(true_shifts, dtype=float),
        expected_shifts_px=np.asarray(expected_shifts, dtype=float),
        pair_results=results,
    )


def render_sequence(
    specimen_states: list[np.ndarray],
    count_level: float,
    stage_px: np.ndarray,
    unlogged_px: np.ndarray,
    seed: int,
    hot_z: float = 0.0,
    column_gain: float = 0.0,
    gain: np.ndarray | None = None,
) -> tuple[np.ndarray, RegisteredSeries]:
    rng = np.random.default_rng(seed)
    true_shift = stage_px + unlogged_px
    raw_frames = []
    for index, state in enumerate(specimen_states):
        shifted, _ = shift_with_valid_mask(state, -true_shift[index, 0], -true_shift[index, 1], order=3)
        shifted = shifted / max(float(np.mean(shifted)), 1e-12)
        lam = np.clip(shifted * count_level, 0.01, None)
        raw = rng.poisson(lam).astype(float)
        if gain is not None:
            raw *= float(gain[index])
        if hot_z:
            for y, x in ((17, 23), (61, 72), (43, 51)):
                raw[y, x] += hot_z * np.sqrt(count_level)
        if column_gain:
            raw[:, 78] *= 1.0 + column_gain
        raw_frames.append(raw)
    frames = np.stack(raw_frames)
    registered = known_registration(frames, stage_px, true_shift)
    return frames, registered


def pattern_values(kind: str, magnitude: float) -> np.ndarray:
    if kind == "persistent":
        return np.array([0, 0, magnitude, magnitude, magnitude], dtype=float)
    if kind == "reversible":
        return np.array([0, magnitude, magnitude, 0, 0], dtype=float)
    if kind == "progressive":
        return np.linspace(0, magnitude, 5)
    if kind == "saturating":
        x = 1 - np.exp(-2.0 * np.linspace(0, 1, 5))
        return magnitude * x / x[-1]
    raise ValueError(kind)


def perturb_states(base: np.ndarray, mechanism: str, magnitude: float) -> tuple[list[np.ndarray], np.ndarray]:
    unlogged = np.zeros((5, 2), dtype=float)
    if mechanism == "negative":
        states = [base] * 5
    elif mechanism == "radial_transfer_surrogate":
        values = pattern_values("persistent", magnitude)
        states = [radial_transfer_surrogate(base, value) for value in values]
    elif mechanism == "anisotropic_transfer_surrogate":
        values = pattern_values("persistent", magnitude)
        states = [anisotropic_transfer_surrogate(base, value, 35.0) for value in values]
    elif mechanism in {"dose_linear", "dose_saturating"}:
        pattern = "progressive" if mechanism == "dose_linear" else "saturating"
        values = pattern_values(pattern, magnitude)
        damaged = gaussian_filter(base, 1.8)
        states = [(1 - value) * base + value * damaged for value in values]
    elif mechanism == "localized_specimen_change":
        values = pattern_values("persistent", magnitude)
        yy, xx = np.indices(base.shape)
        mask = np.exp(-((xx - 55) ** 2 + (yy - 43) ** 2) / (2 * 5.0**2))
        states = [np.clip(base * (1 - value * mask), 0.05, None) for value in values]
    elif mechanism == "drift":
        states = [base] * 5
        unlogged[:, 0] = np.arange(5) * magnitude
        unlogged[:, 1] = np.arange(5) * 0.35 * magnitude
    elif mechanism == "abrupt_displacement":
        states = [base] * 5
        unlogged[2:, 0] = magnitude
        unlogged[2:, 1] = -0.4 * magnitude
    else:
        states = [base] * 5
    return states, unlogged


def _record(
    records: list[dict],
    mechanism: str,
    source: str,
    texture: str,
    split: str,
    seed: int,
    magnitude: float,
    count_level: float,
    stage_name: str,
    pixel_a: float,
    states: list[np.ndarray],
    unlogged: np.ndarray,
    hot_z: float = 0.0,
    column_gain: float = 0.0,
    gain: np.ndarray | None = None,
    optics_pattern: str = "",
) -> None:
    stage_px = STAGE_PATHS_PX[stage_name]
    frames, registered = render_sequence(
        states, count_level, stage_px, unlogged, seed, hot_z, column_gain, gain
    )
    features, _trace = extract_phase3a_features(
        frames,
        stage_nm_from_px(stage_px, pixel_a),
        pixel_a,
        frame_interval_s=2.0,
        dose_rate_e_per_a2_per_s=1.0,
        registered=registered,
    )
    records.append(
        {
            "synthetic_id": f"syn-{len(records):05d}",
            "split": split,
            "seed": seed,
            "source": source,
            "mechanism": mechanism,
            "texture": texture,
            "magnitude": magnitude,
            "count_level": count_level,
            "stage_path": stage_name,
            "pixel_A": pixel_a,
            "optics_pattern": optics_pattern,
            **features,
        }
    )


def procedural_suite() -> list[dict]:
    records: list[dict] = []
    mechanisms = {
        "negative": [0.0],
        "radial_transfer_surrogate": [0.20, 0.50, 0.90],
        "anisotropic_transfer_surrogate": [0.15, 0.35, 0.65],
        "drift": [0.08, 0.22, 0.50],
        "abrupt_displacement": [0.25, 0.65, 1.25],
        "hot_pixel": [5.0, 10.0, 20.0],
        "gain_column": [0.02, 0.06, 0.15],
        "gain_step": [0.02, 0.08, 0.20],
        "dose_linear": [0.10, 0.30, 0.55],
        "dose_saturating": [0.10, 0.30, 0.55],
        "localized_specimen_change": [0.10, 0.30, 0.55],
    }
    for split, seed_offset in (("calibration", 11000), ("validation", 21000)):
        for texture_index, texture in enumerate(("crystalline", "amorphous")):
            for replicate in range(2):
                base = base_texture(texture, seed_offset + texture_index * 100 + replicate)
                for mechanism, magnitudes in mechanisms.items():
                    for mag_index, magnitude in enumerate(magnitudes):
                        for count_level in (300.0, 3000.0):
                            for stage_name in ("static", "moving"):
                                seed = seed_offset + texture_index * 1000 + replicate * 200 + mag_index * 20 + int(count_level) + (stage_name == "moving")
                                states, unlogged = perturb_states(base, mechanism, magnitude)
                                hot = magnitude if mechanism == "hot_pixel" else 0.0
                                column = magnitude if mechanism == "gain_column" else 0.0
                                gain = None
                                if mechanism == "gain_step":
                                    gain = 1.0 + pattern_values("persistent", magnitude)
                                _record(
                                    records, mechanism, "array_perturbation", texture, split, seed,
                                    magnitude, count_level, stage_name, 0.8929, states, unlogged,
                                    hot_z=hot, column_gain=column, gain=gain,
                                )
    return records


def _temview_root() -> Path | None:
    candidates = [ROOT / "_external" / "TEM-view", ROOT.parent / "TEM-view"]
    for candidate in candidates:
        if (candidate / "js" / "sim.js").exists():
            return candidate.resolve()
    return None


def temview_optical_library() -> tuple[dict[tuple, np.ndarray], dict]:
    root = _temview_root()
    if root is None:
        return {}, {"available": False, "reason": "TEM-view checkout not found"}
    os.environ["TEMVIEW_ROOT"] = str(root)
    os.environ.setdefault("PYTHONUTF8", "1")
    sys.path.insert(0, str(ROOT / "official" / "kit"))
    import temview_kit as tk

    microscope = tk.connect()
    library: dict[tuple, np.ndarray] = {}
    settings = {
        "gr": {"fov_nm": 6.0, "pixel_A": 0.267857142857, "texture": "crystalline"},
        "bio": {"fov_nm": 40.0, "pixel_A": 1.785714285714, "texture": "amorphous"},
    }
    try:
        for specimen, info in settings.items():
            microscope.set(
                mode="tem", specimen=specimen, kV=200 if specimen == "gr" else 300,
                corrector=False, fov_nm=info["fov_nm"], defocus_nm=-60, dose=10,
            )
            for defocus in (-60, -50, -30, 0):
                microscope.fresh_specimen()
                microscope.set(defocus_nm=defocus)
                microscope.aberrations(A1=(0, 0))
                image = np.asarray(microscope.acquire().image, dtype=float)
                library[(specimen, "focus", float(defocus))] = image[56:168, 56:168]
            microscope.set(defocus_nm=-60)
            for magnitude in (0, 10, 30, 50):
                for angle in (0, 45):
                    microscope.fresh_specimen()
                    microscope.aberrations(A1=(magnitude, angle))
                    image = np.asarray(microscope.acquire().image, dtype=float)
                    library[(specimen, "astig", float(magnitude), float(angle))] = image[56:168, 56:168]
    finally:
        microscope.close()
    return library, {
        "available": True,
        "commit": TEMVIEW_COMMIT,
        "settings": settings,
        "note": "TEM-view acquisitions are used for optical transfer validation; Poisson resampling and stage translation are applied afterward.",
    }


def temview_suite(library: dict[tuple, np.ndarray], manifest: dict) -> list[dict]:
    if not library:
        return []
    records: list[dict] = []
    settings = manifest["settings"]
    for split, seed_offset in (("calibration", 31000), ("validation", 41000)):
        for specimen in ("gr", "bio"):
            info = settings[specimen]
            for mechanism in ("temview_focus_step", "temview_astig_step"):
                for magnitude in (10.0, 30.0, 60.0):
                    if mechanism == "temview_astig_step" and magnitude == 60.0:
                        magnitude = 50.0
                    for pattern in ("persistent", "reversible", "progressive"):
                        values = pattern_values(pattern, magnitude)
                        if mechanism == "temview_focus_step":
                            available = np.array([0, 10, 30, 60], dtype=float)
                            picked = available[np.argmin(abs(available[:, None] - values[None, :]), axis=0)]
                            states = [library[(specimen, "focus", float(-60 + value))] for value in picked]
                        else:
                            available = np.array([0, 10, 30, 50], dtype=float)
                            picked = available[np.argmin(abs(available[:, None] - values[None, :]), axis=0)]
                            states = [library[(specimen, "astig", float(value), 45.0)] for value in picked]
                        for count_level in (300.0, 3000.0):
                            for stage_name in ("static", "moving"):
                                seed = seed_offset + int(magnitude * 10) + int(count_level) + (stage_name == "moving")
                                _record(
                                    records, mechanism, "TEM-view", info["texture"], split, seed,
                                    magnitude, count_level, stage_name, float(info["pixel_A"]),
                                    states, np.zeros((5, 2)), optics_pattern=pattern,
                                )
    return records


VALIDATION_TARGETS = {
    "ctf_radial_step_score": ({"temview_focus_step"}, {"negative", "dose_linear", "dose_saturating"}),
    "fourier_quadrupole_step": ({"temview_astig_step"}, {"negative", "temview_focus_step", "gain_column"}),
    "unlogged_drift_velocity_evidence": ({"drift"}, {"negative", "localized_specimen_change", "dose_linear"}),
    "step_vs_dose_trajectory_evidence": ({"temview_focus_step", "temview_astig_step"}, {"dose_linear", "dose_saturating"}),
    "detector_coordinate_log_likelihood_ratio": ({"hot_pixel", "gain_column"}, {"negative", "localized_specimen_change"}),
    "robust_global_gain_step": ({"gain_step"}, {"negative", "localized_specimen_change", "dose_linear"}),
    "difference_field_participation_ratio": ({"radial_transfer_surrogate", "gain_step"}, {"hot_pixel", "localized_specimen_change"}),
}


def validation_summary(table: pd.DataFrame) -> pd.DataFrame:
    validation = table[table.split == "validation"].copy()
    rows = []
    for feature, (positive_mechanisms, negative_mechanisms) in VALIDATION_TARGETS.items():
        subset = validation[validation.mechanism.isin(positive_mechanisms | negative_mechanisms)].copy()
        validation_condition = "all designed conditions"
        if feature == "ctf_radial_step_score":
            subset = subset[
                (~subset.mechanism.str.startswith("temview_"))
                | subset.optics_pattern.eq("persistent")
            ]
            validation_condition = "persistent TEM-view focus steps; progressive dose and unperturbed negatives"
        elif feature == "fourier_quadrupole_step":
            subset = subset[
                (~subset.mechanism.eq("temview_astig_step"))
                | subset.optics_pattern.eq("persistent")
            ]
            validation_condition = "persistent TEM-view astigmatism steps"
        elif feature == "step_vs_dose_trajectory_evidence":
            subset = subset[
                (~subset.mechanism.str.startswith("temview_"))
                | subset.optics_pattern.isin(["persistent", "reversible"])
            ]
            validation_condition = "persistent/reversible TEM-view optics versus progressive/saturating damage surrogates"
        elif feature == "detector_coordinate_log_likelihood_ratio":
            subset = subset[subset.stage_path.eq("moving")]
            validation_condition = "moving-stage sequences; static-stage identifiability reported as a limitation"
        subset["positive"] = subset.mechanism.isin(positive_mechanisms)
        y = subset.positive.astype(int).to_numpy()
        values = subset[feature].astype(float).to_numpy()
        auc = float(roc_auc_score(y, values)) if len(np.unique(y)) == 2 else np.nan
        intended = subset[subset.positive]
        rho_rows = []
        for mechanism, group in intended.groupby("mechanism"):
            if group.magnitude.nunique() > 1:
                rho_rows.append(float(spearmanr(group.magnitude, group[feature]).statistic))
        rho = float(np.nanmedian(rho_rows)) if rho_rows else np.nan
        medians = intended.groupby("count_level")[feature].median()
        noise_spread = float(np.ptp(medians) / (abs(float(intended[feature].median())) + 1e-9)) if len(medians) else np.nan
        rows.append(
            {
                "feature": feature,
                "positive_mechanisms": ";".join(sorted(positive_mechanisms)),
                "negative_or_confounder_mechanisms": ";".join(sorted(negative_mechanisms)),
                "validation_condition": validation_condition,
                "n_positive": int(y.sum()),
                "n_negative": int((1 - y).sum()),
                "median_positive": float(intended[feature].median()),
                "median_negative": float(subset[~subset.positive][feature].median()),
                "validation_auc": auc,
                "magnitude_spearman": rho,
                "count_level_relative_spread": noise_spread,
                "median_extraction_time_s": float(subset.extraction_time_s.median()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-temview", action="store_true", help="Run only documented array-level perturbations")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    records = procedural_suite()
    simulator_manifest: dict = {"available": False, "reason": "skipped by command line"}
    if not args.skip_temview:
        library, simulator_manifest = temview_optical_library()
        records.extend(temview_suite(library, simulator_manifest))
    table = pd.DataFrame(records)
    table.to_csv(RESULTS / "synthetic_validation_cases.csv", index=False)
    summary = validation_summary(table)
    summary.to_csv(RESULTS / "synthetic_validation_summary.csv", index=False)
    (RESULTS / "synthetic_manifest.json").write_text(
        json.dumps(
            {
                "calibration_seed_ranges": [11000, 19999, 31000, 39999],
                "validation_seed_ranges": [21000, 29999, 41000, 49999],
                "n_sequences": len(table),
                "phase3a_primary_features": PHASE3A_FEATURES,
                "candidate_additional_features": CANDIDATE_ADDITIONAL_FEATURES,
                "temview": simulator_manifest,
                "array_perturbation_warning": "Radial/anisotropic filters and blurred damage trajectories are controlled surrogates, not physically correct TEM defocus, astigmatism, or damage simulations.",
                "test_labels_accessed": False,
                "classifier_trained": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(f"Wrote {len(table)} synthetic cases to {RESULTS}")


if __name__ == "__main__":
    main()
