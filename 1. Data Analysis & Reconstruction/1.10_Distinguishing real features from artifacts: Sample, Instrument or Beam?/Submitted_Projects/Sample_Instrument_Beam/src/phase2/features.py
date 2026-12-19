"""Extract 20 interpretable, physics-guided case-level features."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from .detector import analyze_detector_persistence
from .registration import common_valid_mask, overlap_ncc, register_series


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
RESULTS = ROOT / "results" / "phase2"


MODEL_FEATURES = [
    "stage_alignment_gain",
    "unlogged_shift_rms_px",
    "registration_confidence_median",
    "registered_ncc_end",
    "noise_corrected_change_end",
    "structural_change_slope",
    "structural_change_monotonicity",
    "change_abruptness",
    "change_localization",
    "detector_hot_log",
    "detector_hot_excess_log",
    "detector_column_log",
    "detector_column_excess_log",
    "fft_power_redistribution",
    "fft_high_frequency_loss",
    "fft_anisotropy_change",
    "fft_orientation_change_deg",
    "intensity_fractional_slope",
    "contrast_fractional_slope",
    "damage_rate_per_1000_eA2",
]


def safe_spearman(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.ptp(values) < 1e-12:
        return 0.0
    return float(spearmanr(np.arange(len(values)), values).statistic)


def fractional_slope(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.polyfit(np.arange(len(values)), values, 1)[0] / max(np.mean(np.abs(values)), 1e-12))


def noise_floor_after_gaussian(sigma: float = 1.0) -> float:
    impulse = np.zeros((33, 33), dtype=float)
    impulse[16, 16] = 1.0
    kernel = gaussian_filter(impulse, sigma=sigma, mode="constant")
    return float(2.0 * np.sum(kernel**2))


SMOOTHED_DIFFERENCE_NOISE_FLOOR = noise_floor_after_gaussian(1.0)


def valid_values(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = valid & np.isfinite(a) & np.isfinite(b)
    return a[mask], b[mask]


def spectral_metrics(frame: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Radial power fractions, anisotropy, and orientation in degrees."""
    h, w = frame.shape
    centered = frame - np.mean(frame)
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered * window))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    radius = np.hypot(xx, yy)
    valid = radius > 0.02
    total = power[valid].sum() + 1e-12
    bands = np.array(
        [
            power[(radius > 0.02) & (radius < 0.10)].sum(),
            power[(radius >= 0.10) & (radius < 0.25)].sum(),
            power[radius >= 0.25].sum(),
        ]
    ) / total
    x2 = float((power * xx**2).sum() / (power.sum() + 1e-12))
    y2 = float((power * yy**2).sum() / (power.sum() + 1e-12))
    xy = float((power * xx * yy).sum() / (power.sum() + 1e-12))
    eig = np.linalg.eigvalsh(np.array([[x2, xy], [xy, y2]]))
    anisotropy = float((eig[1] - eig[0]) / (eig.sum() + 1e-12))
    orientation = float(np.degrees(0.5 * np.arctan2(2 * xy, x2 - y2)))
    return bands, anisotropy, orientation


def circular_orientation_difference(a: float, b: float) -> float:
    return float(abs((b - a + 90.0) % 180.0 - 90.0))


def bounding_crop(mask: np.ndarray) -> tuple[slice, slice]:
    yy, xx = np.where(mask)
    if not len(xx):
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    return slice(int(yy.min()), int(yy.max()) + 1), slice(int(xx.min()), int(xx.max()) + 1)


def extract_case(case: dict, label: str | None) -> tuple[dict, list[dict]]:
    loaded = np.load(DATA / case["file"])
    frames = loaded["frames"].astype(float)
    stage_nm = loaded["stage_nm"].astype(float)
    pixel_a = float(case["pixel_A"])
    registered = register_series(frames, stage_nm, pixel_a)
    detector = analyze_detector_persistence(registered)
    common = common_valid_mask(registered.valid_masks)
    crop = bounding_crop(common)

    reference_smooth = gaussian_filter(registered.aligned_stabilized[0], 1.0, mode="reflect")
    reference_variance = float(np.var(reference_smooth[common])) + 1e-12
    structural_change = []
    registered_ncc = []
    localization = []
    for index in range(len(frames)):
        valid = registered.valid_masks[0] & registered.valid_masks[index]
        current_smooth = gaussian_filter(registered.aligned_stabilized[index], 1.0, mode="reflect")
        ref_values, cur_values = valid_values(reference_smooth, current_smooth, valid)
        mse = float(np.mean((cur_values - ref_values) ** 2))
        excess = max(mse - SMOOTHED_DIFFERENCE_NOISE_FLOOR, 0.0) / reference_variance
        structural_change.append(excess)
        registered_ncc.append(overlap_ncc(reference_smooth, current_smooth, valid))
        energy = (cur_values - ref_values) ** 2
        if energy.sum() > 0:
            cutoff = np.quantile(energy, 0.90)
            localization.append(float(energy[energy >= cutoff].sum() / energy.sum()))
        else:
            localization.append(0.0)
    structural_change = np.asarray(structural_change)
    registered_ncc = np.asarray(registered_ncc)
    localization = np.asarray(localization)

    adjacent_change = []
    for index in range(len(frames) - 1):
        valid = registered.valid_masks[index] & registered.valid_masks[index + 1]
        a = gaussian_filter(registered.aligned_stabilized[index], 1.0, mode="reflect")
        b = gaussian_filter(registered.aligned_stabilized[index + 1], 1.0, mode="reflect")
        av, bv = valid_values(a, b, valid)
        mse = float(np.mean((bv - av) ** 2))
        adjacent_change.append(max(mse - SMOOTHED_DIFFERENCE_NOISE_FLOOR, 0.0) / reference_variance)
    adjacent_change = np.asarray(adjacent_change)

    spectra = []
    anisotropy = []
    orientation = []
    for frame in registered.aligned_normalized:
        bands, ani, angle = spectral_metrics(frame[crop])
        spectra.append(bands)
        anisotropy.append(ani)
        orientation.append(angle)
    spectra = np.asarray(spectra)
    anisotropy = np.asarray(anisotropy)
    orientation = np.asarray(orientation)

    means = frames.mean(axis=(1, 2))
    contrast = frames.std(axis=(1, 2)) / np.maximum(means, 1e-12)
    residual_shifts = registered.shifts_px - registered.expected_shifts_px
    pair_scores = np.asarray([result.score for result in registered.pair_results])
    stage_scores = np.asarray([result.stage_only_score for result in registered.pair_results])
    confidence = np.asarray([result.confidence_gap for result in registered.pair_results])
    overlap = np.asarray([result.overlap_fraction for result in registered.pair_results])
    dose_step = float(case["dose_e_per_A2_per_s"]) * float(case["frame_interval_s"])
    cumulative_dose = np.arange(len(frames)) * dose_step
    damage_slope = float(np.polyfit(cumulative_dose, structural_change, 1)[0] * 1000.0) if dose_step > 0 else 0.0
    column_excess = np.log1p(detector.column_score_detector) - np.log1p(detector.column_score_specimen)

    row = {
        "case": case["case"],
        "split": case["split"],
        "origin": label or "",
        "specimen": case["specimen"],
        "kV": int(case["kV"]),
        "pixel_A": pixel_a,
        "dose_e_per_A2_per_s": float(case["dose_e_per_A2_per_s"]),
        "counts_per_px": int(case["counts_per_px"]),
        "stage_alignment_gain": float(np.median(pair_scores - stage_scores)),
        "unlogged_shift_rms_px": float(np.sqrt(np.mean(np.sum(residual_shifts[1:] ** 2, axis=1)))),
        "registration_confidence_median": float(np.median(confidence)),
        "registered_ncc_end": float(registered_ncc[-1]),
        "noise_corrected_change_end": float(structural_change[-1]),
        "structural_change_slope": fractional_slope(structural_change + 1e-9),
        "structural_change_monotonicity": safe_spearman(structural_change),
        "change_abruptness": float(adjacent_change.max() / (adjacent_change.sum() + 1e-12)),
        "change_localization": float(localization[-1]),
        "detector_hot_log": float(np.log1p(detector.hot_score_detector)),
        "detector_hot_excess_log": float(detector.hot_excess_log),
        "detector_column_log": float(np.log1p(detector.column_score_detector)),
        "detector_column_excess_log": float(column_excess),
        "fft_power_redistribution": float(np.abs(spectra[-1] - spectra[0]).sum()),
        "fft_high_frequency_loss": float(spectra[0, 2] - spectra[-1, 2]),
        "fft_anisotropy_change": float(abs(anisotropy[-1] - anisotropy[0])),
        "fft_orientation_change_deg": circular_orientation_difference(orientation[0], orientation[-1]),
        "intensity_fractional_slope": fractional_slope(means),
        "contrast_fractional_slope": fractional_slope(contrast),
        "damage_rate_per_1000_eA2": damage_slope,
        "valid_overlap_min": float(overlap.min()),
        "detector_hot_count": detector.hot_count_detector,
        "detector_column_count": detector.column_count_detector,
        "stage_path_nm": float(np.linalg.norm(np.diff(stage_nm, axis=0), axis=1).sum()),
    }
    traces = []
    for index in range(len(frames)):
        traces.append(
            {
                "case": case["case"],
                "split": case["split"],
                "origin": label or "",
                "frame": index + 1,
                "time_s": index * float(case["frame_interval_s"]),
                "cumulative_dose_e_per_A2": cumulative_dose[index],
                "mean_counts": means[index],
                "contrast_cv": contrast[index],
                "registered_ncc": registered_ncc[index],
                "noise_corrected_change": structural_change[index],
                "change_localization": localization[index],
                "fft_low_fraction": spectra[index, 0],
                "fft_mid_fraction": spectra[index, 1],
                "fft_high_fraction": spectra[index, 2],
                "fft_anisotropy": anisotropy[index],
                "fft_orientation_deg": orientation[index],
                "shift_dx_px": registered.shifts_px[index, 0],
                "shift_dy_px": registered.shifts_px[index, 1],
                "expected_dx_px": registered.expected_shifts_px[index, 0],
                "expected_dy_px": registered.expected_shifts_px[index, 1],
            }
        )
    return row, traces


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    cases = list(csv.DictReader((DATA / "cases.csv").open(encoding="utf-8")))
    labels = {
        row["case"]: row["origin"]
        for row in csv.DictReader((DATA / "dev_labels.csv").open(encoding="utf-8"))
    }
    feature_rows = []
    trace_rows = []
    for index, case in enumerate(cases, start=1):
        row, traces = extract_case(case, labels.get(case["case"]))
        feature_rows.append(row)
        trace_rows.extend(traces)
        print(f"[{index:02d}/{len(cases)}] {case['case']} {case['split']}", flush=True)
    features = pd.DataFrame(feature_rows).sort_values("case")
    traces = pd.DataFrame(trace_rows).sort_values(["case", "frame"])
    features.to_csv(RESULTS / "features_v2_all_cases.csv", index=False)
    traces.to_csv(RESULTS / "temporal_traces_all_cases.csv", index=False)
    (RESULTS / "feature_manifest.json").write_text(
        json.dumps(
            {
                "feature_version": "2.0.0",
                "model_features": MODEL_FEATURES,
                "n_model_features": len(MODEL_FEATURES),
                "n_cases": len(features),
                "n_dev": int((features.split == "dev").sum()),
                "n_test": int((features.split == "test").sum()),
                "smoothed_difference_noise_floor": SMOOTHED_DIFFERENCE_NOISE_FLOOR,
                "test_labels_accessed": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(features.groupby("origin")[MODEL_FEATURES].median().to_string())


if __name__ == "__main__":
    main()
