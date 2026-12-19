"""Reproducible physical audit of Phase 2 instrument classification failures.

This module is diagnostic only. It reads labeled development cases, reuses the
frozen Phase 2 registration and detector routines, and does not train or alter
any classifier. Proposed measurements are documented but not added to the
model feature matrix.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr

from src.phase2.detector import (
    analyze_detector_persistence,
    column_z,
    local_positive_z,
)
from src.phase2.features import SMOOTHED_DIFFERENCE_NOISE_FLOOR
from src.phase2.registration import common_valid_mask, overlap_ncc, register_series


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "official" / "challenges" / "05-sample-instrument-beam" / "data"
RESULTS = ROOT / "results" / "phase3a1"
CASE_FIGURES = RESULTS / "figures" / "cases"
SUMMARY_FIGURES = RESULTS / "figures" / "summary"
PHASE2 = ROOT / "results" / "phase2"

COLORS = {
    "sample": "#2A9D8F",
    "instrument": "#E76F51",
    "beam": "#457B9D",
    "neutral": "#4B5563",
}
FRAME_COLORS = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]

INSTRUMENT_CASES = [
    "case-011",
    "case-017",
    "case-020",
    "case-021",
    "case-045",
    "case-048",
    "case-055",
    "case-067",
    "case-073",
    "case-079",
]

# Controls are fixed a priori from labeled development cases. They cover every
# specimen represented among the instrument cases where a sample control exists,
# plus beam controls for the contested biological and graphene specimens.
CONTROL_CASES = [
    "case-003",  # graphene sample
    "case-004",  # silicon sample
    "case-009",  # gold sample
    "case-031",  # apoferritin sample
    "case-070",  # SrTiO3 sample
    "case-001",  # apoferritin beam
    "case-051",  # graphene beam
]
AUDIT_CASES = INSTRUMENT_CASES + CONTROL_CASES


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 120,
            "savefig.dpi": 220,
        }
    )


def save_case_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(CASE_FIGURES / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(CASE_FIGURES / f"{stem}.pdf", bbox_inches="tight", facecolor="white")


def save_summary_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("png", "svg", "pdf"):
        fig.savefig(SUMMARY_FIGURES / f"{stem}.{extension}", bbox_inches="tight", facecolor="white")


def bounding_crop(mask: np.ndarray) -> tuple[slice, slice]:
    yy, xx = np.where(mask)
    if not len(xx):
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    return slice(int(yy.min()), int(yy.max()) + 1), slice(int(xx.min()), int(xx.max()) + 1)


def angle_difference_degrees(a: float, b: float) -> float:
    return float(abs((b - a + 90.0) % 180.0 - 90.0))


@dataclass
class Spectrum:
    q: np.ndarray
    radial: np.ndarray
    angle_deg: np.ndarray
    directional: np.ndarray
    log_power_2d: np.ndarray
    high_fraction: float
    centroid_q: float
    anisotropy: float
    orientation_deg: float


def spectrum(frame: np.ndarray, pixel_a: float, radial_bins: int = 80, angular_bins: int = 72) -> Spectrum:
    """Physical-frequency spectrum of one aligned, mean-normalized image."""
    image = np.asarray(frame, dtype=float)
    image = image / max(float(np.mean(image)), 1e-12) - 1.0
    h, w = image.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(image * window))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=pixel_a))
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=pixel_a))
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    radius = np.hypot(xx, yy)
    angle = np.mod(np.degrees(np.arctan2(yy, xx)), 180.0)
    nyquist = 1.0 / (2.0 * pixel_a)
    valid = (radius > 0.02 * nyquist) & (radius <= nyquist)
    total = float(power[valid].sum()) + 1e-15
    normalized = power / total

    radial_edges = np.linspace(0.0, nyquist, radial_bins + 1)
    radial_index = np.clip(np.digitize(radius.ravel(), radial_edges) - 1, 0, radial_bins - 1)
    radial_sum = np.bincount(radial_index, weights=normalized.ravel(), minlength=radial_bins)
    radial_count = np.bincount(radial_index, minlength=radial_bins)
    radial = radial_sum / np.maximum(radial_count, 1)
    q = 0.5 * (radial_edges[:-1] + radial_edges[1:])

    annulus = (radius >= 0.08 * nyquist) & (radius <= 0.85 * nyquist)
    angle_edges = np.linspace(0.0, 180.0, angular_bins + 1)
    angular_index = np.clip(np.digitize(angle[annulus], angle_edges) - 1, 0, angular_bins - 1)
    directional = np.bincount(
        angular_index, weights=normalized[annulus], minlength=angular_bins
    )
    directional /= max(float(directional.mean()), 1e-15)
    angle_deg = 0.5 * (angle_edges[:-1] + angle_edges[1:])

    weights = normalized * annulus
    norm = float(weights.sum()) + 1e-15
    x2 = float((weights * xx**2).sum() / norm)
    y2 = float((weights * yy**2).sum() / norm)
    xy = float((weights * xx * yy).sum() / norm)
    tensor = np.array([[x2, xy], [xy, y2]])
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    anisotropy = float((eigenvalues[1] - eigenvalues[0]) / (eigenvalues.sum() + 1e-15))
    vector = eigenvectors[:, 1]
    orientation = float(np.mod(np.degrees(np.arctan2(vector[1], vector[0])), 180.0))
    high_fraction = float(normalized[(radius >= 0.60 * nyquist) & (radius <= nyquist)].sum())
    centroid_q = float((normalized[valid] * radius[valid]).sum() / (normalized[valid].sum() + 1e-15))
    return Spectrum(
        q=q,
        radial=radial,
        angle_deg=angle_deg,
        directional=directional,
        log_power_2d=np.log10(normalized + 1e-15),
        high_fraction=high_fraction,
        centroid_q=centroid_q,
        anisotropy=anisotropy,
        orientation_deg=orientation,
    )


def safe_spearman(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or np.ptp(values) < 1e-12:
        return 0.0
    return float(spearmanr(np.arange(len(values)), values).statistic)


def profile_l1(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / max(float(a.sum()), 1e-15)
    b = b / max(float(b.sum()), 1e-15)
    return float(np.abs(a - b).sum())


def case_inputs() -> tuple[dict[str, dict], dict[str, str], pd.DataFrame]:
    cases = {
        row["case"]: row
        for row in csv.DictReader((DATA / "cases.csv").open(encoding="utf-8"))
    }
    labels = {
        row["case"]: row["origin"]
        for row in csv.DictReader((DATA / "dev_labels.csv").open(encoding="utf-8"))
    }
    oof = pd.read_csv(PHASE2 / "oof_predictions.csv")
    oof = oof[
        (oof.model == "lda_with_specimen")
        & (oof.protocol == "repeated_stratified")
    ].set_index("case")
    assert all(cases[case_id]["split"] == "dev" for case_id in AUDIT_CASES)
    assert set(AUDIT_CASES).issubset(labels)
    return cases, labels, oof


def analyze_case(case: dict, label: str, prediction_row: pd.Series) -> dict:
    loaded = np.load(DATA / case["file"])
    frames = loaded["frames"].astype(float)
    stage_nm = loaded["stage_nm"].astype(float)
    pixel_a = float(case["pixel_A"])
    registered = register_series(frames, stage_nm, pixel_a)
    detector = analyze_detector_persistence(registered)
    common = common_valid_mask(registered.valid_masks)
    crop = bounding_crop(common)
    cropped = registered.aligned_raw[(slice(None),) + crop]
    cropped_mask = common[crop]
    spectra = [spectrum(frame, pixel_a) for frame in cropped]

    reference = gaussian_filter(registered.aligned_stabilized[0], 1.0, mode="reflect")
    reference_variance = float(np.var(reference[common])) + 1e-12
    frame_rows: list[dict] = []
    noise_change = []
    registered_ncc = []
    diff_energy_localization = []
    for index in range(5):
        valid = registered.valid_masks[0] & registered.valid_masks[index]
        current = gaussian_filter(registered.aligned_stabilized[index], 1.0, mode="reflect")
        delta = current[valid] - reference[valid]
        mse = float(np.mean(delta**2))
        excess = max(mse - SMOOTHED_DIFFERENCE_NOISE_FLOOR, 0.0) / reference_variance
        energy = delta**2
        threshold = np.quantile(energy, 0.90) if energy.size else 0.0
        localization = float(energy[energy >= threshold].sum() / max(float(energy.sum()), 1e-12))
        noise_change.append(excess)
        registered_ncc.append(overlap_ncc(reference, current, valid))
        diff_energy_localization.append(localization)
        result = None if index == 0 else registered.pair_results[index - 1]
        frame_rows.append(
            {
                "case": case["case"],
                "origin": label,
                "phase2_prediction": prediction_row.prediction,
                "specimen": case["specimen"],
                "frame": index + 1,
                "time_s": index * float(case["frame_interval_s"]),
                "mean_counts": float(frames[index].mean()),
                "contrast_cv": float(frames[index].std() / max(frames[index].mean(), 1e-12)),
                "registered_ncc": registered_ncc[-1],
                "noise_corrected_change": noise_change[-1],
                "difference_localization": diff_energy_localization[-1],
                "expected_dx_px": registered.expected_shifts_px[index, 0],
                "expected_dy_px": registered.expected_shifts_px[index, 1],
                "refined_dx_px": registered.shifts_px[index, 0],
                "refined_dy_px": registered.shifts_px[index, 1],
                "residual_dx_px": 0.0 if result is None else result.residual_dx,
                "residual_dy_px": 0.0 if result is None else result.residual_dy,
                "registration_confidence": np.nan if result is None else result.confidence_gap,
                "radial_centroid_invA": spectra[index].centroid_q,
                "high_frequency_fraction": spectra[index].high_fraction,
                "fourier_anisotropy": spectra[index].anisotropy,
                "fourier_orientation_deg": spectra[index].orientation_deg,
            }
        )

    means = np.array([row["mean_counts"] for row in frame_rows])
    residual = np.array(
        [[row["residual_dx_px"], row["residual_dy_px"]] for row in frame_rows]
    )
    high = np.array([s.high_fraction for s in spectra])
    anisotropy = np.array([s.anisotropy for s in spectra])
    orientations = np.array([s.orientation_deg for s in spectra])
    radial_end = profile_l1(spectra[0].radial, spectra[-1].radial)
    radial_steps = np.array(
        [profile_l1(spectra[i - 1].radial, spectra[i].radial) for i in range(1, 5)]
    )
    directional_end = profile_l1(spectra[0].directional, spectra[-1].directional)
    directional_steps = np.array(
        [
            profile_l1(spectra[i - 1].directional, spectra[i].directional)
            for i in range(1, 5)
        ]
    )
    adjacent_change = np.abs(np.diff(noise_change))
    valid_orientation_changes = [
        angle_difference_degrees(orientations[i - 1], orientations[i])
        * min(anisotropy[i - 1], anisotropy[i])
        for i in range(1, 5)
    ]
    case_row = {
        "case": case["case"],
        "audit_role": "instrument" if label == "instrument" else "comparison control",
        "origin": label,
        "phase2_prediction": prediction_row.prediction,
        "phase2_correct": bool(label == prediction_row.prediction),
        "specimen": case["specimen"],
        "pixel_A": pixel_a,
        "kV": int(case["kV"]),
        "dose_e_per_A2_per_s": float(case["dose_e_per_A2_per_s"]),
        "counts_per_px": float(case["counts_per_px"]),
        "stage_path_nm": float(np.linalg.norm(np.diff(stage_nm, axis=0), axis=1).sum()),
        "residual_shift_rms_px": float(np.sqrt(np.mean(np.sum(residual[1:] ** 2, axis=1)))),
        "residual_shift_max_step_px": float(np.max(np.linalg.norm(np.diff(residual, axis=0), axis=1))),
        "residual_shift_linearity": float(
            max(abs(np.corrcoef(np.arange(5), residual[:, axis])[0, 1]) for axis in (0, 1))
        ),
        "intensity_range_fraction": float(np.ptp(means) / max(float(means.mean()), 1e-12)),
        "intensity_max_step_fraction": float(np.max(np.abs(np.diff(means))) / max(float(means.mean()), 1e-12)),
        "registered_ncc_end": float(registered_ncc[-1]),
        "noise_change_end": float(noise_change[-1]),
        "noise_change_monotonicity": safe_spearman(np.asarray(noise_change)),
        "noise_change_abruptness": float(
            np.max(adjacent_change) / max(float(np.sum(adjacent_change)), 1e-12)
        ),
        "difference_localization_end": float(diff_energy_localization[-1]),
        "radial_profile_l1_end": radial_end,
        "radial_profile_max_step": float(radial_steps.max()),
        "radial_change_onset_frame": int(np.argmax(radial_steps) + 2),
        "directional_profile_l1_end": directional_end,
        "directional_profile_max_step": float(directional_steps.max()),
        "directional_change_onset_frame": int(np.argmax(directional_steps) + 2),
        "high_frequency_change": float(high[-1] - high[0]),
        "high_frequency_monotonicity": safe_spearman(high),
        "anisotropy_range": float(np.ptp(anisotropy)),
        "orientation_change_weighted_max": float(max(valid_orientation_changes)),
        "detector_hot_count": detector.hot_count_detector,
        "specimen_hot_count": detector.hot_count_specimen,
        "detector_hot_excess_log": detector.hot_excess_log,
        "detector_column_count": detector.column_count_detector,
        "specimen_column_count": detector.column_count_specimen,
        "detector_column_score": detector.column_score_detector,
        "specimen_column_score": detector.column_score_specimen,
        "minimum_valid_overlap": float(registered.valid_masks.mean(axis=(1, 2)).min()),
    }
    return {
        "case": case,
        "label": label,
        "prediction": prediction_row.prediction,
        "frames": frames,
        "registered": registered,
        "common": common,
        "crop": crop,
        "cropped_mask": cropped_mask,
        "spectra": spectra,
        "detector": detector,
        "frame_rows": frame_rows,
        "case_row": case_row,
    }


def overview_figure(analysis: dict) -> None:
    case = analysis["case"]
    case_id = case["case"]
    label = analysis["label"]
    prediction = analysis["prediction"]
    frames = analysis["frames"]
    registered = analysis["registered"]
    common = analysis["common"]
    crop = analysis["crop"]
    spectra = analysis["spectra"]
    frame_rows = pd.DataFrame(analysis["frame_rows"])
    pixel_a = float(case["pixel_A"])
    nyquist = 1.0 / (2.0 * pixel_a)

    aligned = registered.aligned_raw[(slice(None),) + crop]
    aligned_stabilized = registered.aligned_stabilized[(slice(None),) + crop]
    mask = common[crop]
    diffs = aligned_stabilized - aligned_stabilized[0]
    diffs[:, ~mask] = np.nan
    raw_lo, raw_hi = np.quantile(frames, [0.01, 0.99])
    diff_limit = float(np.nanquantile(np.abs(diffs[1:]), 0.99))
    diff_limit = max(diff_limit, 1e-6)
    fft_stack = np.stack([s.log_power_2d for s in spectra])
    finite_fft = fft_stack[np.isfinite(fft_stack)]
    fft_lo, fft_hi = np.quantile(finite_fft, [0.02, 0.995])

    fig = plt.figure(figsize=(19, 17), constrained_layout=True)
    grid = fig.add_gridspec(5, 5, height_ratios=[1, 1, 1, 1, 1.25])
    status = "correct" if label == prediction else f"misclassified as {prediction}"
    fig.suptitle(
        f"{case_id} | true: {label} | Phase 2 OOF: {prediction} ({status}) | "
        f"{case['specimen']}, {pixel_a:.4g} Å px⁻¹",
        fontsize=15,
        color=COLORS[label],
        fontweight="bold",
    )

    for index in range(5):
        ax = fig.add_subplot(grid[0, index])
        ax.imshow(frames[index], cmap="gray", vmin=raw_lo, vmax=raw_hi)
        ax.set_title(f"Frame {index + 1}, raw")
        ax.axis("off")

        ax = fig.add_subplot(grid[1, index])
        ax.imshow(aligned[index], cmap="gray", vmin=raw_lo, vmax=raw_hi)
        ax.set_title(f"Frame {index + 1}, registered")
        ax.axis("off")

        ax = fig.add_subplot(grid[2, index])
        image = ax.imshow(
            diffs[index], cmap="coolwarm", vmin=-diff_limit, vmax=diff_limit
        )
        ax.set_title(f"ΔA: frame {index + 1} − frame 1")
        ax.axis("off")
        if index == 4:
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="Anscombe residual")

        ax = fig.add_subplot(grid[3, index])
        image = ax.imshow(
            spectra[index].log_power_2d,
            cmap="magma",
            vmin=fft_lo,
            vmax=fft_hi,
            origin="lower",
            extent=[-nyquist, nyquist, -nyquist, nyquist],
        )
        ax.set_title(f"Frame {index + 1}, log Fourier power")
        ax.set_xlabel("qₓ (Å⁻¹)")
        if index == 0:
            ax.set_ylabel("qᵧ (Å⁻¹)")
        else:
            ax.set_yticklabels([])
        if index == 4:
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02, label="log₁₀ normalized power")

    ax = fig.add_subplot(grid[4, 0])
    for index, spectral in enumerate(spectra):
        ax.semilogy(
            spectral.q,
            np.maximum(spectral.radial, 1e-15),
            color=FRAME_COLORS[index],
            label=f"F{index + 1}",
            linewidth=1.6,
        )
    ax.set(title="Radial Fourier power", xlabel="Spatial frequency (Å⁻¹)", ylabel="Normalized radial power")
    ax.legend(ncol=2, frameon=False)

    ax = fig.add_subplot(grid[4, 1])
    for index, spectral in enumerate(spectra):
        ax.plot(
            spectral.angle_deg,
            spectral.directional,
            color=FRAME_COLORS[index],
            label=f"F{index + 1}",
            linewidth=1.6,
        )
    ax.set(
        title="Directional Fourier power",
        xlabel="Direction (degrees, modulo 180°)",
        ylabel="Power / angular mean",
        xlim=(0, 180),
    )

    ax = fig.add_subplot(grid[4, 2])
    frame = frame_rows.frame.to_numpy()
    ax.plot(frame, frame_rows.residual_dx_px, "o-", color="#6A4C93", label="Residual x")
    ax.plot(frame, frame_rows.residual_dy_px, "s-", color="#1982C4", label="Residual y")
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set(title="Unlogged residual displacement", xlabel="Frame", ylabel="Residual shift (pixels)", xticks=frame)
    ax.legend(frameon=False)

    ax = fig.add_subplot(grid[4, 3])
    intensity = frame_rows.mean_counts / frame_rows.mean_counts.iloc[0]
    high = frame_rows.high_frequency_fraction / max(frame_rows.high_frequency_fraction.iloc[0], 1e-12)
    ax.plot(frame, intensity, "o-", color="#F4A261", label="Mean counts / F1")
    ax.plot(frame, high, "s-", color="#457B9D", label="High-q power / F1")
    ax.set(title="Intensity and fine-frequency evolution", xlabel="Frame", ylabel="Relative value", xticks=frame)
    ax.legend(frameon=False)

    ax = fig.add_subplot(grid[4, 4])
    ax.plot(frame, frame_rows.noise_corrected_change, "o-", color=COLORS[label], label="Structural change")
    ax2 = ax.twinx()
    ax2.plot(frame, frame_rows.fourier_anisotropy, "s-", color="#6A4C93", label="Fourier anisotropy")
    ax.set(title="Structural and directional evolution", xlabel="Frame", ylabel="Noise-corrected change", xticks=frame)
    ax2.set_ylabel("Fourier anisotropy")
    handles = ax.get_lines() + ax2.get_lines()
    ax.legend(handles, [line.get_label() for line in handles], frameon=False, loc="upper left")
    save_case_figure(fig, f"{case_id}_physical_diagnostics")
    plt.close(fig)


def detector_figure(analysis: dict) -> None:
    case_id = analysis["case"]["case"]
    registered = analysis["registered"]
    detector = analysis["detector"]
    detector_z = local_positive_z(registered.stabilized)
    specimen_z = local_positive_z(registered.aligned_stabilized)
    det_col = column_z(registered.stabilized)
    spec_col = column_z(registered.aligned_stabilized)
    vmax = max(
        1.0,
        float(np.quantile(detector.hot_persistence_detector, 0.995)),
        float(np.quantile(detector.hot_persistence_specimen, 0.995)),
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    fig.suptitle(f"{case_id}: detector-fixed versus specimen-following persistence", fontsize=14, fontweight="bold")
    image = axes[0, 0].imshow(detector.hot_persistence_detector, cmap="viridis", vmin=0, vmax=vmax)
    axes[0, 0].set_title(f"Detector coordinates: persistence\nselected pixels = {detector.hot_count_detector}")
    axes[0, 0].axis("off")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046, label="Longest run / 5 frames")

    image = axes[0, 1].imshow(detector.hot_persistence_specimen, cmap="viridis", vmin=0, vmax=vmax)
    axes[0, 1].set_title(f"Specimen coordinates: persistence\nselected pixels = {detector.hot_count_specimen}")
    axes[0, 1].axis("off")
    fig.colorbar(image, ax=axes[0, 1], fraction=0.046, label="Longest run / 5 frames")

    image = axes[0, 2].imshow(np.max(detector_z, axis=0), cmap="magma", vmin=0, vmax=max(8, float(np.quantile(detector_z, 0.999))))
    yy, xx = np.where(detector.persistent_hot_mask_detector)
    axes[0, 2].scatter(xx, yy, s=16, facecolors="none", edgecolors="#00FFFF", linewidths=0.8, label="Selected detector-fixed")
    axes[0, 2].set_title("Maximum local detector-coordinate z-score")
    axes[0, 2].axis("off")
    if len(xx):
        axes[0, 2].legend(loc="lower right", frameon=True)
    fig.colorbar(image, ax=axes[0, 2], fraction=0.046, label="Robust z")

    for index in range(5):
        axes[1, 0].plot(det_col[index], color=FRAME_COLORS[index], linewidth=1.2, label=f"F{index + 1}")
        axes[1, 1].plot(spec_col[index], color=FRAME_COLORS[index], linewidth=1.2, label=f"F{index + 1}")
    axes[1, 0].set(title=f"Detector-coordinate column scores\nselected columns = {detector.column_count_detector}", xlabel="Detector column", ylabel="Column z")
    axes[1, 1].set(title=f"Specimen-coordinate column scores\nselected columns = {detector.column_count_specimen}", xlabel="Aligned column", ylabel="Column z")
    axes[1, 0].legend(ncol=2, frameon=False)

    max_detector = np.max(detector_z, axis=(1, 2))
    max_specimen = np.max(specimen_z, axis=(1, 2))
    axes[1, 2].plot(np.arange(1, 6), max_detector, "o-", color="#E76F51", label="Detector coordinates")
    axes[1, 2].plot(np.arange(1, 6), max_specimen, "s-", color="#2A9D8F", label="Specimen coordinates")
    axes[1, 2].axhline(6, color="#777777", linewidth=1, label="Hot threshold")
    axes[1, 2].set(title="Strongest local outlier by frame", xlabel="Frame", ylabel="Maximum robust z", xticks=np.arange(1, 6))
    axes[1, 2].legend(frameon=False)
    save_case_figure(fig, f"{case_id}_detector_persistence")
    plt.close(fig)


def summary_figure(summary: pd.DataFrame) -> None:
    metrics = [
        "residual_shift_rms_px",
        "intensity_max_step_fraction",
        "radial_profile_max_step",
        "directional_profile_max_step",
        "anisotropy_range",
        "noise_change_monotonicity",
        "detector_hot_excess_log",
        "detector_column_score",
    ]
    labels = [
        "Residual shift RMS",
        "Largest intensity step",
        "Radial spectral step",
        "Directional spectral step",
        "Anisotropy range",
        "Structural monotonicity",
        "Detector hot excess",
        "Detector column score",
    ]
    data = summary.set_index("case")[metrics].astype(float)
    median = data.median(axis=0)
    mad = (data - median).abs().median(axis=0).replace(0, 1.0)
    scaled = ((data - median) / (1.4826 * mad)).clip(-3, 3)
    order = summary.sort_values(["audit_role", "phase2_correct", "case"]).case.tolist()
    scaled = scaled.loc[order]

    fig, ax = plt.subplots(figsize=(11.5, 9), constrained_layout=True)
    cmap = LinearSegmentedColormap.from_list("audit", ["#2166AC", "#F7F7F7", "#B2182B"])
    image = ax.imshow(scaled.to_numpy(), cmap=cmap, vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)), labels, rotation=35, ha="right")
    ylabels = []
    for case_id in order:
        row = summary.set_index("case").loc[case_id]
        marker = "✓" if row.phase2_correct else "×"
        ylabels.append(f"{case_id}  {row.origin}→{row.phase2_prediction}  {marker}")
    ax.set_yticks(np.arange(len(order)), ylabels)
    ax.set_title("Physical diagnostic signatures across the audit cohort\nrobustly scaled within the 17 labeled development cases")
    for index, case_id in enumerate(order):
        origin = summary.set_index("case").loc[case_id, "origin"]
        ax.get_yticklabels()[index].set_color(COLORS[origin])
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, label="Robust z-score (clipped to ±3)")
    save_summary_figure(fig, "physical_signature_matrix")
    plt.close(fig)


def proposed_features() -> pd.DataFrame:
    rows = [
        {
            "priority": 1,
            "feature": "ctf_radial_step_score",
            "physical_motivation": "A defocus step redistributes contrast radially and persistently without requiring specimen motion or damage.",
            "mathematical_definition": "max_t median_q |log(P_t(q)+eps)-log(P_{t-1}(q)+eps)| after radial smoothing, evaluated on common physical q support; retain onset t.",
            "units": "dimensionless log-power difference",
            "expected_sample": "Near noise floor after valid-overlap registration.",
            "expected_instrument": "Large one-frame step that persists; approximately radial for pure defocus.",
            "expected_beam": "Usually progressive rather than a single persistent step; may also alter radial power.",
            "confounders": "Abrupt specimen entry/exit, crystalline peak changes, thickness change, residual registration and CTF-zero sampling.",
            "synthetic_validation": "Simulate fixed specimens with controlled defocus steps spanning sign and magnitude, Poisson count levels, pixel sizes and stage shifts; compare against damage-only and sample-only controls.",
            "computational_feasibility": "Low: five windowed FFTs and one-dimensional smoothing per case.",
        },
        {
            "priority": 2,
            "feature": "fourier_quadrupole_step",
            "physical_motivation": "Two-fold astigmatism changes the magnitude and/or phase of the second angular Fourier harmonic.",
            "mathematical_definition": "Q2_t=sum_{q,theta} w(q)P_t(q,theta)exp(i2theta)/sum w(q)P_t; feature=max_t |Q2_t-Q2_{t-1}| with magnitude and phase reported separately.",
            "units": "dimensionless complex harmonic; phase in degrees",
            "expected_sample": "Stable after alignment unless specimen texture or field of view changes.",
            "expected_instrument": "Abrupt persistent change in |Q2| or its orientation.",
            "expected_beam": "Often gradual; directional damage can confound the response.",
            "confounders": "Strong lattice orientation, weak-anisotropy angle instability, cropped support and directional specimen damage.",
            "synthetic_validation": "Sweep astigmatism magnitude and azimuth on isotropic and crystalline specimens; rotate specimens independently and test invariance of the temporal step score.",
            "computational_feasibility": "Low: derived from the same FFTs as the radial score.",
        },
        {
            "priority": 3,
            "feature": "unlogged_drift_velocity_evidence",
            "physical_motivation": "Instrument drift should produce a coherent residual displacement trajectory, whereas the Phase 2 RMS discards direction and temporal linearity.",
            "mathematical_definition": "Fit r_t=v t+b to refined-minus-logged shifts; report |v|, robust R2, maximum residual step and sign consistency.",
            "units": "pixels per second, dimensionless R2, pixels",
            "expected_sample": "Residuals centered near zero with no coherent velocity.",
            "expected_instrument": "Non-zero coherent velocity or an abrupt unlogged displacement.",
            "expected_beam": "No systematic rigid residual unless damage biases registration.",
            "confounders": "Periodic lattice ambiguity, local damage, calibration error and stage-readout uncertainty.",
            "synthetic_validation": "Inject known subpixel velocities and steps independently of logged stage motion across periodic and non-periodic specimens; measure bias and false drift under damage.",
            "computational_feasibility": "Very low: robust regression on five two-dimensional residuals.",
        },
        {
            "priority": 4,
            "feature": "robust_global_gain_step",
            "physical_motivation": "An abrupt illumination, exposure or detector-gain change is global and is poorly represented by a five-point intensity slope.",
            "mathematical_definition": "max_t |median_{Omega_t} log[(I_t+alpha)/(I_{t-1}+alpha)]| with spatial MAD of the log ratio and persistence after the step.",
            "units": "log intensity ratio; spatial MAD dimensionless",
            "expected_sample": "Near zero after overlap restriction unless thickness composition changes.",
            "expected_instrument": "Large spatially uniform step with low ratio-map MAD.",
            "expected_beam": "Usually progressive and may be spatially heterogeneous.",
            "confounders": "Abrupt thickness/FOV changes, saturation, vacuum background changes and Poisson bias at low counts.",
            "synthetic_validation": "Apply known multiplicative gain steps before Poisson sampling over count levels; compare with localized mass loss and stage-driven FOV changes.",
            "computational_feasibility": "Very low: robust summaries of four overlap-restricted ratio maps.",
        },
        {
            "priority": 5,
            "feature": "detector_coordinate_log_likelihood_ratio",
            "physical_motivation": "Hot pixels and gain columns remain fixed in detector coordinates; hard counts lose evidence when motion is small or thresholds are narrowly missed.",
            "mathematical_definition": "Sum per-pixel/column robust noise log-likelihoods for detector-fixed tracks minus specimen-aligned tracks, marginalized over stage uncertainty.",
            "units": "log-likelihood ratio",
            "expected_sample": "Non-positive when bright structure follows the specimen.",
            "expected_instrument": "Positive for persistent detector pixels or columns.",
            "expected_beam": "Near zero unless damage creates repeated bright outliers.",
            "confounders": "Minimal stage motion, lattice coincidences, interpolation correlations and non-Poisson detector noise.",
            "synthetic_validation": "Inject hot pixels and signed column gains with controlled persistence/amplitude; sweep stage path, count level and bright lattice contrast.",
            "computational_feasibility": "Moderate: existing residual maps plus a small uncertainty grid; no model training required.",
        },
        {
            "priority": 6,
            "feature": "step_vs_dose_trajectory_evidence",
            "physical_motivation": "Instrument interventions are often abrupt and persistent, while beam damage is expected to accumulate with dose.",
            "mathematical_definition": "Difference in leave-one-frame-out robust loss (or BIC) between a one-change-point persistent-step model and a monotone dose-response model fitted to structural and spectral trajectories.",
            "units": "dimensionless evidence difference",
            "expected_sample": "Both models weak when registered structure is stable.",
            "expected_instrument": "Step model preferred.",
            "expected_beam": "Dose-response model preferred.",
            "confounders": "Only five frames, abrupt knock-on events, delayed damage onset and simulator-specific dose kinetics.",
            "synthetic_validation": "Generate matched single-step, linear-dose, saturating-dose and delayed-onset trajectories at multiple noise levels; require stable sign rather than calibrated probability.",
            "computational_feasibility": "Low, but reliability must be stress-tested because only four transitions are observed.",
        },
        {
            "priority": 7,
            "feature": "difference_field_participation_ratio",
            "physical_motivation": "Global optical changes affect much of the image, whereas defects and many specimen changes are localized; the existing top-decile energy fraction is constrained and saturates.",
            "mathematical_definition": "PR_t=(sum_x E_t(x))^2/[N sum_x E_t(x)^2] for noise-corrected difference energy E on valid overlap, with multiscale PR reported at onset.",
            "units": "fraction of valid pixels",
            "expected_sample": "Depends on specimen/FOV motion; often localized after correct registration.",
            "expected_instrument": "High for global defocus/astigmatism/gain, very low for a hot pixel or column.",
            "expected_beam": "Intermediate and progressively changing with damage morphology.",
            "confounders": "Diffuse biological damage, periodic residual registration and image edges.",
            "synthetic_validation": "Inject equal-energy perturbations with controlled support, optical blur, column defects and progressive damage; test invariance to amplitude and overlap fraction.",
            "computational_feasibility": "Very low: one scalar per existing difference map and scale.",
        },
    ]
    return pd.DataFrame(rows)


def write_selection(cases: dict[str, dict], labels: dict[str, str], oof: pd.DataFrame) -> None:
    rows = []
    for case_id in AUDIT_CASES:
        rows.append(
            {
                "case": case_id,
                "origin": labels[case_id],
                "specimen": cases[case_id]["specimen"],
                "phase2_prediction": oof.loc[case_id, "prediction"],
                "audit_role": "all labeled instrument cases" if case_id in INSTRUMENT_CASES else "fixed comparison control",
                "selection_reason": "instrument census" if case_id in INSTRUMENT_CASES else {
                    "case-003": "graphene sample control",
                    "case-004": "silicon sample control and former baseline hot-pixel false positive",
                    "case-009": "gold sample control and former baseline hot-pixel false positive",
                    "case-031": "apoferritin sample control",
                    "case-070": "SrTiO3 sample control",
                    "case-001": "apoferritin beam control",
                    "case-051": "graphene beam control",
                }[case_id],
            }
        )
    pd.DataFrame(rows).to_csv(RESULTS / "case_selection.csv", index=False)


def main() -> None:
    configure_style()
    CASE_FIGURES.mkdir(parents=True, exist_ok=True)
    SUMMARY_FIGURES.mkdir(parents=True, exist_ok=True)
    cases, labels, oof = case_inputs()
    write_selection(cases, labels, oof)
    analyses = []
    for index, case_id in enumerate(AUDIT_CASES, start=1):
        analysis = analyze_case(cases[case_id], labels[case_id], oof.loc[case_id])
        analyses.append(analysis)
        overview_figure(analysis)
        if case_id in INSTRUMENT_CASES:
            detector_figure(analysis)
        print(f"[{index:02d}/{len(AUDIT_CASES)}] {case_id}", flush=True)

    frame_table = pd.DataFrame(
        [row for analysis in analyses for row in analysis["frame_rows"]]
    )
    case_table = pd.DataFrame([analysis["case_row"] for analysis in analyses])
    frame_table.to_csv(RESULTS / "frame_diagnostics.csv", index=False)
    case_table.to_csv(RESULTS / "physical_audit_measurements.csv", index=False)
    summary_figure(case_table)
    proposed_features().to_csv(RESULTS / "proposed_feature_dictionary.csv", index=False)
    manifest = {
        "phase": "3A.1",
        "scope": "physical audit only",
        "instrument_cases": INSTRUMENT_CASES,
        "comparison_controls": CONTROL_CASES,
        "n_instrument_cases": len(INSTRUMENT_CASES),
        "n_control_cases": len(CONTROL_CASES),
        "labels_source": "official development labels only",
        "test_labels_accessed": False,
        "classifier_trained": False,
        "model_features_modified": False,
        "final_predictions_generated": False,
        "phase2_checkpoint": "ae1b011fa4bf39881b13f5c374b4552624ab9c4e",
        "official_checkpoint": "8cc3755640e0c2b881a4c56113390a2a989ed2cc",
    }
    (RESULTS / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
