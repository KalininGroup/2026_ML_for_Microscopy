"""Interpretable Phase 3A feature extraction for five-frame TEM sequences.

The module is label-free and reusable for development or test sequences.  It
does not scale, impute, select, threshold, or classify cases.  All image
comparisons use the valid non-wrapped overlap returned by the frozen Phase 2
stage-constrained registration.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter

from src.phase2.detector import column_coherence, column_z, local_positive_z
from src.phase2.features import SMOOTHED_DIFFERENCE_NOISE_FLOOR
from src.phase2.registration import RegisteredSeries, common_valid_mask, register_series


PHASE3A_FEATURES = [
    "ctf_radial_step_score",
    "fourier_quadrupole_step",
    "unlogged_drift_velocity_evidence",
    "step_vs_dose_trajectory_evidence",
    "detector_coordinate_log_likelihood_ratio",
]

CANDIDATE_ADDITIONAL_FEATURES = [
    "robust_global_gain_step",
    "difference_field_participation_ratio",
]


def _crop_from_mask(mask: np.ndarray) -> tuple[slice, slice]:
    yy, xx = np.where(mask)
    if not len(xx):
        return slice(0, mask.shape[0]), slice(0, mask.shape[1])
    return slice(int(yy.min()), int(yy.max()) + 1), slice(int(xx.min()), int(xx.max()) + 1)


def _normalised_power(frame: np.ndarray, pixel_a: float) -> tuple[np.ndarray, ...]:
    image = np.asarray(frame, dtype=float)
    image = image / max(float(np.mean(image)), 1e-12) - 1.0
    h, w = image.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.fftshift(np.fft.fft2(image * window))) ** 2
    qy = np.fft.fftshift(np.fft.fftfreq(h, d=pixel_a))
    qx = np.fft.fftshift(np.fft.fftfreq(w, d=pixel_a))
    yy, xx = np.meshgrid(qy, qx, indexing="ij")
    radius = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)
    nyquist = 1.0 / (2.0 * pixel_a)
    support = (radius >= 0.04 * nyquist) & (radius <= 0.85 * nyquist)
    power = power / (float(power[support].sum()) + 1e-15)
    return power, radius, theta, xx, yy, np.asarray(nyquist)


@dataclass(frozen=True)
class FourierTrajectories:
    q_inv_a: np.ndarray
    radial_log: np.ndarray
    q2: np.ndarray
    q2_bands: np.ndarray
    radial_pc: np.ndarray
    radial_step_score: float
    radial_step_onset_frame: int
    radial_reversible_score: float
    radial_progressive_score: float
    quadrupole_step: float
    quadrupole_onset_frame: int
    quadrupole_orientation_step_deg: float


def _regime_step_scalar(values: np.ndarray, floor: float = 0.01) -> tuple[float, int]:
    """Largest persistent pre/post change with within-regime stability penalty."""
    values = np.asarray(values)
    best = (-np.inf, 2)
    for split in range(1, len(values) - 1):
        pre = values[:split]
        post = values[split:]
        delta = np.linalg.norm(np.mean(post, axis=0) - np.mean(pre, axis=0))
        within = np.sqrt(
            np.mean(np.linalg.norm(pre - np.mean(pre, axis=0), axis=-1) ** 2)
            + np.mean(np.linalg.norm(post - np.mean(post, axis=0), axis=-1) ** 2)
        )
        balance = np.sqrt(split * (len(values) - split)) / len(values)
        stability = delta / (delta + within + floor)
        score = float(delta * balance * stability)
        if score > best[0]:
            best = (score, split + 1)
    return max(best[0], 0.0), best[1]


def _shape_scores(trajectory: np.ndarray) -> tuple[float, float]:
    y = np.asarray(trajectory, dtype=float)
    y = y - y[0]
    scale = np.linalg.norm(y) + 1e-12
    y /= scale
    progressive = np.arange(5, dtype=float)
    progressive -= progressive[0]
    progressive /= np.linalg.norm(progressive)
    reversible_templates = [
        np.array([0, 1, 1, 0, 0], float),
        np.array([0, 0, 1, 1, 0], float),
        np.array([0, 1, 1, 1, 0], float),
    ]
    p = abs(float(np.dot(y, progressive)))
    r = max(abs(float(np.dot(y, t / np.linalg.norm(t)))) for t in reversible_templates)
    return r, p


def fourier_trajectories(aligned: np.ndarray, common: np.ndarray, pixel_a: float) -> FourierTrajectories:
    crop = _crop_from_mask(common)
    frames = np.asarray(aligned[(slice(None),) + crop], dtype=float)
    radial_bins = 64
    radial_rows = []
    q2_rows = []
    band_rows = []
    q_centres = None
    for frame in frames:
        power, radius, theta, _xx, yy, nyquist_value = _normalised_power(frame, pixel_a)
        nyquist = float(nyquist_value)
        edges = np.linspace(0.04 * nyquist, 0.85 * nyquist, radial_bins + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        index = np.digitize(radius.ravel(), edges) - 1
        valid = (index >= 0) & (index < radial_bins)
        sums = np.bincount(index[valid], weights=power.ravel()[valid], minlength=radial_bins)
        counts = np.bincount(index[valid], minlength=radial_bins)
        profile = sums / np.maximum(counts, 1)
        profile = gaussian_filter1d(profile, 1.0, mode="nearest")
        profile /= float(profile.sum()) + 1e-15
        radial_rows.append(profile)
        q_centres = centres

        # A detector column creates a horizontal Fourier streak (qy ~= 0).
        # Excluding a narrow detector-axis wedge reduces that confounder while
        # retaining most of the annular optical anisotropy information.
        axis_exclusion = np.abs(yy) > 0.035 * nyquist
        annulus = (radius >= 0.10 * nyquist) & (radius <= 0.78 * nyquist) & axis_exclusion
        weights = power[annulus]
        q2_rows.append(np.sum(weights * np.exp(2j * theta[annulus])) / (weights.sum() + 1e-15))
        bands = []
        for lo, hi in ((0.10, 0.30), (0.30, 0.52), (0.52, 0.78)):
            mask = (radius >= lo * nyquist) & (radius < hi * nyquist) & axis_exclusion
            w = power[mask]
            bands.append(np.sum(w * np.exp(2j * theta[mask])) / (w.sum() + 1e-15))
        band_rows.append(bands)

    radial = np.asarray(radial_rows)
    eps = max(float(np.median(radial)) * 0.05, 1e-12)
    radial_log = np.log(radial + eps)
    radial_log -= radial_log.mean(axis=1, keepdims=True)
    u, s, _vh = np.linalg.svd(radial_log - radial_log.mean(axis=0), full_matrices=False)
    radial_pc = u[:, 0] * s[0] if s.size else np.zeros(5)
    if radial_pc[-1] < radial_pc[0]:
        radial_pc *= -1
    radial_score, radial_onset = _regime_step_scalar(radial_log / np.sqrt(radial_bins), floor=0.01)
    radial_reversible, radial_progressive = _shape_scores(radial_pc)

    q2 = np.asarray(q2_rows)
    q2_vector = np.column_stack([q2.real, q2.imag])
    q2_score, q2_onset = _regime_step_scalar(q2_vector, floor=0.003)
    before = np.mean(q2[: q2_onset - 1])
    after = np.mean(q2[q2_onset - 1 :])
    orientation_step = abs(np.degrees(0.5 * np.angle(after / (before + 1e-15))))
    orientation_step = float(min(orientation_step, 90.0))
    return FourierTrajectories(
        q_inv_a=np.asarray(q_centres),
        radial_log=radial_log,
        q2=q2,
        q2_bands=np.asarray(band_rows),
        radial_pc=radial_pc,
        radial_step_score=float(radial_score),
        radial_step_onset_frame=int(radial_onset),
        radial_reversible_score=float(radial_reversible),
        radial_progressive_score=float(radial_progressive),
        quadrupole_step=float(q2_score),
        quadrupole_onset_frame=int(q2_onset),
        quadrupole_orientation_step_deg=orientation_step,
    )


def _registration_reliability(registered: RegisteredSeries) -> tuple[np.ndarray, float, float]:
    confidence = np.array([np.nan] + [r.confidence_gap for r in registered.pair_results], dtype=float)
    confidence[0] = np.nanmedian(confidence[1:]) if len(confidence) > 1 else 1.0
    reliability = confidence / (confidence + 0.01)
    median_reliability = float(np.nanmedian(reliability))
    stage_path_px = float(np.linalg.norm(np.diff(registered.expected_shifts_px, axis=0), axis=1).sum())
    coordinate_identifiability = float(np.clip(stage_path_px / 2.0, 0.15, 1.0) * median_reliability)
    return reliability, median_reliability, coordinate_identifiability


def residual_motion_features(registered: RegisteredSeries, frame_interval_s: float) -> dict[str, float]:
    residual = registered.shifts_px - registered.expected_shifts_px
    time_s = np.arange(len(residual), dtype=float) * frame_interval_s
    reliability, median_reliability, _ = _registration_reliability(registered)
    design = np.column_stack([np.ones_like(time_s), time_s])
    w = np.sqrt(np.maximum(reliability, 0.05))[:, None]
    beta = np.linalg.lstsq(design * w, residual * w, rcond=None)[0]
    fitted = design @ beta
    mean = np.average(residual, axis=0, weights=np.maximum(reliability, 0.05))
    sse = float(np.sum(reliability[:, None] * (residual - fitted) ** 2))
    sst = float(np.sum(reliability[:, None] * (residual - mean) ** 2))
    r2 = float(np.clip(1.0 - sse / max(sst, 1e-12), 0.0, 1.0))
    increments = np.diff(residual, axis=0)
    direction_consistency = float(
        np.linalg.norm(np.sum(increments, axis=0)) / (np.sum(np.linalg.norm(increments, axis=1)) + 1e-12)
    )
    velocity = np.asarray(beta[1], dtype=float)
    speed = float(np.linalg.norm(velocity))
    evidence = speed * np.sqrt(r2) * direction_consistency * median_reliability
    max_step = float(np.max(np.linalg.norm(increments, axis=1)))
    return {
        "unlogged_drift_velocity_evidence": float(evidence),
        "residual_velocity_px_per_s": speed,
        "residual_velocity_dx_px_per_s": float(velocity[0]),
        "residual_velocity_dy_px_per_s": float(velocity[1]),
        "residual_trajectory_r2": r2,
        "residual_direction_consistency": direction_consistency,
        "residual_abrupt_step_px": max_step,
        "registration_reliability": median_reliability,
        "periodic_alias_risk": float(1.0 - median_reliability),
    }


def _soft_track_score(
    z: np.ndarray,
    threshold: float,
    coherence: np.ndarray | None = None,
    top_k: int = 32,
) -> float:
    same_sign = np.sign(z[:-1]) == np.sign(z[1:])
    pair_strength = np.minimum(np.abs(z[:-1]), np.abs(z[1:]))
    if coherence is not None:
        pair_strength *= np.minimum(coherence[:-1], coherence[1:])
    pair_strength = np.where(same_sign, pair_strength, 0.0)
    persistent = np.max(pair_strength, axis=0)
    # Aggregate only positive excess over the noise threshold.  Summing a
    # softplus baseline over every image pixel allowed thousands of ordinary
    # noise samples to swamp a small number of real defects.
    excess = np.maximum(persistent - threshold, 0.0) ** 2
    if excess.size > top_k:
        excess = np.partition(excess.ravel(), -top_k)[-top_k:]
    return float(np.log1p(np.sum(excess)))


def detector_coordinate_evidence(registered: RegisteredSeries) -> dict[str, float]:
    common = common_valid_mask(registered.valid_masks)
    crop = _crop_from_mask(common)
    detector_stack = registered.stabilized[(slice(None),) + crop]
    specimen_stack = registered.aligned_stabilized[(slice(None),) + crop]
    detector_z = local_positive_z(detector_stack)
    specimen_z = local_positive_z(specimen_stack)
    detector_pixel = _soft_track_score(detector_z, threshold=4.5)
    specimen_pixel = _soft_track_score(specimen_z, threshold=4.5)
    detector_column = _soft_track_score(
        column_z(detector_stack), 5.0, column_coherence(detector_stack), top_k=8
    )
    specimen_column = _soft_track_score(
        column_z(specimen_stack), 5.0, column_coherence(specimen_stack), top_k=8
    )
    _reliability, _median, identifiability = _registration_reliability(registered)
    raw = (detector_pixel - specimen_pixel) + 0.65 * (detector_column - specimen_column)
    # The requested historical name is retained for interface compatibility.
    # This is a continuous evidence score, not a calibrated likelihood ratio.
    return {
        "detector_coordinate_log_likelihood_ratio": float(identifiability * raw),
        "detector_coordinate_pixel_evidence": float(detector_pixel - specimen_pixel),
        "detector_coordinate_column_evidence": float(detector_column - specimen_column),
        "detector_coordinate_identifiability": identifiability,
    }


def _fit_template_family(trajectories: np.ndarray) -> tuple[dict[str, float], str]:
    n_frames, n_signals = trajectories.shape
    templates: dict[str, list[np.ndarray]] = {
        "constant": [np.zeros(n_frames)],
        "persistent_step": [
            np.r_[np.zeros(k), np.ones(n_frames - k)] for k in (1, 2, 3)
        ],
        "reversible": [
            np.array([0, 1, 1, 0, 0], float),
            np.array([0, 0, 1, 1, 0], float),
            np.array([0, 1, 1, 1, 0], float),
        ],
        "progressive": [np.linspace(0, 1, n_frames)],
        "saturating_dose": [
            (1 - np.exp(-rate * np.linspace(0, 1, n_frames))) / (1 - np.exp(-rate))
            for rate in (0.7, 1.5, 3.0)
        ],
    }
    scores: dict[str, float] = {}
    n = n_frames * n_signals
    for family, candidates in templates.items():
        candidate_scores = []
        for template in candidates:
            design = np.column_stack([np.ones(n_frames), template])
            if family == "constant":
                design = design[:, :1]
            fitted = np.empty_like(trajectories)
            for column in range(n_signals):
                beta = np.linalg.lstsq(design, trajectories[:, column], rcond=None)[0]
                fitted[:, column] = design @ beta
            sse = float(np.sum((trajectories - fitted) ** 2)) + 1e-9
            parameters = n_signals * design.shape[1]
            bic = n * np.log(sse / n) + parameters * np.log(n)
            candidate_scores.append(float(bic))
        # Penalize selecting the best member of a small enumerated family.
        scores[family] = min(candidate_scores) + 2.0 * np.log(len(candidates))
    return scores, min(scores, key=scores.get)


def structural_trajectory(registered: RegisteredSeries, common: np.ndarray) -> np.ndarray:
    ref = gaussian_filter(registered.aligned_stabilized[0], 1.0, mode="reflect")
    variance = float(np.var(ref[common])) + 1e-12
    out = []
    for index in range(len(registered.raw)):
        valid = registered.valid_masks[0] & registered.valid_masks[index]
        cur = gaussian_filter(registered.aligned_stabilized[index], 1.0, mode="reflect")
        mse = float(np.mean((cur[valid] - ref[valid]) ** 2))
        out.append(max(mse - SMOOTHED_DIFFERENCE_NOISE_FLOOR, 0.0) / variance)
    return np.asarray(out)


def trajectory_evidence(
    fourier: FourierTrajectories, structural: np.ndarray
) -> tuple[float, dict[str, float | str]]:
    signals = np.column_stack(
        [fourier.radial_pc, fourier.q2.real, fourier.q2.imag, structural]
    )
    kept = []
    for column in range(signals.shape[1]):
        values = signals[:, column] - signals[0, column]
        scale = float(np.ptp(values))
        if scale > 1e-9:
            kept.append(values / scale)
    if not kept:
        return 0.0, {"trajectory_best_model": "constant", "trajectory_signal_count": 0}
    trajectories = np.column_stack(kept)
    scores, best = _fit_template_family(trajectories)
    optical = min(scores["persistent_step"], scores["reversible"])
    dose = min(scores["progressive"], scores["saturating_dose"])
    evidence = float((dose - optical) / trajectories.size)
    diagnostics: dict[str, float | str] = {
        "trajectory_best_model": best,
        "trajectory_signal_count": int(trajectories.shape[1]),
    }
    diagnostics.update({f"trajectory_bic_{key}": value for key, value in scores.items()})
    return evidence, diagnostics


def global_gain_step(registered: RegisteredSeries) -> tuple[float, int, float]:
    scores = []
    amplitudes = []
    for index in range(1, len(registered.raw)):
        valid = registered.valid_masks[index - 1] & registered.valid_masks[index]
        a = np.clip(registered.aligned_raw[index - 1][valid], 0, None)
        b = np.clip(registered.aligned_raw[index][valid], 0, None)
        log_ratio = np.log((b + 3.0 / 8.0) / (a + 3.0 / 8.0))
        amplitude = float(np.median(log_ratio))
        mad = float(1.4826 * np.median(np.abs(log_ratio - amplitude)))
        uniformity = abs(amplitude) / (abs(amplitude) + mad + 1e-9)
        scores.append(abs(amplitude) * uniformity)
        amplitudes.append(amplitude)
    onset = int(np.argmax(scores) + 2)
    return float(max(scores)), onset, float(amplitudes[onset - 2])


def difference_participation(registered: RegisteredSeries) -> tuple[float, int]:
    values = []
    for index in range(1, len(registered.raw)):
        valid = registered.valid_masks[index - 1] & registered.valid_masks[index]
        a = gaussian_filter(registered.aligned_stabilized[index - 1], 1.0, mode="reflect")
        b = gaussian_filter(registered.aligned_stabilized[index], 1.0, mode="reflect")
        delta2 = (b[valid] - a[valid]) ** 2
        energy = np.maximum(delta2 - SMOOTHED_DIFFERENCE_NOISE_FLOOR, 0.0)
        if float(energy.sum()) <= 1e-12:
            values.append(0.0)
        else:
            values.append(float(energy.sum() ** 2 / (len(energy) * np.sum(energy**2) + 1e-12)))
    onset = int(np.argmax(values) + 2)
    return float(max(values)), onset


def extract_phase3a_features(
    frames: np.ndarray,
    stage_nm: np.ndarray,
    pixel_a: float,
    frame_interval_s: float,
    dose_rate_e_per_a2_per_s: float,
    registered: RegisteredSeries | None = None,
) -> tuple[dict[str, float], list[dict[str, float | str]]]:
    """Extract Phase 3A candidates and diagnostics from one five-frame case."""
    start = time.perf_counter()
    if registered is None:
        registered = register_series(frames, stage_nm, pixel_a)
    common = common_valid_mask(registered.valid_masks)
    fourier = fourier_trajectories(registered.aligned_normalized, common, pixel_a)
    motion = residual_motion_features(registered, frame_interval_s)
    detector = detector_coordinate_evidence(registered)
    structural = structural_trajectory(registered, common)
    temporal_score, temporal_diagnostics = trajectory_evidence(fourier, structural)
    gain_score, gain_onset, gain_signed = global_gain_step(registered)
    participation, participation_onset = difference_participation(registered)
    features: dict[str, float] = {
        "ctf_radial_step_score": fourier.radial_step_score,
        "fourier_quadrupole_step": fourier.quadrupole_step,
        "unlogged_drift_velocity_evidence": motion["unlogged_drift_velocity_evidence"],
        "step_vs_dose_trajectory_evidence": temporal_score,
        "detector_coordinate_log_likelihood_ratio": detector[
            "detector_coordinate_log_likelihood_ratio"
        ],
        "robust_global_gain_step": gain_score,
        "difference_field_participation_ratio": participation,
    }
    diagnostics: dict[str, float | str] = {
        **motion,
        **detector,
        **temporal_diagnostics,
        "radial_step_onset_frame": fourier.radial_step_onset_frame,
        "radial_reversible_score": fourier.radial_reversible_score,
        "radial_progressive_score": fourier.radial_progressive_score,
        "quadrupole_onset_frame": fourier.quadrupole_onset_frame,
        "quadrupole_orientation_step_deg": fourier.quadrupole_orientation_step_deg,
        "global_gain_onset_frame": gain_onset,
        "global_gain_signed_log_ratio": gain_signed,
        "participation_onset_frame": participation_onset,
        "minimum_valid_overlap": float(registered.valid_masks.mean(axis=(1, 2)).min()),
        "extraction_time_s": float(time.perf_counter() - start),
    }
    traces: list[dict[str, float | str]] = []
    cumulative_dose_step = dose_rate_e_per_a2_per_s * frame_interval_s
    residual = registered.shifts_px - registered.expected_shifts_px
    q2_bands = fourier.q2_bands
    for index in range(5):
        traces.append(
            {
                "frame": index + 1,
                "time_s": index * frame_interval_s,
                "cumulative_dose_e_per_A2": index * cumulative_dose_step,
                "radial_pc": float(fourier.radial_pc[index]),
                "quadrupole_real": float(fourier.q2[index].real),
                "quadrupole_imag": float(fourier.q2[index].imag),
                "quadrupole_magnitude": float(abs(fourier.q2[index])),
                "quadrupole_orientation_deg": float(
                    np.mod(np.degrees(0.5 * np.angle(fourier.q2[index])), 180.0)
                ),
                "quadrupole_low_real": float(q2_bands[index, 0].real),
                "quadrupole_low_imag": float(q2_bands[index, 0].imag),
                "quadrupole_mid_real": float(q2_bands[index, 1].real),
                "quadrupole_mid_imag": float(q2_bands[index, 1].imag),
                "quadrupole_high_real": float(q2_bands[index, 2].real),
                "quadrupole_high_imag": float(q2_bands[index, 2].imag),
                "residual_dx_px": float(residual[index, 0]),
                "residual_dy_px": float(residual[index, 1]),
                "structural_change": float(structural[index]),
            }
        )
    return {**features, **diagnostics}, traces
