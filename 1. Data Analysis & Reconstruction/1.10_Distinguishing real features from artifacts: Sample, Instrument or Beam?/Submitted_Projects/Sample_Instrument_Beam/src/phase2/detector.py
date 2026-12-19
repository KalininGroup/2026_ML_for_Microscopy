"""Detector-coordinate persistence diagnostics for hot pixels and columns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .registration import RegisteredSeries


def robust_z(values: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    median = np.median(values, axis=axis, keepdims=True)
    mad = np.median(np.abs(values - median), axis=axis, keepdims=True)
    z = (values - median) / np.maximum(1.4826 * mad, 0.25)
    if not keepdims and axis is not None:
        return z
    return z


def local_positive_z(stabilized: np.ndarray) -> np.ndarray:
    """Spatial outlier score after removing 3x3 specimen structure."""
    local = median_filter(stabilized, size=(1, 3, 3), mode="reflect")
    residual = stabilized - local
    z = np.empty_like(residual)
    for i, frame in enumerate(residual):
        med = np.median(frame)
        scale = max(1.4826 * np.median(np.abs(frame - med)), 0.25)
        z[i] = (frame - med) / scale
    return z


def column_z(stabilized: np.ndarray) -> np.ndarray:
    """Robust column score after subtracting horizontally smooth structure."""
    profiles = stabilized.mean(axis=1)
    background = median_filter(profiles, size=(1, 5), mode="reflect")
    # Anscombe noise has approximately unit variance; averaging H rows gives
    # standard error 1/sqrt(H). This retains gain-column amplitude rather than
    # rescaling it away with a frame-specific MAD.
    return (profiles - background) * np.sqrt(stabilized.shape[1])


def column_coherence(stabilized: np.ndarray) -> np.ndarray:
    """Fraction of a column residual explained by a common signed response."""
    residual = stabilized - median_filter(stabilized, size=(1, 1, 5), mode="reflect")
    numerator = np.abs(residual.mean(axis=1))
    denominator = np.sqrt(np.mean(residual**2, axis=1)) + 1e-9
    return numerator / denominator


@dataclass
class DetectorPersistence:
    hot_count_detector: int
    hot_count_specimen: int
    hot_score_detector: float
    hot_score_specimen: float
    hot_excess_log: float
    persistent_hot_mask_detector: np.ndarray
    persistent_hot_mask_specimen: np.ndarray
    hot_persistence_detector: np.ndarray
    hot_persistence_specimen: np.ndarray
    column_count_detector: int
    column_count_specimen: int
    column_score_detector: float
    column_score_specimen: float
    persistent_columns_detector: np.ndarray
    persistent_columns_specimen: np.ndarray
    motion_weight: float


def _persistence(z: np.ndarray, threshold: float, valid: np.ndarray | None = None) -> np.ndarray:
    hits = z > threshold
    if valid is None:
        return hits.mean(axis=0)
    valid_count = valid.sum(axis=0)
    return (hits & valid).sum(axis=0) / np.maximum(valid_count, 1)


def _max_run_fraction(hits: np.ndarray) -> np.ndarray:
    """Longest same-location consecutive run, as a fraction of frame count."""
    run = np.zeros(hits.shape[1:], dtype=int)
    best = np.zeros_like(run)
    for frame in hits:
        run = np.where(frame, run + 1, 0)
        best = np.maximum(best, run)
    return best / hits.shape[0]


def analyze_detector_persistence(
    registered: RegisteredSeries,
    hot_threshold_z: float = 6.0,
    column_threshold_z: float = 8.0,
    persistence_fraction: float = 0.4,
) -> DetectorPersistence:
    detector_z = local_positive_z(registered.stabilized)
    specimen_z = local_positive_z(registered.aligned_stabilized)
    detector_persistence = _max_run_fraction(detector_z > hot_threshold_z)
    specimen_persistence = _max_run_fraction(
        (specimen_z > hot_threshold_z) & registered.valid_masks
    )
    detector_mask = detector_persistence >= persistence_fraction
    specimen_mask = specimen_persistence >= persistence_fraction
    detector_strength = np.max(detector_z, axis=0)
    specimen_strength = np.max(specimen_z, axis=0)
    detector_mask &= detector_strength > 1.25 * np.maximum(specimen_strength, hot_threshold_z)
    specimen_mask &= specimen_strength > 1.25 * np.maximum(detector_strength, hot_threshold_z)
    hot_score_detector = float(np.clip(detector_strength[detector_mask], 0, 30).sum())
    hot_score_specimen = float(np.clip(specimen_strength[specimen_mask], 0, 30).sum())

    det_col_z = column_z(registered.stabilized)
    spec_col_z = column_z(registered.aligned_stabilized)
    det_col_coherence = column_coherence(registered.stabilized)
    spec_col_coherence = column_coherence(registered.aligned_stabilized)
    det_positive = (det_col_z > column_threshold_z) & (det_col_coherence > 0.55)
    det_negative = (det_col_z < -column_threshold_z) & (det_col_coherence > 0.55)
    spec_col_valid = registered.valid_masks.mean(axis=1) > 0.8
    spec_positive = (
        (spec_col_z > column_threshold_z)
        & (spec_col_coherence > 0.55)
        & spec_col_valid
    )
    spec_negative = (
        (spec_col_z < -column_threshold_z)
        & (spec_col_coherence > 0.55)
        & spec_col_valid
    )
    det_col_persistence = np.maximum(
        _max_run_fraction(det_positive),
        _max_run_fraction(det_negative),
    )
    spec_col_persistence = np.maximum(
        _max_run_fraction(spec_positive),
        _max_run_fraction(spec_negative),
    )
    det_cols = det_col_persistence >= persistence_fraction
    spec_cols = spec_col_persistence >= persistence_fraction
    det_col_strength = np.max(np.abs(det_col_z), axis=0)
    spec_col_strength = np.max(np.abs(spec_col_z), axis=0)
    det_cols &= det_col_strength > np.maximum(20.0, 1.5 * spec_col_strength)
    spec_cols &= spec_col_strength > np.maximum(20.0, 1.5 * det_col_strength)

    stage_path_px = float(np.linalg.norm(np.diff(registered.expected_shifts_px, axis=0), axis=1).sum())
    motion_weight = float(np.clip(stage_path_px / 2.0, 0.15, 1.0))
    hot_excess_log = motion_weight * (
        np.log1p(hot_score_detector) - np.log1p(hot_score_specimen)
    )
    return DetectorPersistence(
        hot_count_detector=int(detector_mask.sum()),
        hot_count_specimen=int(specimen_mask.sum()),
        hot_score_detector=hot_score_detector,
        hot_score_specimen=hot_score_specimen,
        hot_excess_log=float(hot_excess_log),
        persistent_hot_mask_detector=detector_mask,
        persistent_hot_mask_specimen=specimen_mask,
        hot_persistence_detector=detector_persistence,
        hot_persistence_specimen=specimen_persistence,
        column_count_detector=int(det_cols.sum()),
        column_count_specimen=int(spec_cols.sum()),
        column_score_detector=float(det_col_strength[det_cols].max()) if det_cols.any() else 0.0,
        column_score_specimen=float(spec_col_strength[spec_cols].max()) if spec_cols.any() else 0.0,
        persistent_columns_detector=det_cols,
        persistent_columns_specimen=spec_cols,
        motion_weight=motion_weight,
    )
