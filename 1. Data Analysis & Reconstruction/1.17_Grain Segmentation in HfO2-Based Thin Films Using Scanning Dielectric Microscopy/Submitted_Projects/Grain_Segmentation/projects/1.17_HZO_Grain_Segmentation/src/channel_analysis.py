"""Exploratory channel correspondence and complementarity measurements."""

from __future__ import annotations

from itertools import combinations
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import sobel
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity
from skimage.registration import phase_cross_correlation

from .preprocessing import min_max_normalize


def _paired_arrays(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("Both channel arrays must be two-dimensional")
    if first.shape != second.shape:
        raise ValueError(f"Channel shapes differ: {first.shape} and {second.shape}")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Channel arrays must be finite")
    return first.astype(np.float32), second.astype(np.float32)


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) == 0 or np.std(second) == 0:
        return float("nan")
    return float(np.corrcoef(first.ravel(), second.ravel())[0, 1])


def pairwise_channel_metrics(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Measure descriptive cross-channel similarity without transforming images.

    SSIM and phase-correlation shift are computed after independent min-max
    scaling. Across different physical modalities they indicate pattern
    similarity only and are not proof of registration or shared physics.
    """
    first, second = _paired_arrays(first, second)
    first_scaled, second_scaled = min_max_normalize(first), min_max_normalize(second)
    smallest_dimension = min(first.shape)
    if smallest_dimension < 3:
        raise ValueError("Images must be at least 3x3 for structural similarity")
    ssim_window = min(7, smallest_dimension if smallest_dimension % 2 else smallest_dimension - 1)
    edge_first = np.hypot(sobel(first_scaled, axis=0), sobel(first_scaled, axis=1))
    edge_second = np.hypot(sobel(second_scaled, axis=0), sobel(second_scaled, axis=1))
    shift, error, _ = phase_cross_correlation(first_scaled, second_scaled, upsample_factor=10)
    spearman = spearmanr(first.ravel(), second.ravel()).statistic
    return {
        "pearson_correlation": _correlation(first, second),
        "spearman_correlation": float(spearman),
        "edge_correlation": _correlation(edge_first, edge_second),
        "ssim_independent_minmax": float(structural_similarity(first_scaled, second_scaled, data_range=1.0, win_size=ssim_window)),
        "estimated_shift_row_pixels": float(shift[0]),
        "estimated_shift_column_pixels": float(shift[1]),
        "phase_correlation_error": float(error),
    }


def channel_correlation_matrix(images: dict[str, np.ndarray], channels: Iterable[str]) -> pd.DataFrame:
    """Create a raw Pearson correlation matrix for named, shape-compatible channels."""
    channels = list(channels)
    missing = [channel for channel in channels if channel not in images]
    if missing:
        raise KeyError(f"Missing channel images: {missing}")
    matrix = np.eye(len(channels), dtype=float)
    for row, column in combinations(range(len(channels)), 2):
        value = _correlation(*_paired_arrays(images[channels[row]], images[channels[column]]))
        matrix[row, column] = matrix[column, row] = value
    return pd.DataFrame(matrix, index=channels, columns=channels)


def analyze_channel_group(images: dict[str, np.ndarray], channels: Iterable[str]) -> pd.DataFrame:
    """Return one row per channel pair for a material-position image group."""
    channels = list(channels)
    rows = []
    for first, second in combinations(channels, 2):
        metrics = pairwise_channel_metrics(images[first], images[second])
        rows.append({"channel_a": first, "channel_b": second, **metrics})
    return pd.DataFrame(rows)
