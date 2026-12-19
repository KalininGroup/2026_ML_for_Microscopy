"""Reproducible, non-destructive preprocessing experiments for Phase 2.

All functions return new floating-point arrays and never mutate the source image.
They are exploratory transforms, not a claim that one method is appropriate for
every microscopy channel or scientific question.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from skimage.restoration import denoise_nl_means


def _validate_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional image, received shape {array.shape}")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("Image must have a numeric dtype")
    if not np.isfinite(array).all():
        raise ValueError("Image contains NaN or infinite values")
    return array


def min_max_normalize(image: np.ndarray) -> np.ndarray:
    """Return a new ``float32`` image in [0, 1]; constant images become zero."""
    array = _validate_image(image).astype(np.float32, copy=False)
    low, high = float(array.min()), float(array.max())
    if high == low:
        return np.zeros_like(array, dtype=np.float32)
    return (array - low) / (high - low)


def percentile_normalize(image: np.ndarray, low: float = 1, high: float = 99) -> np.ndarray:
    """Clip to finite percentile limits and rescale to [0, 1].

    This intentionally changes displayed/derived contrast and should not replace
    raw data for quantitative analysis.
    """
    if not 0 <= low < high <= 100:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100")
    array = _validate_image(image).astype(np.float32, copy=False)
    lower, upper = np.percentile(array, [low, high])
    if upper == lower:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - lower) / (upper - lower), 0, 1).astype(np.float32)


def z_score_normalize(image: np.ndarray) -> np.ndarray:
    """Return zero-mean, unit-standard-deviation values; constants become zero."""
    array = _validate_image(image).astype(np.float32, copy=False)
    mean, std = float(array.mean()), float(array.std())
    if std == 0:
        return np.zeros_like(array, dtype=np.float32)
    return (array - mean) / std


def gaussian_denoise(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply a Gaussian filter to a copy of an image."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return gaussian_filter(_validate_image(image).astype(np.float32), sigma=sigma).astype(np.float32)


def median_denoise(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Apply an odd-sized median filter to a copy of an image."""
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    return median_filter(_validate_image(image).astype(np.float32), size=size).astype(np.float32)


def non_local_means_denoise(
    image: np.ndarray,
    patch_size: int = 5,
    patch_distance: int = 6,
    h_factor: float = 0.8,
) -> np.ndarray:
    """Apply deterministic non-local means on a min-max scaled copy.

    The return value is on [0, 1], so it must not be compared numerically with
    raw intensity values. Parameters are returned by :func:`processing_parameters`
    for recording in manifests.
    """
    if patch_size < 1 or patch_distance < 1 or h_factor <= 0:
        raise ValueError("patch_size, patch_distance, and h_factor must be positive")
    scaled = min_max_normalize(image)
    residual = scaled - gaussian_filter(scaled, sigma=1.0)
    sigma = float(np.median(np.abs(residual - np.median(residual))) / 0.67448975)
    h = max(h_factor * sigma, np.finfo(np.float32).eps)
    return denoise_nl_means(
        scaled, h=h, sigma=sigma, patch_size=patch_size,
        patch_distance=patch_distance, fast_mode=True, channel_axis=None,
    ).astype(np.float32)


def image_statistics(image: np.ndarray) -> dict[str, float | int]:
    """Calculate raw-intensity summary statistics for a finite 2D image."""
    array = _validate_image(image)
    values = array.ravel()
    percentiles = np.percentile(values, [1, 5, 25, 75, 95, 99])
    minimum, maximum = float(values.min()), float(values.max())
    if np.issubdtype(array.dtype, np.integer):
        dtype_info = np.iinfo(array.dtype)
        lower, upper = dtype_info.min, dtype_info.max
    else:
        lower, upper = minimum, maximum
    return {
        "minimum": minimum,
        "maximum": maximum,
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "p1": float(percentiles[0]), "p5": float(percentiles[1]),
        "p25": float(percentiles[2]), "p75": float(percentiles[3]),
        "p95": float(percentiles[4]), "p99": float(percentiles[5]),
        "interquartile_range": float(percentiles[3] - percentiles[2]),
        "dynamic_range": maximum - minimum,
        "unique_intensity_levels": int(np.unique(values).size),
        "low_endpoint_fraction": float(np.mean(values == lower)),
        "high_endpoint_fraction": float(np.mean(values == upper)),
    }


def quality_indicators(image: np.ndarray, border_width: int = 8, block_size: int = 32) -> dict[str, float]:
    """Compute descriptive contrast/noise/scan-line/edge screening indicators.

    These are deliberately not artifact labels. Their interpretation requires
    acquisition context and inspection of the original image.
    """
    array = _validate_image(image).astype(np.float32)
    if border_width < 1 or min(array.shape) <= 2 * border_width:
        raise ValueError("border_width is incompatible with image dimensions")
    stats = image_statistics(array)
    residual = array - gaussian_filter(array, sigma=1.0)
    mad_noise = float(np.median(np.abs(residual - np.median(residual))) / 0.67448975)
    row_means, column_means = array.mean(axis=1), array.mean(axis=0)
    interior = array[border_width:-border_width, border_width:-border_width]
    border_mask = np.ones(array.shape, dtype=bool)
    border_mask[border_width:-border_width, border_width:-border_width] = False
    block_means = [
        array[row:row + block_size, col:col + block_size].mean()
        for row in range(0, array.shape[0], block_size)
        for col in range(0, array.shape[1], block_size)
    ]
    return {
        "robust_contrast_p99_p1": float(stats["p99"] - stats["p1"]),
        "rms_contrast": float(array.std() / abs(array.mean())) if array.mean() else np.nan,
        "estimated_high_frequency_noise_mad": mad_noise,
        "row_mean_variation": float(row_means.std()),
        "column_mean_variation": float(column_means.std()),
        "edge_minus_interior_mean": float(array[border_mask].mean() - interior.mean()),
        "block_mean_std": float(np.std(block_means)),
    }


def processing_parameters(method: str) -> dict[str, Any]:
    """Return the fixed parameters used by a named Phase 2 experiment."""
    parameters = {
        "min_max": {},
        "percentile": {"low": 1, "high": 99},
        "z_score": {},
        "gaussian": {"sigma": 1.0},
        "median": {"size": 3},
        "non_local_means": {"patch_size": 5, "patch_distance": 6, "h_factor": 0.8},
    }
    if method not in parameters:
        raise ValueError(f"Unknown processing method: {method}")
    return parameters[method].copy()
