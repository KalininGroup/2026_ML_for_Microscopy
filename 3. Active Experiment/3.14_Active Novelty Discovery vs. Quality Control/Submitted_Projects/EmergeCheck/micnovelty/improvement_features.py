"""Opt-in features derived solely from the current measured waveform."""

import numpy as np

from .signals import DRIFT_NAMES, QUALITY_NAMES


QC_WIDTHS = {"voltage": 2, "closure": 1, "cycle_residual": 1}


def quality_width(drift, variant):
    base = len(QUALITY_NAMES) + (len(DRIFT_NAMES) if drift else 0)
    return base if variant is None else base + QC_WIDTHS[variant] + 1


def _closure(geometry, bias, forward, reverse):
    endpoints = np.array([(geometry.voltage[start], geometry.voltage[end])
                          for _, _, _, _, start, end in geometry.cycles])
    bounds = bias[:, [0, -1]]
    distance = np.max(np.abs(endpoints[:, :, None] - bounds[:, None, :]), axis=1)
    side = distance.argmin(axis=1)
    increments = np.abs(np.diff(geometry.voltage))
    step = np.median(increments[increments > 0])
    available = distance[np.arange(len(side)), side] <= step * 1.01
    if not np.any(available):
        return None
    gap = np.abs(forward[:, [0, -1]] - reverse[:, [0, -1]])
    return [np.max(gap[np.arange(len(side)), side][available])]


def _qc(geometry, bias, forward, reverse, variant):
    if variant == "voltage":
        slopes = np.diff(np.stack((forward, reverse)), axis=-1) / np.diff(bias)
        curvature = np.diff(slopes, axis=-1) / ((bias[:, 2:] - bias[:, :-2]) / 2)
        return [np.quantile(np.abs(curvature), .90), np.max(np.abs(slopes))]
    if variant == "closure":
        return _closure(geometry, bias, forward, reverse)
    if len(forward) < 2:
        return None
    branches = np.stack((forward, reverse))
    return [np.quantile(np.abs(branches - np.median(branches, axis=1, keepdims=True)), .95)]


def _crossing(branch, midpoint, bias):
    offset = branch - midpoint[:, None]
    left, right = offset[:, :-1], offset[:, 1:]
    crossing = ((left < 0) & (right >= 0)) | ((left > 0) & (right <= 0))
    idx = crossing.argmax(axis=1)
    rows = np.arange(len(idx))
    a, b = left[rows, idx], right[rows, idx]
    weight = np.divide(-a, b - a, out=np.zeros_like(a), where=b != a)
    position = bias[rows, idx] + weight * (bias[rows, idx + 1] - bias[rows, idx])
    return np.where(crossing.sum(axis=1) == 1, position, np.nan)


def switching_center(bias, forward, reverse):
    """Absolute normalized center, undefined when branch crossings are ambiguous."""
    lo, hi = np.quantile(np.c_[forward, reverse], [.05, .95], axis=1)
    midpoint = (lo + hi) / 2
    center = (_crossing(forward, midpoint, bias) + _crossing(reverse, midpoint, bias)) / 2
    left, right = bias[:, 0], bias[:, -1]
    normalized = (2 * center - left - right) / (right - left)
    good = np.isfinite(normalized)
    return float(abs(np.median(normalized[good]))) if np.mean(good) >= .75 else np.nan


def observation_features(geometry, response, *, drift=False, variant=None, center=False, amplitude_free=False):
    base = geometry.features(response, drift=drift)
    if base is not None and amplitude_free:
        # log_span is the only quality descriptor that carries absolute signal scale.
        base[0] = 0.0
    if base is None or (variant is None and not center):
        return base
    y = np.asarray(response, dtype=float)
    lo, hi = np.quantile(y, [.05, .95])
    span = max(float(hi - lo), np.finfo(float).eps)
    bias = geometry.interpolate(geometry.voltage, geometry.up)
    forward = (geometry.interpolate(y, geometry.up) - lo) / span
    reverse = (geometry.interpolate(y, geometry.down) - lo) / span
    if variant is not None:
        extra = _qc(geometry, bias, forward, reverse, variant)
        available = extra is not None and np.all(np.isfinite(extra))
        cut = quality_width(drift, None)
        base = np.r_[base[:cut], available, extra if available else np.zeros(QC_WIDTHS[variant]), base[cut:]]
    return np.r_[base, switching_center(bias, forward, reverse)] if center else base
