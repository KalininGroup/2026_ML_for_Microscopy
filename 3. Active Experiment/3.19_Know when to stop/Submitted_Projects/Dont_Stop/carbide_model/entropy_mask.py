"""Minimum normalized histogram entropy of a 2D probability mask for a pixel coverage percentage."""

from __future__ import annotations

import warnings

import numpy as np

DEFAULT_BINS = 256
DEFAULT_VALUE_RANGE = (0.0, 1.0)


def entropy_mask(
    image,
    coverage,
    bins=DEFAULT_BINS,
    value_range=DEFAULT_VALUE_RANGE,
    *,
    clip_outside=True,
    return_details=False,
):
    """Estimate the minimum normalized histogram entropy at a given pixel coverage.

    The histogram is built on the full 2D image using fixed bins over ``value_range``.
    Then the best ``coverage`` percent of pixels is selected to minimize the entropy
    of the selected histogram, by filling the most populated bins first.

    Parameters
    ----------
    image : array_like
        2D float probability image, typically with values in [0, 1].
    coverage : float
        Percentage of pixels to select, in (0, 100].
    bins : int, default 256
        Number of histogram bins.
    value_range : tuple[float, float] or None, default (0.0, 1.0)
        Histogram range. If None, uses the data minimum and maximum.
    clip_outside : bool, default True
        Whether values outside ``value_range`` are clipped (True) or dropped (False).
    return_details : bool, default False
        Return a dictionary of results and diagnostics instead of only the entropy.

    Returns
    -------
    float or dict
        Normalized Shannon entropy in [0, 1] (0 = one occupied bin, 1 = uniform over
        all bins), or a details dictionary when ``return_details=True``.
    """
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D image, got shape {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"Expected a numeric 2D image, got dtype {arr.dtype}.")

    cov = float(coverage)
    if not 0.0 < cov <= 100.0:
        raise ValueError(f"coverage must be a percentage in (0, 100], got {coverage}.")

    if isinstance(bins, bool) or int(bins) != bins or int(bins) < 1:
        raise ValueError(f"bins must be a positive integer, got {bins}.")
    n_bins = int(bins)

    values = arr.astype(np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("No finite pixel values in the image.")

    if value_range is None:
        lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            lo, hi = lo - 0.5, hi + 0.5
    else:
        lo, hi = map(float, value_range)
        if hi <= lo:
            raise ValueError(f"Invalid value_range={value_range}.")
        outside = (values < lo) | (values > hi)
        if outside.any():
            fraction = float(outside.mean())
            warnings.warn(
                f"{fraction:.2%} of values are outside [{lo}, {hi}]; "
                + ("clipping them into range." if clip_outside else "dropping them."),
                stacklevel=2,
            )
            values = np.clip(values, lo, hi) if clip_outside else values[~outside]
            if values.size == 0:
                raise ValueError("All values were outside value_range.")

    counts, edges = np.histogram(values, bins=n_bins, range=(lo, hi))
    counts = counts.astype(np.int64)
    total = int(counts.sum())
    if total == 0:
        raise ValueError("Histogram is empty.")

    k = int(round((cov / 100.0) * total))
    k = max(1, min(k, total))

    selected = np.zeros_like(counts)
    remaining = k
    for idx in np.argsort(counts)[::-1]:
        if remaining <= 0:
            break
        take = min(int(counts[idx]), remaining)
        if take <= 0:
            break
        selected[idx] = take
        remaining -= take

    probabilities = selected[selected > 0].astype(np.float64) / k
    entropy_nats = float(-(probabilities * np.log(probabilities)).sum())
    entropy_bits = float(entropy_nats / np.log(2.0))
    max_entropy_nats = float(np.log(n_bins)) if n_bins > 1 else 0.0
    entropy_normalized = (
        float(min(1.0, max(0.0, entropy_nats / max_entropy_nats)))
        if max_entropy_nats > 0
        else 0.0
    )

    details = {
        "entropy": entropy_normalized,
        "entropy_normalized": entropy_normalized,
        "entropy_bits": entropy_bits,
        "entropy_nats": entropy_nats,
        "coverage_percent": cov,
        "coverage_fraction": cov / 100.0,
        "n_pixels": total,
        "n_selected": int(k),
        "n_selected_bins": int((selected > 0).sum()),
        "bins": n_bins,
        "value_range": (lo, hi),
        "bin_edges": edges,
        "full_histogram_counts": counts,
        "selected_counts": selected,
    }
    return details if return_details else entropy_normalized
