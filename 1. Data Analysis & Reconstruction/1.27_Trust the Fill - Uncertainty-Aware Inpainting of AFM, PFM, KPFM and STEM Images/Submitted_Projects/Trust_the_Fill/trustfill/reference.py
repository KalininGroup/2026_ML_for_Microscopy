"""Deterministic fills using the visible measurements of one image."""

import numpy as np

from .api import Input, Prediction


def _interpolate_rows(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Interpolate along rows, extending the closest value past either end."""
    coordinates = np.arange(image.shape[1])
    filled = np.where(mask, np.nan, image).astype(np.float64, copy=False)
    for row_index in np.flatnonzero(mask.any(axis=1) & ~mask.all(axis=1)):
        missing = mask[row_index]
        known = ~missing
        row = filled[row_index]
        row[missing] = np.interp(coordinates[missing], coordinates[known], row[known])
    return filled


def _visible_median(x: Input) -> float:
    visible = x.image[~x.mask].astype(np.float64, copy=False)
    if not visible.size:
        raise ValueError("reference interpolation requires visible measurements")
    return float(np.median(visible))


def median(x: Input) -> Prediction:
    """Fill every gap with the median of visible values."""
    return Prediction(mean=np.where(x.mask, _visible_median(x), x.image))


def axes(x: Input) -> Prediction:
    """Average supported axes, with median fallback and a median fill at cutoff."""
    if x.mask_kind == "cutoff":
        return median(x)
    filled = _interpolate_rows(x.image, x.mask)
    vertical = _interpolate_rows(x.image.T, x.mask.T).T
    has_row = ~x.mask.all(axis=1)[:, None]
    has_col = ~x.mask.all(axis=0)[None, :]
    both = x.mask & has_row & has_col
    filled[both] = (filled[both] + vertical[both]) / 2
    only_col = ~has_row & has_col
    filled[only_col] = vertical[only_col]
    unsupported = ~has_row & ~has_col
    if unsupported.any():
        filled[unsupported] = _visible_median(x)
    return Prediction(mean=filled)
