"""Inspection only, independent of labels and fitted ranking scores.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter


def smaller_maxima(image):
    """Return a boolean grid of above-threshold 3x3 peaks suppressed by the 9x9 window.

    Match the raw starter normalization and reflect boundaries. Require positive
    local 3x3 prominence. Each qualifying grid site is shown, so a plateau may
    appear as several sites. No centroiding, tie breaking, confidence or scoring.
    """
    raw = np.asarray(image, dtype=float)
    if raw.ndim != 2 or not raw.size or not np.isfinite(raw).all():
        raise ValueError("Expected a finite nonempty 2D intensity image")
    lo, hi = np.percentile(raw, [1, 99])
    scaled = (raw - lo) / max(hi - lo, 1e-12)
    high = maximum_filter(scaled, size=3, mode="reflect")
    low = minimum_filter(scaled, size=3, mode="reflect")
    other = maximum_filter(scaled, size=9, mode="reflect")
    return (scaled == high) & (scaled > .25) & (scaled - low > 1e-8) & (scaled < other)

