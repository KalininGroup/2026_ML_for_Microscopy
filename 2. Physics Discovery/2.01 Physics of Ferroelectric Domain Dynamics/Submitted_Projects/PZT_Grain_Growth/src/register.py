"""Drift correction from topography only (phase and amplitude change on switching)."""
import numpy as np
from scipy.ndimage import gaussian_filter, shift
from skimage.registration import phase_cross_correlation


def bandpass(img):
    return gaussian_filter(img, 1) - gaussian_filter(img, 12)


def _offset(a, b):
    """Shift (y, x) in pixels that moves b onto a."""
    return phase_cross_correlation(a, b, upsample_factor=20, normalization=None)[0]


def drift_shifts(height, gap=5):
    """Return (shifts, check): shift per frame onto frame 0, and the largest
    disagreement (pixels) between chained one-frame steps and direct gap-frame steps."""
    h = [bandpass(x * 1e9) for x in height]
    shifts = np.vstack([[0.0, 0.0], np.cumsum([_offset(a, b) for a, b in zip(h[:-1], h[1:])], 0)])
    direct = np.array([_offset(h[i], h[i + gap]) for i in range(len(h) - gap)])
    return shifts, np.abs(direct - (shifts[gap:] - shifts[:-gap]))


def align(stack, shifts):
    """Apply the shifts with linear interpolation; pixels outside a frame become NaN."""
    return np.stack([shift(x.astype(float), s, order=1, cval=np.nan)
                     for x, s in zip(stack, shifts)])


def common_window(shifts):
    """Slices of the area covered by every frame, as (rows, columns)."""
    out = []
    for s in shifts.T:
        lo, hi = int(np.ceil(max(s.max(), 0))), int(np.ceil(max(-s.min(), 0)))
        out.append(slice(lo + 1, -(hi + 1)))
    return tuple(out)
