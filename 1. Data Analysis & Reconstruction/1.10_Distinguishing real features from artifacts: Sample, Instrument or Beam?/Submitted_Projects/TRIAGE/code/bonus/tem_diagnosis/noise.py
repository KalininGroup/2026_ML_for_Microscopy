"""Module 2: noise model and normalization.

[adapted] cisTEM estimates the background noise spectrum (lowest-variance areas) and whitens by it. Our frames are
electron counts, so the noise is Poisson and white: the Anscombe transform makes it Gaussian with variance 1, and
we *measure* the remaining variance (the "noise gain" g) instead of assuming it. g = 1 means pure Poisson.
"""
import numpy as np
from scipy.ndimage import median_filter

SATURATED = 65535


def anscombe(x):
    """Variance-stabilizing transform: Poisson counts -> approximately unit-variance Gaussian (counts >~ 20)."""
    return 2.0 * np.sqrt(np.maximum(x, 0) + 0.375)


def declip(frame):
    """[adapted from cisTEM's 'minimum shift' safeguard] Single-pixel outliers (hot or saturated pixels) are pulled
    to their 3x3 neighbourhood before alignment, so a detector defect cannot pin the alignment. Returns the cleaned
    frame and the mask of replaced pixels. The original frame is untouched."""
    m = median_filter(frame, 3)
    hi = 2.5 * m + 5 * np.sqrt(m + 1)
    mask = (frame > hi) | (frame >= SATURATED)
    out = np.where(mask, m, frame)
    return out, mask


def cosine_mask(shape, edge):
    """[cisTEM] soft rectangular mask with a cosine fall-off of width `edge` px (cisTEM uses cosine-edged masks to
    avoid sharp edges in Fourier space)."""
    def ramp(n):
        x = np.arange(n, dtype=np.float64)
        d = np.minimum(x, n - 1 - x)
        return np.where(d >= edge, 1.0, 0.5 - 0.5 * np.cos(np.pi * np.clip(d, 0, edge) / edge))
    return np.outer(ramp(shape[0]), ramp(shape[1]))


def power2d(a, w):
    """Power spectrum normalized so that white noise of per-pixel variance s² has E[P] = s² at every frequency."""
    f = np.fft.fft2((a - (a * w).sum() / w.sum()) * w)
    return np.abs(f) ** 2 / (w ** 2).sum()


def freq_radius(shape):
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.fftfreq(shape[1])[None, :]
    return np.hypot(kx, ky)  # cycles per pixel


def noise_floor(a, w):
    """Per-pixel noise variance from the Fourier 'corners' (|k| > 0.5 cycles/px, beyond the inscribed circle),
    where little specimen signal survives. Median/ln2 because |F|² of Gaussian noise is exponential; the median
    also ignores Bragg spots that land there."""
    p = power2d(a, w)
    corner = freq_radius(a.shape) > 0.5
    return float(np.median(p[corner]) / np.log(2))
