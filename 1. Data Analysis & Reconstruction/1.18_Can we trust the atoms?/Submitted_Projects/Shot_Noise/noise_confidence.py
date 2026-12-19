"""Noise-aware confidence for atom-column detections.

Physics: STEM/TEM images are shot-noise limited, so pixel variance grows with
intensity. We fit a Poisson-Gaussian noise model var(mu) = a*mu + b from the
image itself, then test each detected column with a matched filter: is the
PSF-weighted intensity at that spot significantly above the local background,
given the noise expected at that intensity? The image confidence is the
estimated fraction of detections that pass this test (an estimated precision).

Nothing here uses ground truth. Detections come from the unchanged starter.
"""

import numpy as np
from scipy.ndimage import convolve, gaussian_filter, percentile_filter
from scipy.spatial import cKDTree

# Immerkaer (1996) noise operator: zero response to planes, var = 36 sigma^2
# for white noise.
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=float)


def fit_noise_model(image, n_bins=20, smooth=1.5):
    """Fit var(mu) = a*mu + b from local mean and robust local noise.

    Returns (a, b). For pure Poisson counts scaled by 1/dose, a = 1/dose, b = 0.
    """
    image = np.asarray(image, float)
    e = convolve(image, _IMMERKAER, mode="reflect") / 6.0
    mu = gaussian_filter(image, smooth)
    # Drop the border and pixels with large curvature of the smoothed signal
    # (atom peaks), where the operator also responds to structure.
    curvature = np.abs(convolve(mu, _IMMERKAER, mode="reflect")) / 6.0
    keep = np.zeros_like(image, bool)
    keep[2:-2, 2:-2] = True
    keep &= curvature <= np.percentile(curvature[keep], 75)
    mu_k, e_k = mu[keep], e[keep]
    edges = np.unique(np.quantile(mu_k, np.linspace(0, 1, n_bins + 1)))
    centers, variances, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (mu_k >= lo) & (mu_k <= hi)
        if sel.sum() < 30:
            continue
        sigma = 1.4826 * np.median(np.abs(e_k[sel] - np.median(e_k[sel])))
        centers.append(mu_k[sel].mean())
        variances.append(sigma**2)
        counts.append(sel.sum())
    centers, variances, w = map(np.asarray, (centers, variances, counts))
    if len(centers) < 2:
        return 0.0, float(np.var(e))
    A = np.column_stack([centers, np.ones_like(centers)])
    sw = np.sqrt(w)
    (a, b), *_ = np.linalg.lstsq(A * sw[:, None], variances * sw, rcond=None)
    if a < 0:  # fall back to constant noise
        a, b = 0.0, float(np.average(variances, weights=w))
    if b < 0:  # fall back to pure Poisson through the origin
        a, b = float(np.sum(w * centers * variances) / np.sum(w * centers**2)), 0.0
    return float(a), float(b)


def _psf_weights(psf_sigma, half):
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1]
    w = np.exp(-(xx**2 + yy**2) / (2 * psf_sigma**2))
    return w / w.sum()


def detection_snr(image, xy, model, psf_sigma=2.0, bg_size=15, bg_percentile=10):
    """Matched-filter z-score of each detection against local background."""
    image = np.asarray(image, float)
    a, b = model
    half = int(np.ceil(2 * psf_sigma))
    w = _psf_weights(psf_sigma, half)
    padded = np.pad(image, half, mode="reflect")
    mu = gaussian_filter(image, psf_sigma)
    mu_pad = np.pad(mu, half, mode="reflect")
    # Background from a low percentile of the smoothed image: smoothing first
    # keeps the percentile from being dragged down by noise.
    background = percentile_filter(mu, bg_percentile, size=bg_size, mode="reflect")
    z = np.empty(len(xy))
    for k, (x, y) in enumerate(np.asarray(xy, float).reshape(-1, 2)):
        r, c = int(round(y)), int(round(x))
        r = min(max(r, 0), image.shape[0] - 1)
        c = min(max(c, 0), image.shape[1] - 1)
        patch = padded[r : r + 2 * half + 1, c : c + 2 * half + 1]
        mpatch = mu_pad[r : r + 2 * half + 1, c : c + 2 * half + 1]
        peak = float((w * patch).sum())
        var_peak = float((w**2 * np.maximum(a * mpatch + b, 1e-12)).sum())
        z[k] = (peak - background[r, c]) / np.sqrt(var_peak)
    return z


def spacing_outliers(xy, frac=0.6):
    """Fraction of detections closer than frac * median nearest-neighbour."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    if len(xy) < 3:
        return np.zeros(len(xy), bool)
    nn = cKDTree(xy).query(xy, 2)[0][:, 1]
    return nn < frac * np.median(nn)


def image_features(image, xy, psf_sigma=2.0):
    model = fit_noise_model(image)
    z = detection_snr(image, xy, model, psf_sigma)
    crowded = spacing_outliers(xy)
    return model, z, crowded
