"""Interpretable patch features.

Every content feature is a deterministic function of one 20x20 patch and nothing
else: no pixels outside the patch, no fitted constants, no labels. The library was
fixed on 2026-12-15 (plan v0.2, section 5.3) before any model was fitted with it.

The names ``ridge_dark`` and ``stripe_peak`` are kept for continuity with the result
files; what they measure is stated in DESCRIPTIONS and shown on synthetic images in
``scripts/run_feature_probe.py`` (review round 2, R2-03). Only description strings
changed on 2026-12-15 after review round 2; no feature value changed.

Families
--------
intensity : mean
contrast  : std, mad, entropy, dark_tail, bright_tail
edges     : grad_mean, lap_var, ridge_dark
texture   : stripe_peak, coherence
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

CONTENT_FAMILIES = {
    "intensity": ("mean",),
    "contrast": ("std", "mad", "entropy", "dark_tail", "bright_tail"),
    "edges": ("grad_mean", "lap_var", "ridge_dark"),
    "texture": ("stripe_peak", "coherence"),
}
CONTENT_FEATURES = tuple(f for fam in CONTENT_FAMILIES.values() for f in fam)

DESCRIPTIONS = {
    "mean": "mean intensity (overall brightness)",
    "std": "standard deviation of intensity (global contrast)",
    "mad": "median absolute deviation (contrast of the bulk of the patch, ignores thin features)",
    "entropy": "Shannon entropy of a 16-bin intensity histogram on [0, 1]",
    "dark_tail": "median minus 5th percentile (how far the darkest pixels fall below the bulk)",
    "bright_tail": "95th percentile minus median (how far the brightest pixels rise above the bulk)",
    "grad_mean": "mean Sobel gradient magnitude (amount of edges)",
    "lap_var": "variance of the Laplacian (fine-scale structure)",
    "ridge_dark": "95th percentile of the positive larger Hessian eigenvalue of the mean-centred patch at "
                  "sigma = 1 px: a positive-curvature (valley) proxy. Raised by dense stripes, step edges and "
                  "thin dark lines, and to a lesser degree by the flanks of bright lines. Not a detector of "
                  "dark lines or of domain walls",
    "stripe_peak": "share of non-DC spectral power in the 3x3 neighbourhood of the dominant frequency and its "
                   "mirror image: spectral concentration. Near 1 for a sinusoidal stripe pattern, but also high "
                   "for a single line or a step edge. Not a detector of periodicity",
    "coherence": "structure-tensor coherence (one dominant orientation)",
}

_SIGMA_RIDGE = 1.0
_ENTROPY_BINS = 16
_EPS = 1e-12
# Kernels carry a leading length-1 axis so that filters never mix neighbouring patches.
_LAPLACE = np.array([[[0, 1, 0], [1, -4, 1], [0, 1, 0]]], dtype=float)
_SOBEL_X = np.array([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=float) / 8.0
_SOBEL_Y = np.transpose(_SOBEL_X, (0, 2, 1))


def _hann2d(n: int) -> np.ndarray:
    w = np.hanning(n + 2)[1:-1]
    return np.outer(w, w)


def content_features(patches: np.ndarray) -> dict[str, np.ndarray]:
    """Compute all content features for an array of patches shaped (..., 20, 20)."""
    patches = np.asarray(patches, dtype=float)
    lead = patches.shape[:-2]
    p = patches.reshape((-1,) + patches.shape[-2:])
    n, h, w = p.shape
    flat = p.reshape(n, -1)
    out: dict[str, np.ndarray] = {}

    out["mean"] = flat.mean(1)
    out["std"] = flat.std(1)
    med = np.median(flat, 1)
    out["mad"] = np.median(np.abs(flat - med[:, None]), 1)
    p05, p95 = np.percentile(flat, [5, 95], axis=1)
    out["dark_tail"] = med - p05
    out["bright_tail"] = p95 - med

    bins = np.clip((flat * _ENTROPY_BINS).astype(int), 0, _ENTROPY_BINS - 1)
    counts = np.bincount(
        (bins + _ENTROPY_BINS * np.arange(n)[:, None]).ravel(), minlength=_ENTROPY_BINS * n
    ).reshape(n, _ENTROPY_BINS) / flat.shape[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["entropy"] = -np.where(counts > 0, counts * np.log(counts), 0.0).sum(1)

    gx = ndi.correlate(p, _SOBEL_X, mode="nearest")
    gy = ndi.correlate(p, _SOBEL_Y, mode="nearest")
    out["grad_mean"] = np.hypot(gx, gy)[:, 1:-1, 1:-1].mean((1, 2))
    lap = ndi.correlate(p, _LAPLACE, mode="nearest")
    out["lap_var"] = lap[:, 1:-1, 1:-1].var((1, 2))

    s = _SIGMA_RIDGE
    # The truncated second-derivative kernel does not sum exactly to zero; removing the
    # patch mean first keeps the ridge measure independent of overall brightness.
    q = p - flat.mean(1)[:, None, None]
    hyy = ndi.gaussian_filter(q, sigma=(0, s, s), order=(0, 2, 0), mode="nearest")
    hxx = ndi.gaussian_filter(q, sigma=(0, s, s), order=(0, 0, 2), mode="nearest")
    hxy = ndi.gaussian_filter(q, sigma=(0, s, s), order=(0, 1, 1), mode="nearest")
    lam_max = (hxx + hyy) / 2 + np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    ridge = np.clip(lam_max, 0, None)[:, 2:-2, 2:-2].reshape(n, -1)
    out["ridge_dark"] = np.percentile(ridge, 95, axis=1)

    centred = (p - flat.mean(1)[:, None, None]) * _hann2d(h)
    power = np.abs(np.fft.fft2(centred)) ** 2
    ky = np.fft.fftfreq(h)[:, None] * h
    kx = np.fft.fftfreq(w)[None, :] * w
    power = power * (np.hypot(kx, ky) >= 1.5)
    total = power.sum((1, 2))
    # The Hann window spreads a pure sinusoid over the neighbouring bins, so the peak is
    # measured as a 3x3 neighbourhood; the factor 2 counts its mirror image at -k.
    local = ndi.uniform_filter(power, size=(1, 3, 3), mode="wrap") * 9.0
    peak = local.reshape(n, -1)[np.arange(n), power.reshape(n, -1).argmax(1)]
    out["stripe_peak"] = np.where(total > _EPS, np.minimum(2 * peak / (total + _EPS), 1.0), 0.0)

    jxx = (gx ** 2).mean((1, 2))
    jyy = (gy ** 2).mean((1, 2))
    jxy = (gx * gy).mean((1, 2))
    out["coherence"] = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + _EPS)

    return {k: out[k].reshape(lead) for k in CONTENT_FEATURES}


def display_patches(patches: np.ndarray) -> np.ndarray:
    """Per-patch min-max rescaling, i.e. what ``imshow`` without vmin/vmax renders."""
    patches = np.asarray(patches, dtype=float)
    lo = patches.min((-2, -1), keepdims=True)
    hi = patches.max((-2, -1), keepdims=True)
    return (patches - lo) / (hi - lo + _EPS)


def feature_matrix(features: dict[str, np.ndarray], names) -> np.ndarray:
    """Stack named features into (..., F)."""
    return np.stack([features[n] for n in names], axis=-1)


def distinctiveness(x: np.ndarray) -> np.ndarray:
    """Set-context comparator: distance of each candidate from its set's centroid.

    ``x`` is (T, C, F). Features are z-scored within each set first, so the result
    measures how unusual a candidate is among its 19 rivals. Shape (T, C).
    """
    z = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + _EPS)
    return np.sqrt((z ** 2).mean(-1))


def index_features(n_steps: int, n_cand: int = 20) -> dict[str, np.ndarray]:
    """Presentation nuisance terms: list position and a 4x5 grid layout (assumed)."""
    idx = np.tile(np.arange(n_cand), (n_steps, 1))
    return {
        "index_lin": idx / (n_cand - 1),
        "index_row": (idx // 5) / 3.0,
        "index_col": (idx % 5) / 4.0,
    }


def history_features(positions: np.ndarray, choices: np.ndarray) -> dict[str, np.ndarray]:
    """Distances to the agent's own earlier selections (teacher-forced, one step ahead).

    Row ``t`` uses only choices at steps ``< t``. ``choices`` must cover the same
    consecutive steps as ``positions``; step 0 gets zeros (constant within the set,
    so it cancels in the choice model). Distances are in units of the patch size.
    """
    n_steps = positions.shape[0]
    prev = np.zeros(positions.shape[:2])
    nearest = np.zeros(positions.shape[:2])
    past: list[np.ndarray] = []
    for t in range(n_steps):
        if past:
            d = np.linalg.norm(positions[t][:, None, :] - np.array(past)[None], axis=-1) / 20.0
            prev[t] = d[:, -1]
            nearest[t] = d.min(1)
        past.append(positions[t, choices[t]])
    return {"dist_prev": prev, "dist_nearest_past": nearest}
