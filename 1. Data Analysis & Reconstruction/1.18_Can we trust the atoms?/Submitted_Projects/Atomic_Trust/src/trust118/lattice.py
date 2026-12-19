"""Spacing estimate, local lattice residual and missed-column candidates."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def estimate_spacing(x, rmin=4, rmax=30, default=8.0):
    """First maximum of the radial autocorrelation profile (pixels), label-free."""
    x = np.asarray(x, float)
    x = (x - x.mean()) / (x.std() + 1e-12)
    x = x - gaussian_filter(x, 8)
    f = np.fft.fft2(x)
    ac = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(f) ** 2)))
    if not np.isfinite(ac).all() or ac.max() <= 0:  # flat or non-finite image: no lattice signal
        return default
    ac /= ac.max()
    c = np.array(ac.shape) // 2
    yy, xx = np.indices(ac.shape)
    ri = np.round(np.hypot(yy - c[0], xx - c[1])).astype(int)
    prof = np.bincount(ri.ravel(), ac.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    for i in range(rmin, min(rmax, len(prof) - 1)):
        if prof[i] > prof[i - 1] and prof[i] >= prof[i + 1]:
            d = prof[i - 1] - 2 * prof[i] + prof[i + 1]  # parabolic refinement
            return float(i + (0.5 * (prof[i - 1] - prof[i + 1]) / d if d < 0 else 0.0))
    return default


def nn_distances(xy, k=1):
    """Distance of each point to its k-th nearest neighbour."""
    if len(xy) < k + 1:
        return np.full(len(xy), np.nan)
    d, _ = cKDTree(xy).query(xy, k=k + 1)
    return d[:, k]


def lattice_residual(xy, a):
    """Deviation of each column from the position predicted by its point-symmetric neighbours.

    For each neighbour n closer than 1.4 a, the site 2 p - n should be occupied; the median
    distance from these predicted sites to the nearest detection is returned (pixels)."""
    xy = np.asarray(xy, float)
    out = np.full(len(xy), np.nan)
    if len(xy) < 4:
        return out
    tree = cKDTree(xy)
    for i, p in enumerate(xy):
        nb = [j for j in tree.query_ball_point(p, 1.4 * a) if j != i]
        if not nb:
            continue
        d, _ = tree.query(2 * p - xy[nb])
        out[i] = float(np.median(d))
    return out


def missing_candidates(xy, a, shape, border=3.0, support=2):
    """Predicted lattice sites without a detection: missed-column candidates.

    A site is kept when at least `support` independent reflections predict it within 0.25 a of
    each other and no detection lies within 0.5 a."""
    xy = np.asarray(xy, float)
    empty = (np.empty((0, 2)), np.empty(0, int))
    if len(xy) < 4:
        return empty
    tree = cKDTree(xy)
    preds = [2 * p - xy[j] for i, p in enumerate(xy) for j in tree.query_ball_point(p, 1.4 * a)
             if j != i]
    if not preds:
        return empty
    preds = np.array(preds)
    h, w = shape
    inside = ((preds[:, 0] >= border) & (preds[:, 0] <= w - 1 - border)
              & (preds[:, 1] >= border) & (preds[:, 1] <= h - 1 - border))
    preds = preds[inside]
    if not len(preds):
        return empty
    d, _ = tree.query(preds)
    preds = preds[d > 0.5 * a]
    if not len(preds):
        return empty
    pt = cKDTree(preds)
    used = np.zeros(len(preds), bool)
    cands, votes = [], []
    for i in range(len(preds)):  # greedy clustering of the predicted sites
        if used[i]:
            continue
        grp = [j for j in pt.query_ball_point(preds[i], 0.25 * a) if not used[j]]
        used[grp] = True
        if len(grp) >= support:
            cands.append(preds[grp].mean(0))
            votes.append(len(grp))
    if not cands:
        return empty
    return np.array(cands), np.array(votes)
