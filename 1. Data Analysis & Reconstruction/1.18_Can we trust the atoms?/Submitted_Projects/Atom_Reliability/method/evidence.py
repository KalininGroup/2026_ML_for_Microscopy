"""Does the RAW image support an atom here?

z = (brightness of the spot minus its surroundings) / (what noise alone would produce there).
The network output is never used, so an atom drawn by the network cannot vouch for itself.

With extremely few electrons the background is exactly zero: there is no noise to measure, z collapses to 0 and every
atom turns red. That means "cannot be checked", not "checked and false", so evidence_map also says which case it is.
"""
import numpy as np
from scipy import ndimage as nd


def normalize(x):
    lo, hi = np.percentile(x, [1, 99])
    return (np.asarray(x, float) - lo) / max(hi - lo, 1e-9)


def _rank(a):
    return np.argsort(np.argsort(a.ravel())).reshape(a.shape) / a.size


def background_mask(x):
    """The 30 % of pixels that are darkest and flattest: almost only noise lives there."""
    mean = nd.uniform_filter(nd.gaussian_filter(x, 1.5), 13)
    smooth = nd.gaussian_filter(x, 3)
    variance = nd.uniform_filter(smooth**2, 13) - nd.uniform_filter(smooth, 13) ** 2
    score = _rank(mean) + _rank(variance)
    return score <= np.quantile(score, 0.3)


def evidence_map(image):
    """Returns the z map and whether the noise could be measured at all."""
    x = normalize(image)
    contrast = nd.gaussian_filter(x, 1.5) - nd.gaussian_filter(x, 4)
    grain = x - nd.gaussian_filter(x, 1)
    flat = background_mask(x)
    ratio = contrast[flat].std() / max(grain[flat].std(), 1e-9)
    local_noise = np.sqrt(np.maximum(nd.uniform_filter(grain**2, 11), 1e-12))
    return contrast / np.maximum(local_noise * ratio, 1e-3), bool(grain[flat].std() > 1e-6)


def at(m, xy):
    """Value of map m at each (x, y) = (column, row)."""
    row = xy[:, 1].round().astype(int).clip(0, m.shape[0] - 1)
    col = xy[:, 0].round().astype(int).clip(0, m.shape[1] - 1)
    return m[row, col]
