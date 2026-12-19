"""Fixed detectors. The same detector is applied to the raw image and to every enhanced image.

v1: the starter detector, unchanged (9x9 maxima, 4 px minimum distance, 0.25 threshold,
    5x5 centroid).
v2: maximum window and centroid radius proportional to the spacing estimated on the image
    (instead of fixed 9x9 and 5x5), non-maximum suppression at 0.55 x spacing, local prominence
    score. All candidates are returned with their prominence and height, so precision-recall
    curves can be traced; the acceptance thresholds are applied at load time (`v2_keep`) with
    the values tuned on dev-calib raw images.
"""

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from . import config
from .enhance import normalize
from .lattice import estimate_spacing


def v1(img):
    from atoms_challenge.baseline import predict
    p = config.DETECTORS["v1"]
    r = predict(img, 0.0, p["min_distance"], p["threshold"])
    return dict(xy=r["xy"], score=r["confidence"], image_confidence=r["image_confidence"])


def _nms(rows, cols, radius, shape):
    """Greedy non-maximum suppression with an occupancy mask (candidates sorted by height)."""
    occ = np.zeros(shape, bool)
    rad = int(np.ceil(radius))
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    disk = (yy ** 2 + xx ** 2) < radius ** 2
    kept = []
    for r, c in zip(rows, cols):
        if occ[r, c]:
            continue
        kept.append((r, c))
        r0, r1 = max(r - rad, 0), min(r + rad + 1, shape[0])
        c0, c1 = max(c - rad, 0), min(c + rad + 1, shape[1])
        occ[r0:r1, c0:c1] |= disk[r0 - r + rad:r1 - r + rad, c0 - c + rad:c1 - c + rad]
    return kept


def v2(img, a=None, min_candidate=0.02):
    """Return every v2 candidate with its prominence (`score`) and height."""
    p = config.DETECTORS["v2"]
    x = normalize(img)
    a = float(a) if a is not None else estimate_spacing(x)
    w = int(max(3, round(p["win_factor"] * a))) | 1
    floor = minimum_filter(x, size=int(max(3, round(a))) | 1, mode="reflect")
    prom = x - floor
    peak = x == maximum_filter(x, size=w, mode="reflect")
    rows, cols = np.where(peak & (prom > min_candidate))
    order = np.lexsort((cols, rows, -x[rows, cols]))
    rows, cols = rows[order], cols[order]
    kept = _nms(rows, cols, max(p["min_nms"], p["nms_factor"] * a), x.shape)
    rad = max(2, int(round(p["rad_factor"] * a)))
    xy, score, height = [], [], []
    for r, c in kept:
        r0, r1 = max(r - rad, 0), min(r + rad + 1, x.shape[0])
        c0, c1 = max(c - rad, 0), min(c + rad + 1, x.shape[1])
        patch = x[r0:r1, c0:c1]
        wgt = np.maximum(patch - patch.min(), 0)
        yy, xx = np.mgrid[r0:r1, c0:c1]
        tot = wgt.sum()
        xy.append([(wgt * xx).sum() / tot, (wgt * yy).sum() / tot] if tot > 0 else [c, r])
        score.append(prom[r, c])
        height.append(x[r, c])
    return dict(xy=np.asarray(xy, float).reshape(-1, 2), score=np.asarray(score, float),
                height=np.asarray(height, float), a=a)


def v2_keep(score, height, params=None):
    """Acceptance mask of v2 candidates for the given (tuned) thresholds."""
    p = params or config.DETECTORS["v2"]
    return (np.asarray(score) >= p["prom_threshold"]) & (np.asarray(height) >= p["bg_threshold"])


def run(name, img):
    if name == "v1":
        return v1(img)
    if name == "v2":
        return v2(img)
    raise KeyError(name)
