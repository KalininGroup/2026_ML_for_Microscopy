"""Reference-only projected pairs and matching, x horizontal, y down."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

KINDS = ("inplane", "within", "gap")


def inside(p, pixel):
    margin = 0.8 / pixel
    return ((p >= margin) & (p <= 255 - margin)).all(1)


def match(p, g, pixel):
    d = cdist(p, g)
    valid = d <= 0.5 / pixel
    i, j = linear_sum_assignment(np.where(valid, d, 1e7))
    ok = valid[i, j]
    a = np.full(g.shape, np.nan)
    a[j[ok]] = p[i[ok]]
    extra = inside(p, pixel)
    extra[i[ok]] = False
    return a, int(extra.sum())


def geometry(g, layer, pixel, synthetic=False):
    i, j = np.triu_indices(len(g), 1)
    v = g[j] - g[i]
    r = np.linalg.norm(v, axis=1) * pixel
    dl = layer[j] - layer[i]
    unit = 0.099172
    low, high = (3.0, 3.8) if synthetic else (32 * unit, 37 * unit)
    same = (dl == 0) & (r > low) & (r < high)
    h = v[same]
    if len(h) < 5:
        raise ValueError("Insufficient repeated columns")
    u = (h * np.sign(h @ h[0])[:, None]).mean(0)
    u /= np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    q = (abs(dl) == 1) & (r < 2.6)
    if np.median((v[q] @ n) * np.sign(dl[q])) < 0:
        n = -n
    x, z = abs(v @ u) * pixel, (v @ n) * pixel
    near = x < 17 * unit
    # Wider normal windows for the changed repeat at ±20 pm.
    lo, hi, glo, ghi = (
        (0.85, 2.3, 2.31, 3.15) if synthetic else np.array([10, 22, 24, 30]) * unit
    )
    within = (abs(dl) == 1) & near & (abs(z) > lo) & (abs(z) < hi)
    gap = (abs(dl) == 4) & near & (abs(z) > glo) & (abs(z) < ghi)
    assert (z[within] * dl[within] > 0).all() and (z[gap] * dl[gap] < 0).all()
    keep = (same | within | gap) & inside(g, pixel)[i] & inside(g, pixel)[j]
    kind = np.where(same, 0, np.where(within, 1, 2))[keep]
    return i[keep], j[keep], kind, np.where((kind == 0)[:, None], u, n), n


def distances(p, geom, pixel):
    i, j, _, axis, _ = geom
    return abs(((p[j] - p[i]) * axis).sum(1)) * pixel * 100
