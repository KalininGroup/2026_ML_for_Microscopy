"""A height of our own from the four BSD quadrants, without any AFM: normalised differences of opposite halves give the two slopes, a cosine-law emitter seen by
the ring detector gives the contrast per unit slope, and the slopes are integrated (Poisson equation, free borders). Detector numbers: from the sponsor's sidecar files.
The same physics as the saved channel of the instrument ("Shape From Shading"), computed here from the raw quadrants."""

import numpy as np
from scipy.fft import dctn, idctn

OFFSET, RING = 0.048, (3.0, 9.35)  # detector signal offset; inner and outer radius, mm
DISTANCE = {"brass": 13.136, "polymer_fine": 12.727, "polymer_broad": 12.727}  # sample to detector, mm, as recorded


def contrast_per_slope(z):
    a, b = (np.arctan(x / z) for x in RING)
    I = lambda t: t / 2 - np.sin(2 * t) / 4
    return float((I(b) - I(a)) / (np.pi / 4 * (np.sin(b) ** 2 - np.sin(a) ** 2)))


def integrate(gx, gy, px):
    h, w = gx.shape
    f = np.zeros((h, w))
    mx, my = 0.5 * (gx[:, 1:] + gx[:, :-1]) * px[0], 0.5 * (gy[1:] + gy[:-1]) * px[1]
    wx, wy = 1 / px[0] ** 2, 1 / px[1] ** 2
    f[:, :-1] += mx * wx
    f[:, 1:] -= mx * wx
    f[:-1] += my * wy
    f[1:] -= my * wy
    d = (2 - 2 * np.cos(np.pi * np.arange(w) / w))[None] * wx + (2 - 2 * np.cos(np.pi * np.arange(h) / h))[:, None] * wy
    d[0, 0] = 1
    F = dctn(f, norm="ortho") / d
    F[0, 0] = 0
    return -idctn(F, norm="ortho")


def own_height(q, px, field):
    """Micrometres. File names are not compass points on the picture: (NE + SW) - (NW + SE) follows x, (NW + SW) - (NE + SE) follows y."""
    ne, nw, se, sw = (q[k].astype(float) - OFFSET for k in ("ne", "nw", "se", "sw"))
    s = ne + nw + se + sw
    f = lambda a: a / s - (a / s).mean()
    k = contrast_per_slope(DISTANCE[field])
    return integrate(f(ne + sw - nw - se) / k, -f(ne + se - nw - sw) / k, px)
