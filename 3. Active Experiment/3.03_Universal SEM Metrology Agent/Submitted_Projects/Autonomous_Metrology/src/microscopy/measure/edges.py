"""Shared edge fit (strategy um-asic-pad section 3, "fit_edge"; um-asic-m1-width M8 "rim-box").

A Gaussian-blurred step is exactly an erf, and a blurred box is exactly a difference of two erfs, so fitting the
blur sigma puts each edge at its 50 % point whatever the focus. A bright SEM edge rim is fitted as a Gaussian
nuisance term on the feature side of each edge, with a free offset and width, so it cannot drag the edge.
All levels come out of the fit: no threshold enters the measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, optimize, special

SQ2 = math.sqrt(2.0)


def _phi(z):
    return 0.5 * special.erfc(-z / SQ2)


@dataclass
class BoxFit:
    e1: float  # px, left edge (50 % point of the step)
    e2: float  # px, right edge
    sigma: float  # px, fitted blur
    base: float
    top: float
    rms: float
    ok: bool

    @property
    def width(self) -> float:
        return self.e2 - self.e1


def _half_rim(x, w, sig):
    """Blur (sigma) of a half-Gaussian rim of width w that lives only on the feature side (x >= 0) of an edge at 0.

    Closed form of the convolution of H(u) exp(-u^2 / 2w^2) with a unit-area Gaussian of width sig.
    """
    S2 = w * w + sig * sig
    tau = w * sig / math.sqrt(S2)
    mu = x * w * w / S2
    return (tau / sig) * np.exp(-0.5 * x * x / S2) * _phi(mu / tau)


def box_model(s, B, T, e1, e2, sig, a1, a2, w):
    """Bright box between e1 and e2, blurred by sig, with edge rims just inside each edge (a1, a2 of T - B).

    The rims end at the edges, so the edge is the rim's outer side: main's convention from live frames (PR 12),
    and the shape the fake draws (the feature multiplied by a gradient glow). A rim floated as a free Gaussian
    instead biased fake track widths by +3 % (it shared the edge's own pixel).
    """
    sig = max(sig, 1e-3)
    w = max(w, 1e-3)
    box = _phi((s - e1) / sig) - _phi((s - e2) / sig)
    return B + (T - B) * (box + a1 * _half_rim(s - e1, w, sig) + a2 * _half_rim(e2 - s, w, sig))


def fit_box(s: np.ndarray, v: np.ndarray, e1: float, e2: float, bright: bool = True) -> BoxFit:
    """Fit one track (a box, brighter than its surround if bright) with edge rims just inside each edge."""
    s = np.asarray(s, np.float64)
    v = np.asarray(v, np.float64) * (1.0 if bright else -1.0)
    out = (s < e1 - 3) | (s > e2 + 3)
    ins = (s > e1 + 0.25 * (e2 - e1)) & (s < e2 - 0.25 * (e2 - e1))
    B0 = float(np.median(v[out])) if out.any() else float(v.min())
    T0 = float(np.median(v[ins])) if ins.any() else float(v.max())
    w = max(e2 - e1, 2.0)
    # Rim width >= 1 px: a narrower rim cannot be told from a shift of the edge in pixel data. (Fake M3 seeds 2
    # and 3 read -3.5 % with or without this bound; that cause is not found yet.)
    p0 = [B0, T0, e1, e2, 1.5, 0.2, 0.2, 2.0]
    lo = [-np.inf, -np.inf, e1 - 0.3 * w - 3, e2 - 0.3 * w - 3, 0.2, 0.0, 0.0, 1.0]
    hi = [np.inf, np.inf, e1 + 0.3 * w + 3, e2 + 0.3 * w + 3, 0.6 * w + 2, 5.0, 5.0, 0.25 * w + 2]
    try:
        r = optimize.least_squares(lambda q: box_model(s, *q) - v, p0, bounds=(lo, hi), x_scale="jac")
    except ValueError:
        return BoxFit(e1, e2, math.nan, B0, T0, math.inf, False)
    B, T, a, b, sig = r.x[:5]
    rms = float(np.sqrt(np.mean(r.fun ** 2)))
    ok = bool(r.status > 0 and b > a and T > B)
    return BoxFit(float(a), float(b), float(sig), float(B), float(T), rms, ok)


def box_guess(f: np.ndarray, centre: float, width: float, smooth: float = 1.5) -> tuple[float, float] | None:
    """Rising and falling edge of the bright box of about this width centred near centre (smoothed derivative).

    Searches only within half a width of each expected edge, so stronger edges of neighbouring features are ignored.
    """
    d = ndimage.gaussian_filter1d(np.asarray(f, np.float64), smooth, order=1)
    n = len(d)
    lo1, hi1 = int(max(0, centre - width)), int(min(n, centre))
    lo2, hi2 = int(max(0, centre)), int(min(n, centre + width))
    if hi1 - lo1 < 2 or hi2 - lo2 < 2:
        return None
    return float(lo1 + np.argmax(d[lo1:hi1])), float(lo2 + np.argmin(d[lo2:hi2]))


def step_model(s, B, L, e, sig, a, dr, w):
    """Bright side for s < e: level L, background B outside; rim of height a at e - dr (dr >= 0 is inside)."""
    sig = max(sig, 1e-3)
    return B + (L - B) * _phi((e - s) / sig) + a * np.exp(-0.5 * ((s - e + dr) / max(w, 1e-3)) ** 2)


def fit_step(s: np.ndarray, v: np.ndarray, e0: float) -> tuple[float, float, float, bool]:
    """Outer edge of a bright region (inside at s < e0): returns (edge, sigma, rms, ok)."""
    s = np.asarray(s, np.float64)
    v = np.asarray(v, np.float64)
    L0 = float(np.median(v[s < e0 - 4])) if (s < e0 - 4).any() else float(v.max())
    B0 = float(np.median(v[s > e0 + 4])) if (s > e0 + 4).any() else float(v.min())
    p0 = [B0, L0, e0, 1.5, 0.0, 1.0, 1.5]
    lo = [-np.inf, -np.inf, e0 - 6, 0.2, 0.0, -3.0, 0.3]
    hi = [np.inf, np.inf, e0 + 6, 8.0, np.inf, 8.0, 6.0]
    try:
        r = optimize.least_squares(lambda q: step_model(s, *q) - v, p0, bounds=(lo, hi), x_scale="jac")
    except ValueError:
        return e0, math.nan, math.inf, False
    B, L, e, sig = r.x[:4]
    rms = float(np.sqrt(np.mean(r.fun ** 2)))
    return float(e), float(sig), rms, bool(r.success and L > B)


def halfrim_step_model(s, B, L, e, sig, a, w):
    """One edge of box_model: level L for s < e, B outside, a rim of relative height a and width w ending at e."""
    return B + (L - B) * (_phi((e - s) / max(sig, 1e-3)) + a * _half_rim(e - s, w, sig))


def fit_halfrim_step(s: np.ndarray, v: np.ndarray, e0: float) -> tuple[float, float, float, bool]:
    """Outer edge of a bright region whose rim ends at the edge (as fit_box, one side): (edge, sigma, rms, ok)."""
    s = np.asarray(s, np.float64)
    v = np.asarray(v, np.float64)
    L0 = float(np.median(v[s < e0 - 4])) if (s < e0 - 4).any() else float(v.max())
    B0 = float(np.median(v[s > e0 + 4])) if (s > e0 + 4).any() else float(v.min())
    lo = [-np.inf, -np.inf, e0 - 6, 0.2, 0.0, 1.0]
    hi = [np.inf, np.inf, e0 + 6, 8.0, 5.0, 8.0]
    best = None
    for w0 in (1.5, 4.0):  # rim narrower or wider than the blur: two starts, keep the lower cost
        try:
            r = optimize.least_squares(lambda q: halfrim_step_model(s, *q) - v, [B0, L0, e0, 1.5, 0.2, w0],
                                       bounds=(lo, hi), x_scale="jac", max_nfev=2000)
        except ValueError:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return e0, math.nan, math.inf, False
    B, L, e, sig = best.x[:4]
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    return float(e), float(sig), rms, bool(best.status > 0 and L > B)
