"""Cross-check 1: the geometric solver of the hackathon code (no band-intensity model, no machine learning).

Copied from src/kikuchi/baseline.py of "Kikuchi Line Identification for On-Axis Alignment Code.zip":
the angles between the bands of a zone axis form a fixed "spider", which is slid over the flattened
pattern; the best match is the zone axis. Only the functions needed to solve one pattern are kept,
with unchanged numbers. Its own calibration (models/solver_calibration.json) was fitted to stage
tilts in file names of the known frames, independently of calibration.py.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize

from . import ROOT

HALF = 160  # half-width of the analysed region around the beam, px
MIN_SIGMA = 0.2  # deg; held-out error of the solver was about 0.1 deg within one tilt series, larger after the stage had moved


def find_disc(im: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre and radius of the bright direct-beam disc (centre of area of a threshold mask)."""
    s = ndi.gaussian_filter(im, 1.5)
    m = s > .45 * np.percentile(s, 99.6)
    labels, n = ndi.label(m)
    k = np.argmax(ndi.sum(m, labels, range(1, n + 1))) + 1
    m = ndi.binary_fill_holes(ndi.binary_opening(labels == k, iterations=6))
    y, x = np.nonzero(m)
    if len(x) < 100:
        raise ValueError("could not find the direct-beam disc")
    return np.array([x.mean(), y.mean()]), float(np.sqrt(m.sum() / np.pi))


def prepare(im: np.ndarray, hp: float = 7.) -> dict:
    """Flattened pattern cropped around the beam. Beam centre = (HALF, HALF)."""
    im = np.asarray(im, float) * 5000 / max(np.percentile(im, 99.9), 1)
    c, rad = find_disc(im)
    r0 = rad - 2
    ci = np.round(c).astype(int)
    y, x = np.mgrid[:im.shape[0], :im.shape[1]]
    r = np.hypot(x - c[0], y - c[1])
    far = im[r > .46 * min(im.shape)]
    bg = np.median(far)
    sig = ndi.gaussian_filter(im - bg, 6)
    log_image = np.log(np.clip(ndi.gaussian_filter(im, 1.5) - bg, 0, None) + 60)
    rb = r.astype(int)
    med = ndi.median(log_image, rb, np.arange(rb.max() + 1))
    # an inserted HAADF detector cuts the pattern off at a sharp circle
    shadow = None
    drop = med[:-8] - med[8:]
    a, b = int(r0 + 10), int(min(r0 + 60, len(drop)))
    i = a + int(np.argmax(drop[a:b]))
    if drop[i] > 1.0:  # 1.28-2.07 with the detector in, 0.46-0.76 without
        shadow = i + 4
    weight = (np.abs(r - r0) > 4) & (sig > 25)
    if shadow:
        weight &= r < shadow - 5
    weight = weight.astype(float)
    log_image = log_image - ndi.gaussian_filter1d(med, 1.)[rb]
    z = np.zeros_like(log_image)
    for q in (r < r0, r >= r0):
        w = weight * q

        def blur(v, s):
            return ndi.gaussian_filter(v * w, s) / (ndi.gaussian_filter(w, s) + 1e-4)
        h = (log_image - blur(log_image, hp)) * w
        z += np.clip(h / (np.sqrt(blur(h * h, 14)) + .03), -3, 3) * w
    z = ndi.gaussian_filter(z, 1.)
    pad = HALF + 2
    z, weight = np.pad(z, pad), np.pad(weight, pad)
    cut = np.s_[ci[1] + pad - HALF:ci[1] + pad + HALF, ci[0] + pad - HALF:ci[0] + pad + HALF]
    return dict(z=z[cut], W=weight[cut], beam=c, frac=c - ci, radius=rad, shadow=shadow)


def _points(p: dict, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y, x = np.mgrid[step // 2:2 * HALF:step, step // 2:2 * HALF:step]
    k = p["W"][y, x] > 0
    return p["z"][y, x][k], x[k] - HALF - p["frac"][0], y[k] - HALF - p["frac"][1]


_U = np.linspace(-700, 700, 5601)
_DU = _U[1] - _U[0]


def _profiles(h: float, hp: float = 7.) -> list[np.ndarray]:
    """Cross-band profiles (inside, edge pair, edge asymmetry), with the same background removal as the image."""
    e = max(1.5, .15 * h)
    a = np.exp(-.5 * ((_U - h) / e) ** 2)
    b = np.exp(-.5 * ((_U + h) / e) ** 2)
    ins = .5 * (np.tanh((_U + h) / e) - np.tanh((_U - h) / e))
    return [p - ndi.gaussian_filter1d(p, hp / _DU) for p in (ins, a + b, a - b)]


class Matcher:
    """Scores how well the band spider, centred at `pole`, explains a pattern."""

    def __init__(self, bands, phi: float, kappa: float, typical=None):
        self.bands = bands
        # typical band contrast, learned in calibration (None = no expectation)
        self.typical = None if typical is None else np.asarray(typical, float)
        a = np.radians([b["angle"] for b in bands]) + np.radians(phi)
        self.n = np.c_[np.cos(a), np.sin(a)]
        self.half = np.array([kappa * b["invd"] / 2 for b in bands])
        self.tab = np.array([p for h in self.half for p in _profiles(h)])

    def columns(self, pole, x, y) -> np.ndarray:
        d = (x - pole[0]) * self.n[:, :1] + (y - pole[1]) * self.n[:, 1:]
        i = np.clip((d + 700) / _DU, 0, len(_U) - 1).astype(int)
        return np.take_along_axis(self.tab, np.repeat(i, 3, 0), 1)

    def explained(self, c, z, typical=None) -> float:
        """Share of the pattern explained; contrasts far from typical cost."""
        c0 = np.zeros(len(c)) if typical is None else typical
        r = z - c0 @ c
        g = c @ c.T
        g[np.diag_indices_from(g)] += (.02 if typical is None else .1) * len(z)
        b = c @ r
        return 1 - (r @ r - b @ np.linalg.solve(g, b)) / (z @ z)

    def score(self, pole, z, x, y) -> float:
        return self.explained(self.columns(pole, x, y), z, self.typical)

    def refine(self, q, z, x, y, size=3.):
        o = minimize(lambda p: -self.score(p, z, x, y), q, method="Nelder-Mead",
                     options=dict(initial_simplex=np.add(q, [[0, 0], [size, 0], [0, size]]), xatol=.05, fatol=1e-5, maxiter=120))
        return -o.fun, o.x


def find_pole(p: dict, m: Matcher, reach: int = 170):
    """Pole position relative to the beam (px), match, margin over the runner-up."""
    z, x, y = _points(p, 5)
    g = np.arange(-reach, reach + 1, 4.)
    places = np.array([(a, b) for a in g for b in g])
    scores = np.array([m.score(q, z, x, y) for q in places])
    seeds = []
    for i in np.argsort(-scores):
        if all(np.hypot(*(places[i] - q)) > 10 for q in seeds):
            seeds.append(places[i])
        if len(seeds) == 5:
            break
    points = _points(p, 2)
    out = sorted((m.refine(q, *points) for q in seeds), key=lambda t: -t[0])
    s, pole = out[0]
    other = [t for t, q in out[1:] if np.hypot(*(q - pole)) > 8]
    return pole, float(s), float(s / max(other + [1e-6]))


def pole_sigma(p: dict, m: Matcher, pole) -> np.ndarray:
    """Spread of the pole when each 60-degree sector of the image is ignored."""
    z, x, y = _points(p, 3)
    sector = (np.degrees(np.arctan2(y, x)) % 360 // 60).astype(int)
    e = np.array([m.refine(pole, z[sector != k], x[sector != k], y[sector != k], 2.)[1]
                  for k in range(6) if (sector == k).sum() > 10])
    return np.sqrt((len(e) - 1) / len(e) * ((e - e.mean(0)) ** 2).sum(0))


@lru_cache(maxsize=1)
def load_calibration() -> dict:
    cal = json.loads((ROOT / "models" / "solver_calibration.json").read_text(encoding="utf-8"))
    cal["M"], cal["offset"] = np.array(cal["M"]), np.array(cal["offset"])
    return cal


def solve(counts: np.ndarray) -> dict:
    """Stage move (degrees) that brings the zone axis onto the beam, with one-sigma errors."""
    cal = load_calibration()
    p = prepare(counts)
    m = Matcher(cal["bands"], cal["phi"], cal["kappa"], cal["typical"])
    pole, match, margin = find_pole(p, m, 45 if p["shadow"] else 170)
    spread = pole_sigma(p, m, pole)
    inverse = np.linalg.inv(cal["M"])
    d = -inverse @ pole
    base = max(float(np.hypot(*cal["loo_rms"]) / np.sqrt(2)), MIN_SIGMA)
    scale_error = abs(cal["px_per_deg"] / cal["disc_px_per_deg"] - 1)
    sigma = np.sqrt((inverse ** 2) @ spread ** 2 + base ** 2 + (scale_error * d) ** 2)
    return dict(d_alpha=float(d[0]), d_beta=float(d[1]), sd_alpha=float(sigma[0]), sd_beta=float(sigma[1]),
                pole=[float(v) for v in pole + p["beam"]], beam=[float(v) for v in p["beam"]], match=match, margin=margin,
                blocked=bool(p["shadow"]), reliable=bool(margin > 1.1 and not p["shadow"] and np.hypot(*spread) < 12))
