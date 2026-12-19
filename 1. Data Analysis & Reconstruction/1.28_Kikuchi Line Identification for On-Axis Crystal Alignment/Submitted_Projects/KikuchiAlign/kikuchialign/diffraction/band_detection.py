"""Kikuchi bands as straight strips: centre line, edges, width and uncertainties.

Line convention: x cos(theta) + y sin(theta) = rho with x = column, y = row (down), measured from the beam centre.
theta is therefore the direction of the NORMAL of the centre line. The band itself runs along theta + 90 deg.
`tests/test_diffraction.py::test_theta_is_the_normal` checks this on a drawn band.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Band:
    theta: float            # rad, normal direction, 0 <= theta < pi
    rho: float              # px, from the beam centre
    width: float            # px between the edges (NaN if the edges are not clear)
    snr: float              # strength of the strip against the noise of random strips
    cov: np.ndarray         # covariance of (theta, rho)
    width_sigma: float = float("nan")
    along: float = 0.0      # px, position along the band of the part that was seen
    length: float = 0.0     # px, length that was seen

    def offset(self, p) -> float:
        return float(np.cos(self.theta) * p[0] + np.sin(self.theta) * p[1] - self.rho)

    def sigma_at(self, p) -> float:
        """Uncertainty of the centre line at the foot of point p (grows away from the visible part)."""
        t = -np.sin(self.theta) * p[0] + np.cos(self.theta) * p[1]
        j = np.array([t, -1.0])
        return float(np.sqrt(max(j @ self.cov @ j, 1e-6)))


def flatten(img, beam, disk_px: float = 40.0):
    """Log image minus azimuthal median minus wide blur, divided by the local contrast. Returns (image, validity)."""
    a = np.asarray(img, np.float32)
    h, w = a.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    r = np.hypot(x - beam[0], y - beam[1])
    alive = cv2.GaussianBlur(a, (0, 0), 4) > max(1e-6, 0.002 * np.percentile(a, 90))
    sm = cv2.GaussianBlur(a, (0, 0), 1.2)
    floor = max(0.02 * float(np.median(a[alive])) if alive.any() else 1.0, 0.05)
    z = np.log(sm + floor)
    # pixel noise of the log image: high-pass part of the raw data, then reduced by the 1.2 px blur (factor 0.235)
    hp = (a - cv2.GaussianBlur(a, (0, 0), 1.0)) / (sm + floor) / 0.872
    noise2 = cv2.GaussianBlur(hp * hp, (0, 0), 16) * 0.235 ** 2
    k = np.minimum((r / 2).astype(int), int(r.max() / 2))
    med = np.array([np.median(z[(k == i) & alive]) if ((k == i) & alive).sum() > 12 else np.nan for i in range(k.max() + 1)])
    ok = np.isfinite(med)
    med = np.interp(np.arange(len(med)), np.flatnonzero(ok), med[ok])
    med = cv2.GaussianBlur(med.astype(np.float32).reshape(-1, 1), (1, 9), 2)[:, 0]
    z = z - np.interp(r / 2 - 0.5, np.arange(len(med)), med).astype(np.float32)
    m = (alive & (r > disk_px)).astype(np.float32)
    big = lambda v, s: cv2.GaussianBlur(v, (0, 0), s)
    z = (z - big(z * m, 24) / np.maximum(big(m, 24), 1e-3)) * m
    sd = np.sqrt(big(z * z, 24) / np.maximum(big(m, 24), 1e-3))
    trust = np.clip(1.3 * (1 - noise2 / np.maximum(sd * sd, 1e-12)) - 0.3, 0, 1)      # share of the contrast that is not noise
    z = np.clip(z / np.maximum(sd, 1e-6), -2.5, 2.5) * m * trust
    return z, m * (trust > 0.05)


def _profiles(z, m, beam, n_theta: int):
    """Projections along the line direction. Rows: theta; columns: rho."""
    h, w = z.shape
    L = int(np.ceil(np.hypot(h, w)))
    L += L % 2 == 0
    c = L // 2
    P, N = np.zeros((n_theta, L), np.float32), np.zeros((n_theta, L), np.float32)
    for i in range(n_theta):
        t = np.pi * i / n_theta
        co, si = np.cos(t), np.sin(t)
        M = np.array([[co, -si, beam[0] + (-co * c + si * c)], [si, co, beam[1] + (-si * c - co * c)]], np.float32)
        f = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        P[i], N[i] = cv2.warpAffine(z, M, (L, L), flags=f).sum(0), cv2.warpAffine(m, M, (L, L), flags=f).sum(0)
    return P, N, c


def detect_bands(img, beam, n_theta: int = 180, widths=(6, 8, 10, 13, 16, 20, 25), max_bands: int = 14, min_snr: float = 4.5,
                 disk_px: float = 40.0) -> tuple[list[Band], np.ndarray]:
    z, m = flatten(img, beam, disk_px)
    P, N, c = _profiles(z, m, beam, n_theta)
    L = P.shape[1]
    cs = lambda v: np.concatenate([np.zeros((n_theta, 1)), np.cumsum(v, 1)], 1)
    CP, CN = cs(P), cs(N)
    rho = np.arange(L) - c
    best, bw = np.full(P.shape, -np.inf), np.zeros(P.shape)
    for wd in widths:
        a, f = wd / 2, max(3, wd / 2)
        idx = lambda off: np.clip(np.rint(np.arange(L) + off + 0.5).astype(int), 0, L)
        box = lambda C, lo, hi: C[:, idx(hi)] - C[:, idx(lo)]
        nin, nl, nr = box(CN, -a, a), box(CN, -a - f, -a), box(CN, a, a + f)
        ok = (nin > 60 * wd / 2) & (np.minimum(nl, nr) > 0.3 * 60 * f / 2)
        with np.errstate(all="ignore"):
            d = box(CP, -a, a) / nin - 0.5 * (box(CP, -a - f, -a) / nl + box(CP, a, a + f) / nr)
            s = np.where(ok, d / np.sqrt(1 / nin + 0.25 / nl + 0.25 / nr), np.nan)
        v = s[np.isfinite(s)]
        if v.size < 100:
            continue
        s = np.nan_to_num(s / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9), nan=-np.inf)   # against random strips
        k = s > best
        best[k], bw[k] = s[k], wd
    out: list[Band] = []
    S = best.copy()
    for _ in range(4 * max_bands):
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] < min_snr or len(out) >= max_bands:
            break
        t, r, wd = np.pi * i / n_theta, float(rho[j]), bw[i, j]
        dth = (np.arange(n_theta) - i + n_theta // 2) % n_theta - n_theta // 2          # remove the same strip under nearby angles
        flip = np.where(np.arange(n_theta) - i == dth, 1, -1)
        kill = (np.abs(dth)[:, None] <= max(3, n_theta * 5 // 180)) & (np.abs(rho[None] * flip[:, None] - r) < max(9, wd))
        snr = float(S[i, j])
        S[kill] = -np.inf
        b = _refine(z, m, beam, t, r, wd, snr)
        if b is not None and not any(_same(b, q) for q in out):
            out.append(b)
    return out, z


def _same(a: Band, b: Band) -> bool:
    d = (a.theta - b.theta + np.pi / 2) % np.pi - np.pi / 2
    s = 1 if abs(a.theta - b.theta) < np.pi / 2 else -1
    return abs(d) < np.radians(4) and abs(a.rho - s * b.rho) < 8


def _refine(z, m, beam, t, r, wd, snr, seg: int = 24, half: int = 40):
    """Follow the strip in short segments, fit a line through the segment centres. Gives the covariance and the edges."""
    h, w = z.shape
    L = int(np.hypot(h, w))
    co, si = np.cos(t), np.sin(t)
    u, v = np.meshgrid(np.arange(-half, half + 1), np.arange(-L // 2, L // 2), indexing="xy")
    X = (beam[0] + co * (r + u) - si * v).astype(np.float32)
    Y = (beam[1] + si * (r + u) + co * v).astype(np.float32)
    S, M = cv2.remap(z, X, Y, 1), cv2.remap(m, X, Y, 1)
    n = S.shape[0] // seg
    p, q = S[: n * seg].reshape(n, seg, -1).sum(1), M[: n * seg].reshape(n, seg, -1).sum(1)
    prof = np.where(q > 0.4 * seg, p / np.maximum(q, 1), np.nan)
    pos = (np.arange(n) + 0.5) * seg - L // 2
    good = np.isfinite(prof[:, half - int(wd): half + int(wd) + 1]).all(1)
    if good.sum() < 4:
        return None
    prof, pos = np.nan_to_num(prof[good]), pos[good]
    k = np.arange(-int(wd), int(wd) + 1)
    tpl = np.where(np.abs(k) <= wd / 2, 1.0, 0.0)
    tpl -= tpl.mean()
    lag = np.arange(-5, 6)
    C = np.array([[np.dot(row[half + g - int(wd): half + g + int(wd) + 1], tpl) for g in lag] for row in prof])
    cen = []                                                       # segment centres, each from itself and its neighbours
    sm = C + 0.5 * (np.roll(C, 1, 0) + np.roll(C, -1, 0))
    for c_ in sm:
        j = int(np.clip(np.argmax(c_), 1, len(lag) - 2))
        d2 = c_[j - 1] - 2 * c_[j] + c_[j + 1]
        cen.append(lag[j] + (0.5 * (c_[j - 1] - c_[j + 1]) / d2 if d2 < 0 else 0.0))
    cen = np.clip(np.array(cen), -5, 5)
    wt = np.clip(sm.max(1), 0, None) + 1e-6
    A = np.stack([pos, np.ones_like(pos)], 1)
    W = wt.copy()
    for _ in range(6):                                             # Huber-type reweighting
        x = np.linalg.lstsq(A * np.sqrt(W)[:, None], cen * np.sqrt(W), rcond=None)[0]
        e = cen - A @ x
        s = 1.4826 * np.median(np.abs(e)) + 0.15
        W = wt * np.minimum(1, 1.5 * s / np.maximum(np.abs(e), 1e-9))
    # offset = x0 * pos + x1  ->  small turn of the line. Segment centres share neighbours: factor 2 fewer degrees of freedom
    cv = np.linalg.inv((A * W[:, None]).T @ A) * np.sum(W * e * e) / max(len(pos) / 2 - 2, 1)
    cv += np.diag([0.1 / L, 0.15]) ** 2
    t2, r2 = t - np.arctan(x[0]), (r + x[1]) * np.cos(np.arctan(x[0]))
    if not 0 <= t2 < np.pi:
        t2, r2 = t2 % np.pi, -r2
    flipc = np.array([[1, 0], [0, 1]]) if r2 * r >= 0 else np.diag([1, -1])
    T = np.array([[-1.0, 0], [0, 1.0]]) @ flipc
    mean = np.average(prof, 0, weights=wt)
    g = np.gradient(cv2.GaussianBlur(mean.astype(np.float32).reshape(1, -1), (0, 0), 0.8)[0])
    i0 = half + int(round(x[1]))
    reach = int(min(wd, half - 10))
    lz, rz = slice(max(0, i0 - reach), i0), slice(i0 + 1, i0 + reach + 1)
    eL, eR = lz.start + int(np.argmax(g[lz])), rz.start + int(np.argmin(g[rz]))
    sharp = min(g[eL], -g[eR]) / (np.std(g) + 1e-9)
    width = float(eR - eL) if sharp > 0.7 else float("nan")
    return Band(float(t2), float(r2), width, snr, T @ cv @ T.T, 1.2 if np.isfinite(width) else float("nan"),
                float(np.average(pos, weights=wt)), float(np.ptp(pos)))
