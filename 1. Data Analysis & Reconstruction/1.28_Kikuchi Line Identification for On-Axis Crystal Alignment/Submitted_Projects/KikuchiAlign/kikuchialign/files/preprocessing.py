"""Noise model, beam centre, radial profile and display helpers."""
from __future__ import annotations

import cv2
import numpy as np



def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a
    return cv2.GaussianBlur(a, (0, 0), float(sigma), borderType=cv2.BORDER_REFLECT)


def clean(data: np.ndarray) -> np.ndarray:
    """float32 copy with non-finite pixels replaced by the median."""
    a = np.asarray(data, dtype=np.float32).copy()
    bad = ~np.isfinite(a)
    if bad.any():
        a[bad] = np.median(a[~bad]) if (~bad).any() else 0
    return a


def _clipped_var(d: np.ndarray) -> float:
    """Variance after clipping 4-sigma outliers. Works for discrete low counts, unlike the MAD."""
    for _ in range(3):
        sd = d.std()
        if sd == 0:
            return 0.0
        d = d[np.abs(d) < 4 * sd]
    return float(d.var())


def _noise_by_level(a: np.ndarray, level: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(level, variance) pairs from second differences, which cancel local slopes."""
    d = (a[:, :-2] - 2 * a[:, 1:-1] + a[:, 2:]) / np.sqrt(6)
    ok = valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:]
    d, m = d[ok], level[:, 1:-1][ok]
    order = np.argsort(m)
    d, m = d[order], m[order]
    xs, vs, i, n = [], [], 0, len(m)
    size = max(n // 8, 400)             # large bins for the dim bulk, smaller for the bright tail
    while n - i >= 200:
        j = min(n, i + size)
        xs.append(float(m[i:j].mean())); vs.append(_clipped_var(d[i:j]))
        i, size = j, max((n - j) // 4, 200)
    return np.array(xs), np.array(vs)


def estimate_noise(a: np.ndarray, valid: np.ndarray) -> tuple[float, float]:
    """Fit var = gain*I + b, minimising RELATIVE error so that dim regions count too."""
    xs, vs = _noise_by_level(a, blur(a, 1.5), valid)
    pos = vs > 0
    if pos.sum() < 3:
        return 0.0, max(float(np.var(a[valid])), 1e-6)
    xs, vs = np.clip(xs[pos], 0, None), vs[pos]
    from scipy.optimize import nnls
    (gain, b), _ = nnls(np.c_[xs / vs, 1 / vs], np.ones(len(xs)))
    return float(gain), max(float(b), float(vs.min()) * 0.02, 1e-9)


def find_beam_center(a: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float]:
    """Centre of the transmitted disk.

    Off the zone axis, bright Kikuchi bands merge with part of the disk rim. The
    search is therefore Hough-like: each azimuth gives at most one capped vote for
    a sharp inward step, so a clean arc wins and bright streaks cannot outvote it.
    """
    v = np.ones(a.shape, bool) if valid is None else valid
    h, w = a.shape
    s = blur(np.where(v, a, np.median(a[v])), max(1.2, min(a.shape) / 400))
    lo, hi = np.percentile(s[v], 20), np.percentile(s[v], 99.9)
    q = np.sqrt(np.clip(s - lo, 0, None))
    mask = ((q > 0.5 * np.sqrt(max(hi - lo, 1e-9))) & v).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return (w - 1) / 2, (h - 1) / 2
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    blob = cv2.copyMakeBorder((lab == k).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    dt = cv2.distanceTransform(blob, cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(dt > 0.8 * dt.max())
    cx, cy, r0 = float(xs.mean()), float(ys.mean()), float(dt.max())
    if r0 < 4:
        return cx, cy
    lg = np.log(np.clip(s - lo, 0, None) + 0.1 * (hi - lo)).astype(np.float32)
    gx, gy = cv2.Sobel(lg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lg, cv2.CV_32F, 0, 1, ksize=3)
    ang = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)

    gm = np.hypot(gx, gy)
    near = _radius_map(a.shape, (cx, cy)) < 2 * r0
    cap = float(np.percentile(gm[near & v], 90)) if (near & v).any() else float(gm.max())

    def score(x, y, r):
        x, y, r = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(r)
        px = (x[:, None] + r[:, None] * ca).astype(np.float32)
        py = (y[:, None] + r[:, None] * sa).astype(np.float32)
        g = -(cv2.remap(gx, px, py, cv2.INTER_LINEAR) * ca + cv2.remap(gy, px, py, cv2.INTER_LINEAR) * sa)
        return np.clip(g, -0.2 * cap, cap).mean(axis=1)

    reach, best = 0.8 * r0 + 2, (cx, cy, r0)
    step = max(1.0, r0 / 10)
    for _ in range(5):
        o = np.arange(-reach, reach + 1e-6, step)
        rr = best[2] + np.arange(-max(reach, 2 * step), max(reach, 2 * step) + 1e-6, step)
        rr = rr[rr > 3]
        X, Y, R = np.meshgrid(best[0] + o, best[1] + o, rr, indexing="ij")
        X, Y, R = X.ravel(), Y.ravel(), R.ravel()
        sc = np.concatenate([score(X[i:i + 20000], Y[i:i + 20000], R[i:i + 20000]) for i in range(0, len(X), 20000)])
        i = int(np.argmax(sc))
        best = (X[i], Y[i], R[i])
        reach, step = 1.5 * step, step / 2.5
        if step < 0.3:
            break
    x, y, r = map(float, best)
    starts = [(x, y, r), (x, y, 1.15 * r), (x, y, 1.3 * r), (x, y, 0.87 * r), (cx, cy, r), (cx, cy, r0)]
    fits = [_refine_circle(gx, gy, *st) for st in starts]
    x, y, _, _ = max(fits, key=lambda f: f[3])
    return x, y


def _refine_circle(gx, gy, x, y, r) -> tuple[float, float, float, int]:
    """RANSAC circle through the sharpest rim point at each azimuth, then least squares."""
    ang = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    rng = np.random.default_rng(0)
    reach, votes = 0.25 * r + 2, 0
    for _ in range(6):
        rr = np.arange(max(1.0, r - reach), r + reach, 0.25)
        dx, dy = np.outer(rr, np.cos(ang)), np.outer(rr, np.sin(ang))
        px, py = (x + dx).astype(np.float32), (y + dy).astype(np.float32)
        g = -(cv2.remap(gx, px, py, cv2.INTER_LINEAR) * np.cos(ang) + cv2.remap(gy, px, py, cv2.INTER_LINEAR) * np.sin(ang))
        k = np.argmax(g, axis=0)
        j = np.arange(len(ang))
        ok = (k > 0) & (k < len(rr) - 1) & (g[k, j] > 0)
        if ok.sum() < 30:
            break
        X, Y = px[k, j][ok].astype(float), py[k, j][ok].astype(float)
        A, b = np.c_[2 * X, 2 * Y, np.ones(len(X))], X * X + Y * Y
        best_in = None
        for _ in range(300):
            i = rng.choice(len(X), 3, replace=False)
            try:
                s = np.linalg.solve(A[i], b[i])
            except np.linalg.LinAlgError:
                continue
            rad2 = s[2] + s[0] ** 2 + s[1] ** 2
            if rad2 <= 0 or abs(np.sqrt(rad2) - r) > reach or np.hypot(s[0] - x, s[1] - y) > reach:
                continue
            inl = np.abs(np.hypot(X - s[0], Y - s[1]) - np.sqrt(rad2)) < 0.7
            if best_in is None or inl.sum() > best_in.sum():
                best_in = inl
        if best_in is None or best_in.sum() < 25:
            break
        s = np.linalg.lstsq(A[best_in], b[best_in], rcond=None)[0]
        nr = float(np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 1)))
        move, votes = np.hypot(s[0] - x, s[1] - y), int(best_in.sum())
        x, y, r = float(s[0]), float(s[1]), nr
        reach = max(3.0, reach * 0.6)
        if move < 0.05:
            break
    return x, y, r, votes


def _radius_map(shape, c) -> np.ndarray:
    y, x = np.indices(shape, dtype=np.float32)
    return np.hypot(x - c[0], y - c[1])


def radial_median(a: np.ndarray, valid: np.ndarray, c) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthal median profile on integer radii, and the radius map."""
    r = _radius_map(a.shape, c)
    ri = np.round(r).astype(np.int32)
    n = int(ri.max()) + 1
    order = np.argsort(ri[valid], kind="stable")
    rs, vs = ri[valid][order], a[valid][order]
    cut = np.searchsorted(rs, np.arange(n + 1))
    prof = np.full(n, np.nan, np.float32)
    for k in range(n):
        if cut[k + 1] - cut[k] >= 6:
            prof[k] = np.median(vs[cut[k]:cut[k + 1]])
    ok = np.isfinite(prof)
    if not ok.any():
        return np.zeros(n, np.float32), r
    return np.interp(np.arange(n), np.nonzero(ok)[0], prof[ok]).astype(np.float32), r


def to_uint8(a: np.ndarray, lo: float = 1.0, hi: float = 99.5, valid: np.ndarray | None = None) -> np.ndarray:
    ref = a[valid] if valid is not None and valid.any() else a
    ref = ref[np.isfinite(ref)]
    if ref.size == 0:
        return np.zeros(a.shape, np.uint8)
    l, u = np.percentile(ref, [lo, hi])
    if u <= l:
        l, u = float(ref.min()), float(ref.max()) + 1e-9
    return (np.clip((np.nan_to_num(a) - l) / (u - l), 0, 1) * 255).astype(np.uint8)


def display_original(data: np.ndarray, log: bool = True) -> np.ndarray:
    """8-bit view of the untouched data. The log only affects the picture."""
    a = clean(data)
    if log:
        base = np.percentile(a, 5)
        span = max(np.percentile(a, 99.9) - base, 1e-9)
        a = np.log1p(np.clip(a - base, 0, None) / span * 300)
    return to_uint8(a, 0.5, 99.95)
