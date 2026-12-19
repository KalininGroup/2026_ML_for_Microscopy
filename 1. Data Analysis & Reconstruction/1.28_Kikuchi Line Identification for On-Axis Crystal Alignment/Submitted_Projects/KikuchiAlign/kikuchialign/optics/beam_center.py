"""Centre of the transmitted disk.

The half-maximum centroid is pulled sideways when excited diffraction disks touch the transmitted one. Here every edge
pixel votes for a centre one radius inwards along its brightness gradient. Touching neighbours spoil only their part of
the rim. The radius comes from the image or, better, from the convergence angle.
"""
from __future__ import annotations

import cv2
import numpy as np


def centroid(img, level: float = 0.5) -> np.ndarray:
    """Plain half-maximum centroid of the brightest blob (column, row). Fine for isolated disks."""
    a = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), 1.2)
    lo, hi = np.percentile(a, 20), np.percentile(a, 99.9)
    if hi <= lo:
        raise ValueError("The image has no bright transmitted disk.")
    peak = np.unravel_index(np.argmax(cv2.GaussianBlur(a, (0, 0), 6)), a.shape)
    n, lab, st, cen = cv2.connectedComponentsWithStats((a > lo + level * (hi - lo)).astype(np.uint8))
    if n < 2:
        raise ValueError("The image has no bright transmitted disk.")
    return cen[lab[peak] if lab[peak] else 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]


def find_beam_center(img, radius_px: float | None = None) -> tuple[np.ndarray, float, float]:
    """(column, row), sigma, radius. sigma is the bootstrap spread over the rim plus 0.2 px."""
    c0 = centroid(img)
    a = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), 1.0)
    lo, hi = np.percentile(a, 20), np.percentile(a, 99.9)
    a = np.minimum(a, hi)                                            # brighter neighbours must not outvote the rim
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
    g = np.hypot(gx, gy)
    y, x = np.mgrid[: a.shape[0], : a.shape[1]]
    area = float((a > lo + 0.5 * (hi - lo)).sum())
    r_guess = radius_px or max(4.0, np.sqrt(area / np.pi))
    near = np.hypot(x - c0[0], y - c0[1]) < 2.2 * r_guess + 8
    k = near & (g > 0.35 * g[near].max())
    ex, ey, ux, uy = x[k], y[k], gx[k] / g[k], gy[k] / g[k]          # unit vectors point to the bright side
    radii = [radius_px] if radius_px else np.arange(0.55 * r_guess, 1.15 * r_guess + 1, 0.5)
    best = None
    for r in radii:
        vx, vy = ex + r * ux, ey + r * uy
        H, bx, by = np.histogram2d(vx, vy, bins=[np.arange(c0[0] - r_guess - 4, c0[0] + r_guess + 4), np.arange(c0[1] - r_guess - 4, c0[1] + r_guess + 4)])
        H = cv2.GaussianBlur(H.astype(np.float32), (0, 0), 1.0)
        cx, cy = np.meshgrid(bx[:-1] + 0.5, by[:-1] + 0.5, indexing="ij")
        H = H / r * np.exp(-0.5 * (np.hypot(cx - c0[0], cy - c0[1]) / (0.6 * r_guess)) ** 2)
        i, j = np.unravel_index(np.argmax(H), H.shape)
        if best is None or H[i, j] > best[0]:
            best = (H[i, j], np.array([cx[i, j], cy[i, j]]), r)
    _, c, r = best
    for _ in range(15):                                              # robust circle fit to the rim pixels that agree
        d = np.hypot(ex - c[0], ey - c[1])
        inward = ((c[0] - ex) * ux + (c[1] - ey) * uy) / np.maximum(d, 1e-9)
        m = (np.abs(d - r) < 2.5) & (inward > 0.85)
        if m.sum() < 12:
            return c0, 3.0, float(r)
        A = np.stack([(ex[m] - c[0]) / d[m], (ey[m] - c[1]) / d[m], np.ones(m.sum())], 1)
        if radius_px:
            A = A[:, :2]
        q = np.linalg.lstsq(A, d[m] - r, rcond=None)[0]
        c, r = c + q[:2], r + (0 if radius_px else q[2])
    ang = np.arctan2(ey[m] - c[1], ex[m] - c[0])
    res, rng, b = d[m] - r, np.random.default_rng(0), []
    for _ in range(40):                                              # whole sectors, because neighbouring pixels are not independent
        s = rng.integers(0, 12, 12)
        idx = np.concatenate([np.flatnonzero(((ang + np.pi) // (np.pi / 6)).astype(int) == v) for v in s])
        if len(idx) > 10:
            b.append(np.linalg.lstsq(A[idx], res[idx], rcond=None)[0][:2])
    b = np.array(b)
    return c, float(np.hypot(0.2, np.median(np.abs(b - np.median(b, 0))) * 1.4826 * 1.41)), float(r)
