"""Visible surface of fitted spheres on a flat substrate (only what tilts 0/30/60 deg and 8 rotations can see)."""
import numpy as np
from cams import STAGE_R_SIGN


def surface(sph, z0, roi, tau, occluders=None, grid=0.4, margin=0.9):
    step = 0.3 * tau
    half = roi / 2
    parts = []
    for x, y, z, r in sph:
        n = int(4 * np.pi * r * r / step ** 2)
        i = np.arange(n) + 0.5
        w = 1 - 2 * i / n
        ph = i * np.pi * (3 - np.sqrt(5))
        parts.append(np.array([x, y, z]) + r * np.stack([np.sqrt(1 - w * w) * np.cos(ph), np.sqrt(1 - w * w) * np.sin(ph), w], 1))
    g = np.arange(-0.54 * roi, 0.54 * roi, step)
    gx, gy = np.meshgrid(g, g)
    parts.append(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z0)]))
    S = np.concatenate(parts)
    keep = S[:, 2] >= z0 - 1e-4
    for x, y, z, r in sph:
        keep &= (S[:, 0] - x) ** 2 + (S[:, 1] - y) ** 2 + (S[:, 2] - z) ** 2 > (r - 0.2 * tau) ** 2
    S = S[keep]
    A = S if occluders is None else np.concatenate([S, occluders])
    seen = np.zeros(len(S), bool)
    for tilt in (0, 30, 60):
        for rot in range(0, 360, 45):
            t, a = np.radians(tilt), np.radians(STAGE_R_SIGN * rot)
            Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
            q = A @ (Rx @ Rz).T
            ij = np.floor(q[:, :2] / (grid * tau)).astype(np.int64)
            ij -= ij.min(0)
            key = ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1]
            top = np.full(key.max() + 1, -1e9)
            np.maximum.at(top, key, q[:, 2])
            seen |= q[:len(S), 2] >= top[key[:len(S)]] - margin * tau
    return S[seen & (np.abs(S[:, 0]) <= half) & (np.abs(S[:, 1]) <= half)]


def explained(P, sph, z0, tau):
    """Shares of the cloud above the substrate that lie within 1.5 tau / 3 tau of a sphere surface."""
    Q = P[P[:, 2] > z0 + 3 * tau]
    if not len(sph) or not len(Q):
        return 0.0, 0.0
    Q = Q[::max(len(Q) // 60000, 1)]
    d = np.full(len(Q), np.inf)
    for x, y, z, r in sph:
        d = np.minimum(d, np.abs(np.sqrt((Q[:, 0] - x) ** 2 + (Q[:, 1] - y) ** 2 + (Q[:, 2] - z) ** 2) - r))
    return float(np.mean(d < 1.5 * tau)), float(np.mean(d < 3 * tau))
