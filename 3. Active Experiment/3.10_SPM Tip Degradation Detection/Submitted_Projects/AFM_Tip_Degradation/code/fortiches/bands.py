"""Empirical distribution of contact angles and chord heights per 16-line strip."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def bands(a, b, pitch):
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.shape[0] % 16
        or a.shape[1] != 1024
        or pitch not in (1, 5)
    ):
        raise ValueError
    a, b = a.astype("f"), b.astype("f")
    z = np.minimum(a, b + np.median(a - b, axis=1, keepdims=True))
    n = len(a) // 16
    feats = []

    def describe(x):
        x = x.reshape(n, -1)
        t = x.shape[1]
        pos = np.array([0, 2, 12, t // 100, t // 20, t // 4, t // 2])
        idx = np.r_[pos, t - 1 - pos[:-1]]
        feats.append(np.partition(x, idx, axis=1)[:, idx])
        feats.append(np.stack([x.mean(1), x.std(1), np.abs(x).mean(1)], 1))

    describe(a - b)
    for s in [0.0, 1.5]:
        u = z if not s else gaussian_filter1d(z, s, axis=1)
        for k in (1, 3, 8):
            l = u[:, k:-k] - u[:, : -2 * k]
            r = u[:, k:-k] - u[:, 2 * k :]
            describe(np.minimum(l, r))
            describe(l + r)
            describe(np.abs(l))
            # Bend along the slow axis, with line offsets removed
            if k < 8:
                v = u.reshape(n, 16, -1)
                w = 2 * v[:, k:-k] - v[:, : -2 * k] - v[:, 2 * k :]
                describe(w - w.mean(2, keepdims=True))
    return np.arcsinh(np.column_stack(feats + [np.full(n, pitch, dtype="f")]))
