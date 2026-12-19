"""Per-image lattice regression. No metadata or labels at inference."""

import numpy as np
from scipy.spatial.distance import cdist


def lattice(P, model="periodic"):
    core = (P.min(1) > 6) & (P.max(1) < 249)
    X = P[core]
    if len(X) < 40:
        return P, "few"
    # Identify the most repeated translation near one in-plane period.
    a, b = np.triu_indices(len(X), 1)
    v = X[a] - X[b]
    h = v[(np.abs(np.linalg.norm(v, axis=1) - 34.75) < 2.4)]
    if len(h) < 15:
        return P, "pitch"
    h = np.vstack([h, -h])
    votes = (cdist(h, h) < 1.9).sum(1)
    t = h[np.argmax(votes)]
    for _ in range(3):
        cluster = h[np.linalg.norm(h - t, axis=1) < 2.4]
        t = np.median(cluster, axis=0)
    u = t / np.linalg.norm(t)
    n = np.array([-u[1], u[0]])
    # Refine axis on within-row repeats over the full field.
    for _ in range(2):
        y = X @ n
        order = np.argsort(y)
        rows = np.split(order, np.where(np.diff(y[order]) > 6)[0] + 1)
        if len(rows) < 8 or len(rows) > 22:
            return P, "axis"
        A = np.vstack([X[r] - X[r].mean(0) for r in rows])
        u2 = np.linalg.svd(A, full_matrices=False)[2][0]
        u = u2 * np.sign(u2 @ u)
        n = np.array([-u[1], u[0]])
    yy = np.array([np.median(X[r] @ n) for r in rows])
    gaps = np.diff(yy)
    # A missing row on an extreme corner can invalidate the fit. Return original coordinates on failure.
    target = np.array([13.5, 18.5, 18.5, 13.5, 27.0])
    cost = [
        np.mean(abs(gaps - target[(np.arange(len(gaps)) + phase) % 5]))
        for phase in range(5)
    ]
    if min(cost) > 2:
        return P, "phase"
    row = np.argmin(abs((P @ n)[:, None] - yy), axis=1)
    m = row + np.argmin(cost)
    q, l = np.divmod(m, 5)
    x = P @ u / np.linalg.norm(t) + m / 3
    x0 = np.angle(np.exp(2j * np.pi * x[core]).mean()) / (2 * np.pi)
    col = np.round(x - x0) - m / 3
    if model == "rows":
        H = np.column_stack([col, np.eye(len(rows))[row]])
    elif model == "periodic":
        H = np.column_stack([col, q, np.eye(5)[l]])
    elif model == "symmetric":
        H = np.column_stack(
            [
                col,
                q,
                np.ones(len(P)),
                np.sign(l - 2) * (abs(l - 2) == 2),
                np.sign(l - 2) * (abs(l - 2) == 1),
            ]
        )
    else:
        raise ValueError(model)
    weights = core.astype(float)
    for _ in range(3):
        W = weights[:, None] ** 0.5
        fit = H @ np.linalg.lstsq(H * W, P * W, rcond=None)[0]
        residual = np.linalg.norm(P - fit, axis=1)
        weights = core * np.minimum(1, 0.8 / np.maximum(residual, 0.001))
    if np.median(residual[core]) > 1.3:
        return P, "residual"
    return np.where((residual < 2.8)[:, None], fit, P), "ok"
