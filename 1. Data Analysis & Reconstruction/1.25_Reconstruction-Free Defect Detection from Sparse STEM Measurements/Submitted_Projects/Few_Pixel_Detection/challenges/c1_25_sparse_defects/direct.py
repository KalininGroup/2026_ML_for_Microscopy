"""Defects straight from the observed pixels. 1. Lattice from the pixels. 2. Least squares picture of the perfect crystal: one cell (harmonics of the
lattice) times a slow brightness, with a slow distortion. 3. At every selenium site, how much of a vacancy's shadow the residuals show:
log likelihood ratio of 'vacancy' against 'no vacancy', which by itself says little where few pixels were observed."""
import numpy as np
from crystal import *

HARM = np.array([(h, k) for h in range(-4, 5) for k in range(-4, 5) if (h, k) > (0, 0) and h * h + k * k - h * k <= 13])


def phases(p, G, u=None, K=4):
    f = p @ G.T
    return f if u is None else f + low(p, K) @ u


def perfect(p, v, G, K=4, rounds=3):
    """Returns a function giving the perfect crystal at any pixel, and the distortion."""
    n = len(v); B = low(p, K); reg = 1e-3; u = np.zeros((B.shape[1], 2)); q = slice(None, None, max(1, n // 150000)); pq, vq, Bq = p[q].astype(float), v[q].astype(np.float64), B[q]
    gain = np.ones(len(vq)); s0 = None
    for it in range(rounds):
        f = phases(pq, G, u, K); X = np.concatenate([np.ones((len(f), 1)), *(lambda a: (np.cos(a), np.sin(a)))(2 * np.pi * f @ HARM.T)], 1)
        A = X * gain[:, None]; c = np.linalg.solve(A.T @ A + reg * len(f) * np.eye(A.shape[1]), A.T @ vq); m = X @ c      # cell
        A = Bq * m[:, None]; g = np.linalg.solve(A.T @ A + reg * len(f) * np.eye(A.shape[1]) * m.mean() ** 2, A.T @ vq + reg * len(f) * m.mean() ** 2 * np.eye(A.shape[1])[0]); gain = Bq @ g
        a = 2 * np.pi * f @ HARM.T; k = len(HARM); J = [((-np.sin(a) * c[1:k+1] + np.cos(a) * c[k+1:]) @ (2 * np.pi * HARM[:, j])) * gain for j in (0, 1)]   # distortion
        A = np.concatenate([Bq * J[0][:, None], Bq * J[1][:, None]], 1); w = (A ** 2).mean(); d = np.linalg.solve(A.T @ A + .02 * w * len(f) * np.eye(A.shape[1]), A.T @ (vq - m * gain)); u = u + d.reshape(2, -1).T
    def model(P):
        out = np.empty(len(P))
        for s in range(0, len(P), 200000):
            Q = P[s:s + 200000].astype(float); a = 2 * np.pi * phases(Q, G, u, K) @ HARM.T; out[s:s + 200000] = (c[0] + np.cos(a) @ c[1:k+1] + np.sin(a) @ c[k+1:]) * (low(Q, K) @ g)
        return out
    model.parts = c, g, u, G, K
    # selenium = the weaker of the two maxima of the cell
    H = 60; t = np.stack(np.meshgrid(np.arange(H) / H, np.arange(H) / H, indexing="ij"), -1).reshape(-1, 2); a = 2 * np.pi * t @ HARM.T; cell = (c[0] + np.cos(a) @ c[1:k+1] + np.sin(a) @ c[k+1:]).reshape(H, H)
    top = [x for x in np.argwhere(cell == np.max([np.roll(cell, (i, j), (0, 1)) for i in range(-8, 9, 2) for j in range(-8, 9, 2)], 0))]; top.sort(key=lambda x: -cell[tuple(x)]); w = top[0] / H
    cand = [w + s for s in (np.array([1, 1]) / 3, np.array([2, 2]) / 3)]; hv = [cell[tuple((np.round(q * H).astype(int)) % H)] for q in cand]; se = cand[int(np.argmax(hv))] % 1
    return model, u, se, w


def sites(G, u, o, K=4, margin=3):
    """Pixel positions of the sites with cell phase o."""
    A = np.linalg.inv(G).T; r = np.arange(-140, 141); S = np.stack(np.meshgrid(r, r, indexing="ij"), -1).reshape(-1, 2) + o; x = S @ A; x = x[((x > -20) & (x < N + 20)).all(1)]; s = np.linalg.solve(A.T, x.T).T
    for _ in range(3): x = (s - low(np.clip(x, 0, N - 1), K) @ u) @ A
    return x[((x > margin) & (x < N - 1 - margin)).all(1)]


def around(x, R=7):
    """Pixels within R of each site, and their distances."""
    o = np.array([(a, b) for a in range(-R - 1, R + 2) for b in range(-R - 1, R + 2)]); q = x.round().astype(int)[:, None] + o[None]; d = np.linalg.norm(q - x[:, None], axis=2); return q, d, (d <= R) & ((q >= 0) & (q < N)).all(2)


SHADOW = dict(width=2.7, mean=1., sd=.3, sd0=.25, noise=1., depth=1., prior=.035)      # replaced by calibrate.py values (development images)


def evidence(I, M, x, par, Mod):
    """Depth of the shadow at each site (1 = typical vacancy), its error, and the log odds of a vacancy."""
    q, d, ok = around(x); r, c = np.clip(q[..., 0], 0, N - 1), np.clip(q[..., 1], 0, N - 1); ok = ok & M[r, c]; res = np.where(ok, I[r, c] - Mod[r, c], 0)
    k = -par["depth"] * np.exp(-d ** 2 / 2 / par["width"] ** 2) * ok; s = (k ** 2).sum(1); a = (k * res).sum(1) / np.maximum(s, 1e-9); e2 = par["noise"] ** 2 / np.maximum(s, 1e-9)
    z = np.minimum(a, par["mean"])               # a shadow deeper than typical is not evidence against a vacancy
    v1, v0 = par["sd"] ** 2 + e2, par["sd0"] ** 2 + e2
    return a, e2 ** .5, -(z - par["mean"]) ** 2 / 2 / v1 - .5 * np.log(v1) + z ** 2 / 2 / v0 + .5 * np.log(v0) + np.log(par["prior"] / (1 - par["prior"]))


def detect(I, M, par):
    p = np.argwhere(M); v = I[M]; G = lattice(p, v); model, u, se, w = perfect(p, v, G); x = sites(G, u, se); q, d, ok = around(x); need = np.zeros((N, N), bool); k = ok; need[q[..., 0][k], q[..., 1][k]] = 1; need &= M
    Mod = np.zeros((N, N)); P = np.argwhere(need); Mod[need] = model(P); a, e, l = evidence(I, M, x, par, Mod); return x, a, e, l, dict(G=G, u=u, se=se, w=w, model=model)


def match(x, d, tol=5.):
    """Each annotated defect to the nearest candidate within tol pixels (about a third of a cell), one to one. Returns hit index per candidate (-1 none)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    out = -np.ones(len(x), int)
    if len(x) and len(d):
        C = cdist(x, d); i, j = linear_sum_assignment(np.where(C <= tol, C, 1e3)); k = C[i, j] <= tol; out[i[k]] = j[k]
    return out
