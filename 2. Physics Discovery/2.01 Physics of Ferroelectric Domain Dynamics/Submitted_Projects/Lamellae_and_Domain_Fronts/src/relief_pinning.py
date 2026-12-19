"""Does the front stall at steep relief? Advance probability on the steepest 20% vs the flattest 50% of front pixels,
at matched local shape, with block bootstrap and 200 shifted-topography controls."""

import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.ndimage import gaussian_filter as gf
from scipy.ndimage import median_filter as mf
from scipy.ndimage import uniform_filter as uf

from front_model import steps


def prep(X):
    C = np.stack([mf((gf(x, 0.7) > 0).astype(np.uint8), 3) for x in X]).astype(int)
    if C[0].mean() < C[-1].mean():
        C = 1 - C
    return steps(C)[0], C


z = np.load("HH_cor.npz")
d = np.load("CC_raw.npz")
data = {
    "HH": (z["X"], z["H"].mean(0), z["t"], 10000 / 256, z["V"]),
    "CC": (d["X"][:39], d["H"][:39].mean(0) * 1e9, d["t"][:39] / 60, 15.625, d["V"][:39]),
}
for nm, (X, H, t, px, V) in data.items():
    S, C = prep(X)
    n = len(S)
    B = np.ones(S[0].shape, bool)
    B[:6] = B[-6:] = 0
    B[:, :6] = B[:, -6:] = 0
    print("=====", nm)
    # 1 does the front stop at relief edges? edge strength = |grad height| percentile
    G = []
    for i in range(n - 1):
        s = S[i]
        m = s & B & (edt(s) <= 1)
        yy, xx = np.where(m)
        G.append(np.c_[uf(s.astype(float), 11)[m], ~S[i + 1][m], yy, xx])
    G = np.concatenate(G)
    y = G[:, 1]
    Y = G[:, 2].astype(int)
    Xx = G[:, 3].astype(int)
    q = np.quantile(G[:, 0], np.linspace(0, 1, 7))
    q[-1] += 1
    bn = np.digitize(G[:, 0], q) - 1

    def edge(h):
        g = np.hypot(*np.gradient(gf(h, 1)))
        return g[Y, Xx]

    def ratio(g, ix=slice(None)):
        g, yy, b = g[ix], y[ix], bn[ix]
        hi = g > np.quantile(g, 0.8)
        lo = g < np.quantile(g, 0.5)
        u = v = 0
        for k in range(6):
            a = hi & (b == k)
            c = lo & (b == k)
            if a.sum() < 20 or c.sum() < 20:
                continue
            w = a.sum() * c.sum() / (a.sum() + c.sum())
            u += w * yy[a].mean()
            v += w * yy[c].mean()
        return u / v

    g = edge(H)
    r = np.random.default_rng(0)
    b = (Y // 24) * 100 + Xx // 24
    U = np.unique(b)
    ix = {k: np.where(b == k)[0] for k in U}
    bs = [ratio(g, np.concatenate([ix[k] for k in r.choice(U, len(U))])) for _ in range(200)]
    nl = [ratio(edge(np.roll(H, r.integers(40, 200, 2), (0, 1)))) for _ in range(200)]
    print(
        "advance probability, steep relief / flat relief: %.2f CI %s | shifted %s"
        % (ratio(g), np.percentile(bs, [2.5, 97.5]).round(2), np.percentile(nl, [2.5, 50, 97.5]).round(2))
    )
