"""CC and DD show the same area. Are the lamellae equally effective under positive and negative bias?

Also: how the advance probability depends on the angle between front motion and lamellae.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import (
    distance_transform_edt as edt,
    gaussian_filter as gf,
    median_filter as mf,
    uniform_filter as uf,
)
from front_model import steps, topo


def seg(X):
    C = np.stack([mf((gf(x, 0.7) > 0).astype(np.uint8), 3) for x in X]).astype(int)
    return steps(1 - C if C[0].mean() < C[-1].mean() else C)[0]


hh, cc, dd, df = (np.load(f) for f in ("HH_cor.npz", "CC_raw.npz", "DD_raw.npz", "DD_fixed.npz"))
D = {
    "HH": (hh["X"], hh["H"].mean(0)),
    "CC": (cc["X"][:39], cc["H"][:39].mean(0) * 1e9),
    "DD": (df["X"][50:76], dd["H"][50:76].mean(0) * 1e9),
}


def front(S, H):
    tp = topo(H)
    B = np.ones(S[0].shape, bool)
    B[:6] = B[-6:] = 0
    B[:, :6] = B[:, -6:] = 0
    R = []
    for i in range(len(S) - 1):
        s = S[i].astype(float)
        m = S[i] & B & (edt(s) <= 2)
        ny, nx = np.gradient(gf(s, 2))
        ph = np.arctan2(ny, nx)
        yy, xx = np.where(m)
        R.append(np.c_[(ph - tp[2])[m], tp[3][m], uf(s, 11)[m], ~S[i + 1][m], yy, xx, np.full(m.sum(), i)])
    return np.concatenate(R)


def ratio(G, ix=None, w=None):
    g = G if ix is None else G[ix]
    a = np.cos(2 * g[:, 0]) * g[:, 1]
    q = np.quantile(g[:, 2], np.linspace(0, 1, 7))
    b = np.clip(np.searchsorted(q, g[:, 2], "right") - 1, 0, 5)
    u = v = 0
    for k in range(6):
        l = (b == k) & (a < -0.4)
        c = (b == k) & (a > 0.4)
        if l.sum() < 20 or c.sum() < 20:
            continue
        n = l.sum() * c.sum() / (l.sum() + c.sum())
        u += n * g[l, 3].mean()
        v += n * g[c, 3].mean()
    return u / v if v else np.nan


def boot(G, f, n=200):
    bl = (G[:, 4] // 24) * 100 + G[:, 5] // 24
    U = np.unique(bl)
    ix = {k: np.where(bl == k)[0] for k in U}
    r = np.random.default_rng(0)
    return np.nanpercentile(
        [f(G[np.concatenate([ix[k] for k in r.choice(U, len(U))])]) for _ in range(n)], [2.5, 97.5], axis=0
    )


def ang(G):
    g = G[G[:, 1] > 0.5]
    th = np.rad2deg(np.arcsin(np.abs(np.cos(g[:, 0]))))
    q = np.quantile(g[:, 2], np.linspace(0, 1, 5))
    b = np.clip(np.searchsorted(q, g[:, 2], "right") - 1, 0, 3)
    o = []
    for lo in range(0, 90, 15):
        m = (th >= lo) & (th < lo + 15.001)
        p = [g[m & (b == k), 3].mean() for k in range(4) if (m & (b == k)).sum() > 15]
        o.append(np.mean(p) if len(p) == 4 else np.nan)
    return np.array(o)


mid = np.deg2rad(np.arange(7.5, 90, 15))

S = {k: seg(v[0]) for k, v in D.items()}
F = {k: front(S[k], D[k][1]) for k in D}
relief = [gf(h, 1.5) - gf(h, 20) for h in (cc["H"][-5:].mean(0), dd["H"][:5].mean(0))]
print("relief correlation, end of CC vs start of DD: %.2f" % np.corrcoef(relief[0].ravel(), relief[1].ravel())[0, 1])
common_map = (cc["H"].mean(0) + dd["H"].mean(0)) / 2 * 1e9
G = {k: front(S[k], common_map) for k in ("CC", "DD")}
seen = {}
for k, g in G.items():
    seen[k] = np.zeros((256, 256), bool)
    seen[k][g[:, 4].astype(int), g[:, 5].astype(int)] = True
both = seen["CC"] & seen["DD"]
for k, g in G.items():
    c = g[both[g[:, 4].astype(int), g[:, 5].astype(int)]]
    print(
        k,
        "points crossed in both series, same relief map: along/across ratio %.2f" % ratio(c),
        "95% interval",
        boot(c, ratio).round(2),
    )
mid = np.arange(7.5, 90, 15)
fig, a = plt.subplots(figsize=(5.2, 4.2), constrained_layout=True)
A = {}
for k, c, n in (
    ("HH", "#eda100", "HH, positive bias"),
    ("CC", "#2a78d6", "CC, positive bias"),
    ("DD", "#d1495b", "DD, negative bias"),
):
    p, ci = ang(F[k]), boot(F[k], ang, 150)
    A[k] = np.vstack([p, ci])
    s2 = np.sin(np.deg2rad(mid)) ** 2
    f = np.polyfit(s2, np.log(p), 1)
    r2 = 1 - np.var(np.log(p) - np.polyval(f, s2)) / np.var(np.log(p))
    print(k, "advance probability by angle", p.round(3), "| ln p = a - b sin^2(angle): b %.2f, R2 %.2f" % (-f[0], r2))
    a.errorbar(mid, p, yerr=[p - ci[0], ci[1] - p], fmt="o-", c=c, capsize=3, label=n)
a.set(xlabel="angle between motion and lamellae (degrees)", ylabel="advance probability per frame", ylim=(0, None))
a.legend(frameon=False)
fig.savefig("direction_test.png", dpi=120)
np.savez("angles.npz", mid=mid, **A)
