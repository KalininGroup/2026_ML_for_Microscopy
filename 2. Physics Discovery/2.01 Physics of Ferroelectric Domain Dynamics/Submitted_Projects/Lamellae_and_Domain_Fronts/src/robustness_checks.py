"""Checks: equal bias range, larger bootstrap blocks, image direction, one-frame bias lag, change of the HH relief."""

import numpy as np
from scipy.ndimage import (
    distance_transform_edt as edt,
    gaussian_filter as gf,
    uniform_filter as uf,
    median_filter as mf,
    shift as sh,
)
from front_model import steps, topo
from skimage.registration import phase_cross_correlation as pcc

W = ""


def seg(X):
    C = np.stack([mf((gf(x, 0.7) > 0).astype(np.uint8), 3) for x in X]).astype(int)
    return steps(1 - C if C[0].mean() < C[-1].mean() else C)[0]


hh = np.load(W + "HH_cor.npz")
cc = np.load(W + "CC_raw.npz")
dd = np.load(W + "DD_raw.npz")
df = np.load(W + "DD_fixed.npz")
D = {
    "HH": (hh["X"], hh["H"].mean(0), hh["t"], 10000 / 256, hh["V"]),
    "CC": (cc["X"][:39], cc["H"][:39].mean(0) * 1e9, cc["t"][:39] / 60, 15.625, cc["V"][:39]),
    "DD": (df["X"][50:76], dd["H"][50:76].mean(0) * 1e9, df["t"][50:76], 15.625, dd["V"][50:76]),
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


F = {}
SS = {}
for k, (X, H, t, px, V) in D.items():
    SS[k] = seg(X)
    F[k] = front(SS[k], H)

print("### 1 bias-matched CC vs DD")


def sub(k, f):
    v = np.abs(D[k][4])
    i = F[k][:, 6].astype(int)
    return F[k][f(v[i], v[i + 1])]


for nm, f in (
    ("both frames |V|<=10.5", lambda a, b: (a <= 10.5) & (b <= 10.5)),
    ("4.5<=|V|<=10.5", lambda a, b: (a <= 10.5) & (b <= 10.5) & (a >= 4.5) & (b >= 4.5)),
    ("|V|>10.5", lambda a, b: (a > 10.5) & (b > 10.5)),
):
    for k in ("CC", "DD"):
        g = sub(k, f)
        if len(g) > 500:
            print(
                nm,
                k,
                "steps",
                len(np.unique(g[:, 6])),
                "switched px",
                int(g[:, 3].sum()),
                "ratio %.2f" % ratio(g),
                boot(g, ratio).round(2),
            )
print("max |V| before window: CC", np.abs(cc["V"][:1]).max(), "DD", np.abs(dd["V"][:50]).max())
print("### 2 larger blocks for the bootstrap")
for k in F:
    for s in (24, 48, 64):
        G = F[k]
        bl = (G[:, 4] // s) * 100 + G[:, 5] // s
        U = np.unique(bl)
        ix = {u: np.where(bl == u)[0] for u in U}
        r = np.random.default_rng(0)
        print(
            k,
            "block",
            round(s * D[k][3] / 1000, 2),
            "um n",
            len(U),
            np.nanpercentile(
                [ratio(G[np.concatenate([ix[u] for u in r.choice(U, len(U))])]) for _ in range(200)], [2.5, 97.5]
            ).round(2),
        )
print("### 3 scan direction. ratio within lamella orientation groups (image axes)")
for k in F:
    tp = topo(D[k][1])
    G = F[k]
    th = tp[2][G[:, 4].astype(int), G[:, 5].astype(int)]
    a = np.abs(np.cos(th))  # 1: lamella normal along x
    nrm = G[:, 0] + th  # direction of motion in image axes
    for nm, m in (
        ("lamellae near image y", a > 0.866),
        ("diagonal", (a <= 0.866) & (a >= 0.5)),
        ("lamellae near image x", a < 0.5),
    ):
        print(k, nm, "n", int(m.sum()), "ratio %.2f" % ratio(G[m]) if m.sum() > 800 else "few")
    c = np.cos(2 * nrm)
    H_ = G.copy()
    H_[:, 0] = nrm
    H_[:, 1] = 1
    print(k, "advance along image y / along image x, ignoring lamellae %.2f" % ratio(H_))
print("### 4 HH: lag of one frame")
from front_model import B

S = SS["HH"]
V = hh["V"]
t = hh["t"]
A = (S & B).sum((1, 2)) * (10 / 256) ** 2
dA = np.diff(A)
n = len(V)
mx = np.array([V[:i].max() if i else -9 for i in range(n)])
print("V", V.tolist())
dn = [i for i in range(n - 1) if V[i + 1] < V[i]]
print("down steps", len(dn), "shrank", sum(dA[i] < 0 for i in dn))
lo = [i for i in range(1, n - 1) if V[i] < mx[i] and V[i + 1] < mx[i]]
eq = [i for i in range(1, n - 1) if V[i] <= mx[i] and V[i + 1] <= mx[i]]
for nm, q in (("both biases below earlier max", lo), ("both at or below earlier max", eq)):
    print(nm, len(q), "shrank", sum(dA[i] < 0 for i in q), "dA", dA[q].round(2).tolist())
print("all other steps mean dA", np.mean([dA[i] for i in range(n - 1) if i not in eq]).round(3))
C = np.stack([mf((gf(x, 0.7) > 0).astype(np.uint8), 3) for x in hh["X"]])
raw = C[:, B].sum(1) * (10 / 256) ** 2
print(
    "same with raw area (no one-way rule): shrank",
    sum(np.diff(raw)[i] < 0 for i in lo),
    "of",
    len(lo),
    np.diff(raw)[lo].round(2).tolist(),
)
h = hh["H"]
f = lambda x: gf(x, 1) - gf(x, 20)
print(
    "### 5 HH relief corr with frame 0 at 10,19,30,38:",
    [np.corrcoef(f(h[0]).ravel(), f(h[j]).ravel())[0, 1].round(2) for j in (10, 19, 30, 38)],
    "mean 0-19 vs mean 20-38 %.2f" % np.corrcoef(f(h[:20].mean(0)).ravel(), f(h[20:].mean(0)).ravel())[0, 1],
)

print("### 6 lamella ratio adjusted for a preferred image direction")

from sklearn.linear_model import LogisticRegression

# which array axis is the fast scan axis? line-to-line noise is larger along the slow axis
for k in D:
    X = D[k][0]
    print(
        k,
        "noise along rows(x) %.3f along cols(y) %.3f"
        % (
            np.median(abs(np.diff(X, axis=2))) / np.median(abs(X)),
            np.median(abs(np.diff(X, axis=1))) / np.median(abs(X)),
        ),
    )
h0 = np.load(W + "HH_raw.npz")["X"][0].reshape(256, 2, 256, 2).mean((1, 3))[5:-5, 5:-5] * 1e12
a = hh["X"][0]
print(
    "HH_cor vs raw: same %.2f transposed %.2f"
    % (np.corrcoef(a.ravel(), h0.ravel())[0, 1], np.corrcoef(a.ravel(), h0.T.ravel())[0, 1])
)


def prep(k, H=None, S=None):
    G = front(SS[k], D[k][1] if H is None else H)
    tp = topo(D[k][1] if H is None else H)
    n = G[:, 0] + tp[2][G[:, 4].astype(int), G[:, 5].astype(int)]
    L = -np.cos(2 * G[:, 0]) * G[:, 1]
    q = np.quantile(G[:, 2], np.linspace(0, 1, 7))
    b = np.clip(np.searchsorted(q, G[:, 2], "right") - 1, 0, 5)
    return G, np.c_[L, np.cos(2 * n), np.sin(2 * n), np.eye(6)[b]]


def fit(Z, y, cols):
    m = LogisticRegression(C=100, max_iter=300).fit(Z[:, cols], y)
    return m


def eff(Z, y, adj):
    cols = [0] + ([1, 2] if adj else []) + list(range(3, 9))
    m = fit(Z, y, cols)
    A = Z[:, cols].copy()
    A[:, 0] = 0.8
    p1 = m.predict_proba(A)[:, 1].mean()
    A[:, 0] = -0.8
    return p1 / m.predict_proba(A)[:, 1].mean()


for k in D:
    G, Z = prep(k)
    y = G[:, 3]
    bl = (G[:, 4] // 24) * 100 + G[:, 5] // 24
    U = np.unique(bl)
    ix = {u: np.where(bl == u)[0] for u in U}
    r = np.random.default_rng(0)
    o = []
    for _ in range(100):
        j = np.concatenate([ix[u] for u in r.choice(U, len(U))])
        o.append([eff(Z[j], y[j], 0), eff(Z[j], y[j], 1)])
    nl = []
    for _ in range(60):
        g, z = prep(k, np.roll(D[k][1], r.integers(40, 200, 2), (0, 1)))
        nl.append(eff(z, g[:, 3], 1))
    print(
        k,
        "lamella ratio unadjusted %.2f" % eff(Z, y, 0),
        np.percentile([q[0] for q in o], [2.5, 97.5]).round(2),
        "| adjusted for image direction %.2f" % eff(Z, y, 1),
        np.percentile([q[1] for q in o], [2.5, 97.5]).round(2),
        "| adjusted, shifted relief 2.5/50/97.5/max",
        np.percentile(nl, [2.5, 50, 97.5, 100]).round(2),
    )
