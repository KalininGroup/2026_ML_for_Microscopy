"""Features for front pixels and a per-pixel model comparison."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import (
    distance_transform_edt as edt,
    gaussian_filter as gf,
    uniform_filter as uf,
    median_filter as mf,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import average_precision_score as AP, log_loss

z = np.load("HH_cor.npz")
X = z["X"]
V = z["V"]
t = z["t"]
H = z["H"].mean(0)
n = len(V)
px = 10000 / 256.0
# persistent state: require agreement with following frame, then monotone
C = X > 0
C = np.stack([mf(c.astype(np.uint8), 3) for c in C]).astype(bool)
S = np.zeros_like(C)
S[-1] = C[-1]
for i in range(n - 1):
    S[i] = C[i] & (C[i + 1] if i < n - 1 else True)
S = np.logical_and.accumulate(S, axis=0)
T = S.sum(0).astype(float)


def topo(H):
    h = gf(H, 1) - gf(H, 5)
    gy, gx = np.gradient(gf(H, 1))
    J = [gf(a, 3) for a in (gx * gx, gx * gy, gy * gy)]
    th = 0.5 * np.arctan2(2 * J[1], J[0] - J[2])
    co = np.hypot(J[0] - J[2], 2 * J[1]) / (J[0] + J[2] + 1e-6)  # th = direction ACROSS lamellae
    return h, np.hypot(gx, gy), th, co


def feats(i, tp):
    s = S[i].astype(float)
    h, g, th, co = tp
    D = edt(s)
    ny, nx = np.gradient(gf(s, 2))
    ph = np.arctan2(ny, nx)
    al = np.cos(2 * (ph - th)) * co  # +1: front moves across lamellae
    geo = [D, uf(s, 5), uf(s, 11), uf(s, 21), np.full_like(s, V[i + 1])]
    return np.stack(geo), np.stack([h, g, co, al])


def build(fr, tp):
    G, P, y, b = [], [], [], []
    for i in fr:
        a, c = feats(i, tp)
        m = S[i].copy()
        m[:6] = m[-6:] = 0
        m[:, :6] = m[:, -6:] = 0
        m &= a[0] <= 6
        yy, xx = np.where(m)
        G.append(a[:, m].T)
        P.append(c[:, m].T)
        y.append(~S[i + 1][m])
        b.append((yy // 24) * 100 + xx // 24)
    return np.concatenate(G), np.concatenate(P), np.concatenate(y), np.concatenate(b)


tp = topo(H)
tr, te = range(0, 20), range(20, n - 2)
Gt, Pt, yt, _ = build(tr, tp)
Ge, Pe, ye, be = build(te, tp)
print("n", len(yt), len(ye), "rate", yt.mean().round(3), ye.mean().round(3))


def sc(A, B, m):
    m.fit(A, yt)
    p = m.predict_proba(B)[:, 1]
    return p


L = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
B = lambda: HGB(max_depth=3, max_iter=80, learning_rate=0.07, l2_regularization=5, random_state=0)
# --- model comparison
res = {}
for nm, M in (("logit", L), ("gbt", B)):
    res[nm + " geo"] = sc(Gt, Ge, M())
    res[nm + " geo+topo"] = sc(np.c_[Gt, Pt], np.c_[Ge, Pe], M())
for k, p in res.items():
    print("%-16s AP %.3f  logloss %.4f" % (k, AP(ye, p), log_loss(ye, p)))
ub = np.unique(be)
rng = np.random.default_rng(0)
D = []
idx = {u: np.where(be == u)[0] for u in ub}
for _ in range(200):
    j = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
    D.append([AP(ye[j], res[m + " geo+topo"][j]) - AP(ye[j], res[m + " geo"][j]) for m in ("logit", "gbt")])
print("dAP 95%CI block bootstrap logit,gbt", np.percentile(D, [2.5, 97.5], axis=0).round(3).tolist(), "blocks", len(ub))
null = []
for k in range(20):
    s = rng.integers(40, 198, 2)
    q = topo(np.roll(H, s, (0, 1)))
    a = build(tr, q)[1]
    b = build(te, q)[1]
    null.append([AP(ye, sc(np.c_[Gt, a], np.c_[Ge, b], L())), AP(ye, sc(np.c_[Gt, a], np.c_[Ge, b], B()))])
null = np.array(null)
print("shifted-topo null AP mean/max logit,gbt", null.mean(0).round(3), null.max(0).round(3))
m = L().fit(np.c_[Gt, Pt], yt)
print("coef", dict(zip(["D", "f5", "f11", "f21", "V", "height", "slope", "coher", "across"], m[-1].coef_[0].round(2))))
# anisotropy at matched distance (edge pixels)
for nm, G, P, y in (("train", Gt, Pt, yt), ("test", Ge, Pe, ye)):
    e = G[:, 0] <= 2
    a = P[:, 3]
    print(
        nm,
        "switch prob at front: along lamellae %.3f mixed %.3f across %.3f"
        % (y[e & (a < -0.4)].mean(), y[e & (abs(a) <= 0.4)].mean(), y[e & (a > 0.4)].mean()),
        [(e & (a < -0.4)).sum(), (e & (a > 0.4)).sum()],
    )


# null for anisotropy
def ratio(P, G, y):
    e = G[:, 0] <= 2
    a = P[:, 3]
    return y[e & (a < -0.4)].mean() / y[e & (a > 0.4)].mean()


obs = ratio(np.r_[Pt, Pe], np.r_[Gt, Ge], np.r_[yt, ye])
nl = []
for k in range(60):
    q = topo(np.roll(H, rng.integers(40, 198, 2), (0, 1)))
    nl.append(ratio(np.r_[build(tr, q)[1], build(te, q)[1]], np.r_[Gt, Ge], np.r_[yt, ye]))
print("along/across ratio", obs.round(2), "null pct", np.percentile(nl, [2.5, 50, 97.5]).round(2))
f, a = plt.subplots(1, 3, figsize=(17, 5.5))
im = a[0].imshow(np.where(S[0], np.interp(T, np.arange(n), t), np.nan), origin="lower", cmap="viridis")
plt.colorbar(im, ax=a[0])
a[0].set_title("time to switch (min)")
a[1].imshow(H, origin="lower", cmap="gray")
a[1].contour(T, levels=[0.5, 8, 16, 24, 37], cmap="autumn", linewidths=0.8)
a[1].set_title("fronts on topography")
a[2].imshow(tp[0], origin="lower", cmap="RdBu", vmin=-8, vmax=8)
a[2].set_title("lamellae")
plt.tight_layout()
plt.savefig("sp.png", dpi=65)
