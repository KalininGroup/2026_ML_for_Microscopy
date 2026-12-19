"""Learned stochastic cellular automaton: where the front moves next, from local shape, topography and recent motion."""

import os

import numpy as np, warnings, pickle

warnings.filterwarnings("ignore")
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

z = np.load("HH_cor.npz")
X = z["X"]
V = z["V"]
t = z["t"]
H = z["H"]
N = len(V)
C = np.stack([mf((x > 0).astype(np.uint8), 3) for x in X]).astype(int)


def steps(C):  # per-pixel best single old->new step, only from the frames given
    n = len(C)
    on = np.cumsum(C, 0)
    tot = on[-1]
    # T=k : old in frames <k, new in >=k. errors = zeros before k + ones from k
    err = np.stack([(k - (on[k - 1] if k else 0)) + (tot - (on[k - 1] if k else 0)) for k in range(n + 1)])
    T = err.argmin(0)
    return np.stack([T > i for i in range(n)]), T


def topo(h0):
    g1 = gf(h0, 1)
    gy, gx = np.gradient(g1)
    J = [gf(a, 3) for a in (gx * gx, gx * gy, gy * gy)]
    return (
        gf(h0, 1) - gf(h0, 5),
        np.hypot(gx, gy),
        0.5 * np.arctan2(2 * J[1], J[0] - J[2]),
        np.hypot(J[0] - J[2], 2 * J[1]) / (J[0] + J[2] + 1e-6),
    )


B = np.ones(C.shape[1:], bool)
B[:6] = B[-6:] = 0
B[:, :6] = B[:, -6:] = 0


def feats(s, age, v, tp, kind):
    sf = s.astype(float)
    h, g, th, co = tp
    D = edt(s)
    ny, nx = np.gradient(gf(sf, 2))
    ph = np.arctan2(ny, nx)
    f = [D, np.minimum(D, 2), uf(sf, 5), uf(sf, 11), uf(sf, 21), np.full_like(sf, -1 / v)]
    if "T" in kind:
        f += [h, g, co, np.cos(2 * (ph - th)) * co]
    if "M" in kind:
        f += [np.log1p(age)]  # frames since anything switched within ~3 px
    return np.stack(f)


def upd(age, new):
    return np.where(uf(new.astype(float), 7) > 1e-6, 0, age + 1)


def train(S, tp, kind, model):
    F, y = [], []
    age = np.zeros(S[0].shape)
    for i in range(len(S) - 1):
        m = S[i] & B
        D = edt(S[i])
        m &= D <= 6
        F.append(feats(S[i], age, V[i + 1], tp, kind)[:, m].T)
        y.append(~S[i + 1][m])
        age = upd(age, S[i] & ~S[i + 1])
    M = (
        make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
        if model == "logit"
        else HGB(max_depth=3, max_iter=80, learning_rate=0.07, l2_regularization=5, random_state=0)
    )
    return M.fit(np.concatenate(F), np.concatenate(y)), age


def roll(M, s0, age0, Vs, tp, kind, K=12, seed=0):
    out = np.zeros((len(Vs),) + s0.shape)
    for k in range(K):
        r = np.random.default_rng(seed + k)
        s = s0.copy()
        age = age0.copy()
        for j, v in enumerate(Vs):
            m = s & B & (edt(s) <= 6)
            if m.any():
                p = M.predict_proba(feats(s, age, v, tp, kind)[:, m].T)[:, 1]
                q = np.zeros(s.shape, bool)
                q[m] = r.random(len(p)) < p
                age = upd(age, q)
                s = s & ~q
            out[j] += s
    return out / K  # probability still old


def fom(pred, true):
    return (pred & true).sum() / max((pred | true).sum(), 1)


def evaluate(P, s0, Strue, js):
    r = []
    for j in js:
        tr = s0 & ~Strue[j] & B
        pr = s0 & (P[j] < 0.5) & B
        k = tr.sum()
        sc = np.where(s0 & B, 1 - P[: j + 1].mean(0) + 1e-6 * np.random.default_rng(0).random(s0.shape), -1)
        o = np.zeros(s0.size, bool)
        o[np.argsort(-sc.ravel())[:k]] = 1
        r.append((fom(pr, tr), fom(o.reshape(s0.shape), tr), pr.sum() / k))
    return r


def erosion(s0, Strue, js):
    D = np.where(s0 & B, edt(s0), 1e9) + 1e-3 * np.random.default_rng(0).random(s0.shape)
    r = []
    for j in js:
        tr = s0 & ~Strue[j] & B
        o = np.zeros(s0.size, bool)
        o[np.argsort(D.ravel())[: tr.sum()]] = 1
        r.append(fom(o.reshape(s0.shape), tr))
    return r


Sall, Tall = steps(C)
um = float(os.environ.get("PIXEL_UM", 10 / 256)) ** 2
if __name__ == "__main__":

    def run(m, end, js, combos, tag):
        S, _ = steps(C[:m])
        tp = topo(H[:m].mean(0))
        tru = Sall[m:end]
        print(tag, "switched true um2", [round((S[-1] & ~tru[j] & B).sum() * um, 2) for j in js])
        print("  %-14s" % "uniform erosion (true area given)", ["%.2f" % x for x in erosion(S[-1], tru, js)])
        for kind, mod in combos:
            M, a = train(S, tp, kind, mod)
            P = roll(M, S[-1], a, V[m:end], tp, kind)
            e = evaluate(P, S[-1], tru, js)
            print(
                "  %-4s %-5s" % (kind, mod),
                "FoM / FoM same area / area ratio",
                [tuple(round(float(q), 2) for q in x) for x in e],
            )

    allc = [(k, m) for k in ("G", "GT", "GM", "GTM") for m in ("logit", "gbt")]
    S13, _ = steps(C[:20])
    # validation uses only frames 0-19 as truth
    Sfull = Sall
    Sall = S13
    run(12, 20, [3, 7], allc, "VALIDATION train 0-11, predict 12-19")
