"""Train on frames 0-19, forecast 20-38, compare with baselines. Model choice was fixed beforehand by validating inside 0-19."""

import os

from hybrid_model import *
import pickle

m = int(os.environ.get("TRAIN_FRAMES", 20))
js = [4, 9, N - m - 1]  # frames 24,29,38


def mask(P, j, s0, area_um2):  # final mask: rank by ensemble, cut at requested remaining area
    k = int(round((s0 & B).sum() - area_um2 / um))
    sc = np.where(s0 & B, 1 - P[: j + 1].mean(0) + 1e-6 * np.random.default_rng(0).random(s0.shape), -1)
    o = np.zeros(s0.size, bool)
    o[np.argsort(-sc.ravel())[:k]] = 1
    return o.reshape(s0.shape)


R = run(m, N, js, [("GTM", "gbt"), ("GM", "gbt")], Sall, f"TEST train 0-{m - 1} -> {m}-{N - 1} (locked: GTM gbt)")
M, a, P, tp, S, Ap, tru, p = R["GTM", "gbt"]
s0 = S[-1]
Pg = R["GM", "gbt"][2]
At = np.array([(x & B & s0).sum() * um for x in tru])
print("law area RMSE", np.sqrt(np.mean((Ap - At) ** 2)).round(2))
er = lambda k: (
    lambda D: (lambda o: (o.__setitem__(np.argsort(D.ravel())[:k], 1), o)[1].reshape(s0.shape))(np.zeros(s0.size, bool))
)(np.where(s0 & B, edt(s0), 1e9) + 1e-3 * np.random.default_rng(0).random(s0.shape))
yy, xx = np.mgrid[:246, :246]
blk = (yy // 24) * 100 + xx // 24
ub = np.unique(blk[s0 & B])
rng = np.random.default_rng(0)
for j in js:
    tr = s0 & ~tru[j] & B
    a1 = mask(P, j, s0, Ap[j])
    e1 = er(a1.sum())
    g1 = mask(Pg, j, s0, Ap[j])
    rnd = tr.sum() / (s0 & B).sum()
    tab = lambda o: np.array([[(o & tr & (blk == u)).sum(), ((o | tr) & (blk == u)).sum()] for u in ub])
    ta, te, tg = map(tab, (a1, e1, g1))
    d = []
    for _ in range(1000):
        q = rng.integers(0, len(ub), len(ub))
        f = lambda x: x[q, 0].sum() / x[q, 1].sum()
        d.append((f(ta) - f(te), f(ta) - f(tg)))
    print(
        "frame",
        m + j,
        "FoM model %.2f | no topo %.2f | uniform erosion %.2f" % (fom(a1, tr), fom(g1, tr), fom(e1, tr)),
        "hit share %.2f (chance %.2f)" % ((a1 & tr).sum() / a1.sum(), rnd),
        "diff CI vs erosion",
        np.percentile([x[0] for x in d], [2.5, 97.5]).round(2),
        "vs no topo",
        np.percentile([x[1] for x in d], [2.5, 97.5]).round(2),
    )
nul = []
for k in range(12):
    q = topo(np.roll(H[:m].mean(0), rng.integers(40, 198, 2), (0, 1)))
    Mn, an = train(S, q, "GTM", "gbt")
    Pn = hroll(Mn, s0, an, Ap, V[m:], q, "GTM", K=6)
    nul.append([fom(mask(Pn, j, s0, Ap[j]), s0 & ~tru[j] & B) for j in js])
print("fake-topography FoM mean", np.mean(nul, 0).round(2), "max", np.max(nul, 0).round(2))
pickle.dump(
    dict(
        P=P,
        Ap=Ap,
        At=At,
        s0=s0,
        tru=tru,
        masks=[mask(P, j, s0, Ap[j]) for j in range(N - m)],
        ero=[er(mask(P, j, s0, Ap[j]).sum()) for j in range(N - m)],
        V=V,
        t=t,
        H=H[:m].mean(0),
        S=S,
        law=p,
    ),
    open("final.pkl", "wb"),
)
