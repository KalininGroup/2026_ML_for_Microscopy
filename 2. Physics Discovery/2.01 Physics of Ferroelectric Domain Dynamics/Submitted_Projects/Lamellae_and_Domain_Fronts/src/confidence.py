"""Switching probabilities and their calibration. The recalibration learned on frames 0-19 made results worse and is not used."""

from hybrid_model import *
from sklearn.linear_model import LogisticRegression as LR
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

K = 64


def go(m, end):
    S, _ = steps(C[:m])
    p, A = fitlaw(S)
    Ap = law(p, A[-1], m - 1, end - 1)[1:]
    tp = topo(H[:m].mean(0))
    M, a = train(S, tp, "GTM", "gbt")
    return S[-1], hroll(M, S[-1], a, Ap, V[m:end], tp, "GTM", K=K)


lg = lambda q: (lambda c: np.log(c / (1 - c)))(np.clip(q, 0.5 / K, 1 - 0.5 / K))[:, None]
# calibration learned only inside frames 0-19
S20, _ = steps(C[:20])
s1, P1 = go(12, 20)
m1 = s1 & B
cal = LR(C=1e6).fit(
    np.concatenate([lg(1 - P1[j][m1]) for j in range(8)]), np.concatenate([~S20[12 + j][m1] for j in range(8)])
)
print("calibration slope %.2f intercept %.2f" % (cal.coef_[0, 0], cal.intercept_[0]))
s0, P = go(20, N)
m = s0 & B
yy, xx = np.where(m)
b = (yy // 24) * 100 + xx // 24
U = np.unique(b)
ix = {u: np.where(b == u)[0] for u in U}
rng = np.random.default_rng(0)
edges = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001])


def rel(q, y):
    k = np.digitize(q, edges) - 1
    return np.array(
        [
            [
                q[k == i].mean() if (k == i).any() else np.nan,
                y[k == i].mean() if (k == i).any() else np.nan,
                (k == i).sum(),
            ]
            for i in range(6)
        ]
    )


ece = lambda q, y: np.nansum(abs(rel(q, y)[:, 0] - rel(q, y)[:, 1]) * rel(q, y)[:, 2]) / len(y)
out = {}
for j in (4, 9, 18):
    y = (~Sall[20 + j][m]).astype(float)
    r = 1 - P[j][m]
    c = cal.predict_proba(lg(r))[:, 1]
    base = ((r - y) ** 2).mean(), ((c - y) ** 2).mean(), y.mean() * (1 - y.mean())
    print(
        "frame",
        20 + j,
        "switched %.2f" % y.mean(),
        "ECE raw %.3f cal %.3f" % (ece(r, y), ece(c, y)),
        "Brier raw %.3f cal %.3f constant %.3f" % base,
    )
    for nm, q in (("raw", r), ("cal", c)):
        print("  ", nm, [(round(a, 2), round(o, 2), int(n)) for a, o, n in rel(q, y)])
    out[j] = (r, c, y)
r, c, y = out[18]
bs = []
for _ in range(500):
    i = np.concatenate([ix[u] for u in rng.choice(U, len(U))])
    bs.append([rel(q[i], y[i])[:, 1] for q in (r, c)])
ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
print("95% CI observed, cal bins", ci[:, 1].round(2).tolist())
np.savez("conf.npz", r=r, c=c, y=y, ci=ci, m=m, s0=s0, h=H[:20].mean(0))

# second correction, also learned only inside frames 0-19
from sklearn.isotonic import IsotonicRegression

iso = IsotonicRegression(out_of_bounds="clip").fit(
    np.concatenate([1 - P1[j][m1] for j in range(8)]),
    np.concatenate([~S20[12 + j][m1] for j in range(8)]).astype(float),
)
for j in (4, 9, 18):
    y, r = (~Sall[20 + j][m]).astype(float), 1 - P[j][m]
    print(
        "isotonic, frame",
        20 + j,
        "Brier raw %.3f corrected %.3f" % (((r - y) ** 2).mean(), ((iso.predict(r) - y) ** 2).mean()),
    )
