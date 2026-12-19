"""Compare the HH forecast with 81 forecasts that use shifted topography."""

from hybrid_model import *

m = 20
S, _ = steps(C[:m])
p, A = fitlaw(S)
Ap = law(p, A[-1], m - 1, N - 1)[1:]
s0 = S[-1]
h = H[:m].mean(0)
tru = Sall[m:]


def score(tp, K=6):
    M, a = train(S, tp, "GTM", "gbt")
    P = hroll(M, s0, a, Ap, V[m:], tp, "GTM", K=K)
    o = []
    for j in (4, 9, 18):
        k = int(round((s0 & B).sum() - Ap[j] / um))
        sc = np.where(s0 & B, 1 - P[: j + 1].mean(0) + 1e-6 * np.random.default_rng(0).random(s0.shape), -1)
        w = np.zeros(s0.size, bool)
        w[np.argsort(-sc.ravel())[:k]] = 1
        o.append(fom(w.reshape(s0.shape), s0 & ~tru[j] & B))
    return o


r = np.random.default_rng(1)
t0 = score(topo(h))
print("true", np.round(t0, 3), flush=True)
n = []
while len(n) < 81:
    n.append(score(topo(np.roll(h, r.integers(40, 200, 2), (0, 1)))))
n = np.array(n)
print(
    "shifts",
    len(n),
    "mean",
    n.mean(0).round(2),
    "95%",
    np.percentile(n, 95, axis=0).round(2),
    "max",
    n.max(0).round(2),
    "p",
    ((n >= np.array(t0)).sum(0) + 1) / (len(n) + 1),
)
