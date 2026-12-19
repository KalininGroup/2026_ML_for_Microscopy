"""Domain area over time and comparison of rate laws."""

import numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import label

z = np.load("HH_cor.npz")
X = z["X"]
V = z["V"]
t = z["t"]
n = len(V)
px = 10 / 256.0
cor = X > 0
A = cor.mean((1, 2)) * 100 * (246 / 256) ** 2  # um2
dV = np.diff(V)
dA = np.diff(A)
dt = np.diff(t)
Vm = np.maximum.accumulate(V)
g = lambda m: (
    dA[m].mean().round(3),
    (dA[m].std(ddof=1) / m.sum() ** 0.5).round(3),
    int(m.sum()),
    int((dA[m] < 0).sum()),
)
print("A", A.round(2))
print("dA down-steps", g(dV < 0))
print("up but V<=Vmax prev", g((dV > 0) & (V[1:] <= Vm[:-1])))
print("up to new max", g(V[1:] > Vm[:-1]))
late = np.arange(1, n) >= 20
print(
    "late only: down",
    g((dV < 0) & late),
    "up below max",
    g((dV > 0) & (V[1:] <= Vm[:-1]) & late),
    "newmax",
    g((V[1:] > Vm[:-1]) & late),
)


def sim(f, p, A0, i0, i1):
    a = [A0]
    for i in range(i0, i1):
        x = a[-1]
        k = 10
        for _ in range(k):
            x = max(x + f(p, x, V[i + 1], Vm[i + 1], Vm[i]) * dt[i] / k, 1e-3)
        a.append(x)
    return np.array(a)


R = {  # dA/dt (um2/min)
    "constant hazard": (lambda p, a, v, vm, v0: -np.exp(p[0]) * a, [-4.5]),
    "hazard, linear V": (lambda p, a, v, vm, v0: -np.exp(p[0] + p[1] * v) * a, [-4.5, 0.0]),
    "Merz exp(-Va/V)": (lambda p, a, v, vm, v0: -np.exp(p[0] - np.exp(p[1]) / v) * a, [-4, 0.0]),
    "exhaustion A^m": (lambda p, a, v, vm, v0: -np.exp(p[0]) * (a / 20) ** np.exp(p[1]), [-2.0, 1.0]),
    "Merz + exhaustion": (
        lambda p, a, v, vm, v0: -np.exp(p[0] - np.exp(p[1]) / v) * (a / 20) ** np.exp(p[2]),
        [-1.0, 0.0, 1.0],
    ),
    "residual pinned A_inf": (lambda p, a, v, vm, v0: -np.exp(p[0]) * max(a - np.exp(p[1]), 0), [-4.0, 2.0]),
    "Merz + A_inf": (
        lambda p, a, v, vm, v0: -np.exp(p[0] - np.exp(p[2]) / v) * max(a - np.exp(p[1]), 0),
        [-4.0, 2.0, 0.0],
    ),
}


def fitdyn(f, p0, m):
    best = None
    for s in range(5):
        q = np.array(p0) + np.random.default_rng(s).normal(0, 0.4 * (s > 0), len(p0))
        r = least_squares(lambda p: np.r_[sim(f, p, A[0] * 1, 0, m - 1) - A[:m], 1e-2 * (p - np.array(p0))], q)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def stat(x, m):  # quadratic in x
    c = np.polyfit(x[:m], A[:m], 2)
    return np.polyval(c, x)


print("%-24s %8s | forecast RMSE um2 from train M=16,20,24,28" % ("model", "fit"))
for name, x in (("static A(V)", V), ("rate-indep A(Vmax)", Vm)):
    print(
        "%-24s %8.2f |" % (name, np.std(stat(x, n) - A)),
        *["%.2f" % np.sqrt(np.mean((stat(x, m) - A)[m:] ** 2)) for m in (16, 20, 24, 28)]
    )
logt = np.log(t + 10)
print(
    "%-24s %8.2f |" % ("log time", np.std(np.polyval(np.polyfit(logt, A, 1), logt) - A)),
    *[
        "%.2f" % np.sqrt(np.mean((np.polyval(np.polyfit(logt[:m], A[:m], 1), logt) - A)[m:] ** 2))
        for m in (16, 20, 24, 28)
    ]
)
print(
    "%-24s %8s |" % ("persistence", ""), *["%.2f" % np.sqrt(np.mean((A[m - 1] - A[m:]) ** 2)) for m in (16, 20, 24, 28)]
)
for name, (f, p0) in R.items():
    p = fitdyn(f, p0, n)
    e = np.sqrt(np.mean((sim(f, p, A[0], 0, n - 1) - A) ** 2))
    o = []
    for m in (16, 20, 24, 28):
        q = fitdyn(f, p0, m)
        o.append("%.2f" % np.sqrt(np.mean((sim(f, q, A[m - 1], m - 1, n - 1)[1:] - A[m:]) ** 2)))
    print("%-24s %8.2f |" % name_ if False else "%-24s %8.2f |" % (name, e), *o, " p", p.round(2))
# jump statistics
sz = []
for i in range(n - 1):
    L, k = label(cor[i] & ~cor[i + 1])
    s = np.bincount(L.ravel())[1:]
    sz += list(s)
    if i in (0, 16, 17, 20, 33):
        print("frame", i + 1, "largest events um2", (np.sort(s)[::-1][:4] * px * px).round(2))
sz = np.array(sz) * px * px
s = sz[sz >= 8 * px * px]
print(
    "events",
    len(s),
    "top10 share of area",
    (np.sort(s)[::-1][:10].sum() / s.sum()).round(2),
    "Hill tau",
    (1 + len(s) / np.log(s / (7.5 * px * px)).sum()).round(2),
)
