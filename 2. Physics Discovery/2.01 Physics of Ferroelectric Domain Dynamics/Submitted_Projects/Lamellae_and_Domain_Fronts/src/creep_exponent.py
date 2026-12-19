"""Can the HH data fix the creep exponent mu? Fit dA/dt = -k A^m exp(-(V0/V)^mu) for several mu."""

import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.ndimage import median_filter as mf
from scipy.optimize import least_squares
from scipy.stats import spearmanr

from front_model import B, steps

z = np.load("HH_cor.npz")
S, _ = steps(np.stack([mf((x > 0).astype(np.uint8), 3) for x in z["X"]]).astype(int))
V, t = z["V"], z["t"]
dt, n, px = np.diff(t), len(V), 10 / 256
A = (S & B).sum((1, 2)) * px**2
speed = [(S[i] & ~S[i + 1] & B).sum() * px / (S[i] & B & (edt(S[i]) <= 1)).sum() / dt[i] * 1000 for i in range(n - 1)]
print("front speed, nm/min:", np.round(speed, 2))
print("rank correlation of speed and bias: %.2f" % spearmanr(speed, V[1:])[0])


def area(k, V0, mu, m):
    a = [A[0]]
    for i in range(n - 1):
        x = a[-1]
        for _ in range(10):
            x = max(x - np.exp(k - (V0 / V[i + 1]) ** mu) * (x / 20) ** m * dt[i] / 10, 1e-3)
        a.append(x)
    return np.array(a)


def fit(mu, free_m):
    def residual(p):
        return np.nan_to_num(area(p[0], np.exp(p[1]), mu, p[2] if free_m else 1.0) - A, nan=1e3, posinf=1e3)

    low, high, extra = ([-12, -9, 0], [25, 9, 8], [2.0]) if free_m else ([-12, -9], [25, 9], [])
    runs = [
        least_squares(residual, [k, np.log(v)] + extra, bounds=(low, high)) for v in (0.5, 2, 8) for k in (-2, 0, 3)
    ]
    return min(runs, key=lambda r: r.cost)


for free_m, name in ((False, "m = 1"), (True, "m free")):
    for mu in (0.25, 0.5, 1, 1.5, 2):
        r = fit(mu, free_m)
        print(
            f"{name}, mu {mu}: rmse {np.sqrt(2 * r.cost / n):.3f} um2, V0 {np.exp(r.x[1]):.3g} V, m {r.x[2] if free_m else 1:.2f}"
        )
