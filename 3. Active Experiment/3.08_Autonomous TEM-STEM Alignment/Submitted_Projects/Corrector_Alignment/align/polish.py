# final polish: Powell on C1, A1 (x, y) and C3 against the flatness of the Ronchigram center.
# metric from the dry run: mean squared gradient inside a disc over the squared mean intensity
import numpy as np
from scipy.optimize import minimize

W = 256
TOL = np.array([7.0, 7.0, 7.0, 15000.0])   # Angstrom: one pi/4 at 30 mrad for C1, A1, C3
IDX = [0, 1, 2, 7]                         # C1, A1x, A1y, C3 in the coefficient vector


def metric(im, r_mrad=30, ap_mrad=45):
    t = ((np.arange(W) + 0.5) / W * 2 - 1) * ap_mrad * 1.08
    tx, ty = np.meshgrid(t, t)
    m = np.hypot(tx, ty) < r_mrad
    gy, gx = np.gradient(im.astype(float))
    return float((gx[m]**2 + gy[m]**2).mean() / im[m].mean()**2)


def polish(image_at, knob, budget, r_mrad=30):
    # image_at(knob) -> Ronchigram at those knob coefficients (Angstrom vector). each call costs one image
    n = [0]
    def f(u):
        if n[0] >= budget:
            return 1e9
        n[0] += 1
        k = knob.copy()
        k[IDX] += u * TOL
        return metric(image_at(k), r_mrad)
    res = minimize(f, np.zeros(4), method="Powell", options={"maxfev": budget, "xtol": 0.05, "ftol": 1e-4})
    k = knob.copy()
    k[IDX] += res.x * TOL
    return k, n[0]


def staged(image_at, knob, budget, stages=((15, [0, 1, 2], 0.4), (30, [0, 7], 0.3), (30, [0, 1, 2, 7], 0.3))):
    # (disc radius in mrad, which coefficients, share of the budget). low orders first on a small disc
    tol = dict(zip(IDX, TOL))
    used = 0
    for r, idx, share in stages:
        b = min(int(budget * share), budget - used)
        if b <= 0:
            break
        sc = np.array([tol[i] for i in idx])
        n = [0]
        def f(u):
            if n[0] >= b:
                return 1e9
            n[0] += 1
            k = knob.copy()
            k[idx] += u * sc
            return metric(image_at(k), r)
        res = minimize(f, np.zeros(len(idx)), method="Powell", options={"maxfev": b, "xtol": 0.05, "ftol": 1e-4})
        # keep the best point seen; Powell's x is the best it accepted
        knob = knob.copy()
        knob[idx] += res.x * sc
        used += n[0]
    return knob, used
