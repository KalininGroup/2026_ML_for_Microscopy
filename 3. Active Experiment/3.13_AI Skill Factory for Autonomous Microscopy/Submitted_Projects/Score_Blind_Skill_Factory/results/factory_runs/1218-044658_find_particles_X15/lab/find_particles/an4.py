"""offline: mass-based diameter rescue for dark, foreshortened (tilted) rods"""
import pickle, sys, math
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles")
from an3 import score, LAB


def run(seed, dark_ratio=1.35, amin=1.4, dtol=1.0, verbose=False):
    pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
    lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
    det = np.array(pk["detections"])
    pxn = pk["px"] * 1e9
    x, y, D, a, de, area, l, w, fill, dep = det.T
    flat = (a >= 3.8) & (fill >= 0.6) & (w >= 3 * pxn) & (D >= 0.6 * lo)
    kr = np.median(np.abs(dep[flat]) / w[flat])
    mass = area * np.abs(dep)
    cm = np.median(D[flat] / mass[flat] ** (1 / 3))
    Dm = cm * mass ** (1 / 3)
    pos = []; nres = 0
    for i in range(len(det)):
        ok = lo <= D[i] <= hi and alo / 1.2 <= a[i] <= ahi * 1.2
        if (not ok) and a[i] >= amin and fill[i] >= 0.55 and w[i] >= 3 * pxn and abs(dep[i]) / w[i] >= dark_ratio * kr:
            if lo / dtol <= Dm[i] <= hi * dtol and a[i] < alo / 1.2 + 1e-9 or (a[i] >= alo / 1.2 and lo / dtol <= Dm[i] <= hi * dtol and D[i] < lo):
                ok = True; nres += 1
        if ok:
            pos.append((x[i], y[i]))
    return score(pk, pos), nres, round(kr, 2), round(cm, 2)


for seed in (278, 482):
    print(seed, "base", run(seed, 99)[0])
    for dr in (1.2, 1.35, 1.6, 2.0):
        for amin in (1.4, 1.8):
            for dtol in (1.0, 1.1):
                print(seed, "dr", dr, "amin", amin, "dtol", dtol, run(seed, dr, amin, dtol))
