"""offline: scatter of log(D_est / D_true) for estimators: geometry, mass, tilt-corrected geometry (clean rods only)"""
import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"

R = []
for seed in (278, 482):
    pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
    lo, hi = pk["params"]["size_nm"]
    det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
    # all true rods with D 30..150 (wider than the window so that edge effects are seen)
    rods = [p for p in pk["particles"] if p["raw"]["shape"] == "rod" and 30 <= p["D"] <= 150]
    for p in rods:
        d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
        j = int(np.argmin(d))
        if d[j] > 15:
            continue
        L = p["raw"]["size_nm"]["L"]; dd = p["raw"]["size_nm"]["d"]
        M = np.array(p["raw"]["orientation_matrix"])
        cb = abs(M[2, 2])
        r = det[j]
        R.append((p["D"], L, dd, cb, r[6], r[7], r[5], r[8], r[9], r[2]))
R = np.array(R)
D, L, d, cb, l, w, area, fill, dep, mD = R.T
clean = (fill >= 0.6) & (w < 40)
print("n", len(R), "clean", clean.sum())
mass = area * np.abs(dep)
# calibrate cmass on flat (cb<0.4) clean rods
flat = clean & (cb < 0.4)
cm = np.median(D[flat] / mass[flat] ** (1 / 3))
print("cmass", cm)
for name, est in [("geom", mD), ("mass", cm * mass ** (1 / 3))]:
    e = np.log(est[clean] / D[clean])
    print(name, "bias %.3f  sd %.3f" % (e.mean(), e.std()))
    # by tilt class
    for a, b in [(0, 0.4), (0.4, 0.7), (0.7, 0.85), (0.85, 1.01)]:
        s = clean & (cb >= a) & (cb < b)
        ee = np.log(est[s] / D[s])
        print("   cb %.2f-%.2f n=%d bias %.3f sd %.3f" % (a, b, s.sum(), ee.mean(), ee.std()))
# a tilt-corrected geometry using kref from flat rods
kref = np.median(np.abs(dep[flat]) / w[flat])
print("kref", kref)
sb = np.clip(kref * w / np.abs(dep), 0.2, 1.0)
cbe = np.sqrt(1 - sb ** 2)
Lc = (l - w * cbe) / sb
Dc = (1.5 * w * w * np.maximum(Lc, l)) ** (1 / 3)
e = np.log(Dc[clean] / D[clean])
print("tilt-corr geom bias %.3f sd %.3f" % (e.mean(), e.std()))
for a, b in [(0, 0.4), (0.4, 0.7), (0.7, 0.85), (0.85, 1.01)]:
    s = clean & (cb >= a) & (cb < b)
    ee = np.log(Dc[s] / D[s])
    print("   cb %.2f-%.2f n=%d bias %.3f sd %.3f" % (a, b, s.sum(), ee.mean(), ee.std()))
# width alone: D from w and true aspect 5
