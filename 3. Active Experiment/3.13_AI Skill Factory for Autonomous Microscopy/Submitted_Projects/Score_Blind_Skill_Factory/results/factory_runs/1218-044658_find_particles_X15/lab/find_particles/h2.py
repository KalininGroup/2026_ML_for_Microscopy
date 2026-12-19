"""offline: estimators of D / tilt from depth statistics for matched rods (saved tiles of 278 / 482 re-analysed)"""
import sys, math, pickle
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles")
import h1
path = sys.argv[1]
o = h1.run(path)
R = []
for seed, (sc, dt, res) in o.items():
    pk = pickle.load(open(h1.LAB + "exp1_%d.pkl" % seed, "rb"))
    det = np.array(res["detections"])   # x y eqd a de area l w fill depth dmean dmed
    for p in pk["particles"]:
        if p["raw"]["shape"] != "rod" or not (30 <= p["D"] <= 150):
            continue
        d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
        j = int(np.argmin(d))
        if d[j] > 15:
            continue
        L = p["raw"]["size_nm"]["L"]; dd = p["raw"]["size_nm"]["d"]
        cb = abs(p["raw"]["orientation_matrix"][2][2])
        r = det[j]
        R.append([p["D"], L, dd, cb] + list(r[2:]))
R = np.array(R)
D, L, d, cb, mD, a, de, area, l, w, fill, dep10, dmean, dmed = R.T
clean = (fill >= 0.6) & (w < 40)
flat = clean & (cb < 0.4)
print("n", len(R), "clean", clean.sum(), "flat", flat.sum())
for nm, dp in (("p10", dep10), ("mean", dmean), ("median", dmed)):
    dp = np.abs(dp)
    # mass estimator
    mass = area * dp
    cm = np.median(D[flat] / mass[flat] ** (1 / 3))
    est = cm * mass ** (1 / 3)
    e = np.log(est[clean] / D[clean])
    print("%-7s mass-D bias %.3f sd %.3f | " % (nm, e.mean(), e.std()), end="")
    # per tilt class
    for a0, b0 in [(0, 0.4), (0.4, 0.7), (0.7, 0.85), (0.85, 1.01)]:
        s = clean & (cb >= a0) & (cb < b0)
        ee = np.log(est[s] / D[s])
        print(" [%.2f-%.2f %.3f/%.3f]" % (a0, b0, ee.mean(), ee.std()), end="")
    print()
    # tilt estimate: depth per width relative to flat reference
    k = np.median(dp[flat] / w[flat])
    sbest = np.clip(k * w / dp, 0.15, 1.0)
    sbtrue = np.sqrt(1 - cb ** 2)
    print("        corr(sinb_est, sinb_true) = %.2f ; rms err %.2f" % (np.corrcoef(sbest[clean], sbtrue[clean])[0, 1], np.sqrt(np.mean((sbest[clean] - sbtrue[clean]) ** 2))))
    # width-based thickness: depth/area^0.5?
# combined estimator: geometry if p(flat) else mass
dp = np.abs(dmean)
mass = area * dp
cm = np.median(D[flat] / mass[flat] ** (1 / 3))
Dm = cm * mass ** (1 / 3)
print("geom flat-fraction: ", (mD[clean] / D[clean]).mean())
for thr in (0.85, 0.9, 0.95, 1.01):
    k = np.median(dp[flat] / w[flat])
    sbest = np.clip(k * w / dp, 0.15, 1.0)
    Dc = np.where(sbest >= thr, mD, Dm)
    e = np.log(Dc[clean] / D[clean])
    print("thr %.2f combined bias %.3f sd %.3f" % (thr, e.mean(), e.std()))
# geometric mean of the two
Dg = np.sqrt(mD * Dm)
e = np.log(Dg[clean] / D[clean]); print("geomean(geom, mass) bias %.3f sd %.3f" % (e.mean(), e.std()))
# max
Dx = np.maximum(mD, Dm)
e = np.log(Dx[clean] / D[clean]); print("max(geom, mass) bias %.3f sd %.3f" % (e.mean(), e.std()))
np.save(h1.LAB + "R.npy", R)
