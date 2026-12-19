"""Offline: is an area-based rod size less noisy than the bounding-rectangle one? (development only)"""
import pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import bench

LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
sk = bench()
out = pickle.load(open(LAB + "exp4.pkl", "rb"))
allr = []
for SEED, o in out.items():
    det = o["det"]; ox, oy = o["off"]
    dxy = np.stack([det[:, 0] + ox, det[:, 1] + oy], 1)
    cx, cy = dxy.mean(0)
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
    want = [p for p in ps if 40 <= p["equivalent_diameter_nm"] <= 120 and sk._aspect(p) >= 3
            and abs(p["x_nm"] - cx) <= 3000 and abs(p["y_nm"] - cy) <= 3000]
    tr = cKDTree(dxy)
    for p in want:
        M = np.array(p["orientation_matrix"], float)
        proj = np.sqrt(max(0.0, 1 - M[2, 2] ** 2))
        dd, ii = tr.query([p["x_nm"], p["y_nm"]])
        if dd > 0.5 * p["equivalent_diameter_nm"] + 5:
            continue
        r = det[ii]   # x y eqd a de area l w fill depth
        D, L, d = p["equivalent_diameter_nm"], p["size_nm"]["L"], p["size_nm"]["d"]
        area, l, w, fill = r[5], r[6], r[7], r[8]
        allr.append((D, L, d, proj, r[2], area, l, w, fill))
R = np.array(allr)
D, L, d, proj, Dm, A, l, w, fill = R.T
ok = (proj >= 0.85) & (fill >= 0.6) & (l / w >= 2.5)
print("n total matched", len(R), "n straight rods with good fill", int(ok.sum()))
Dold = Dm
wa = A / l
Dnew = (1.5 * wa ** 2 * l) ** (1 / 3)
# capsule-corrected width: A = w l - 0.2146 w^2
wc = (l - np.sqrt(np.maximum(l * l - 4 * 0.2146 * A, 0))) / (2 * 0.2146)
Dcap = (1.5 * wc ** 2 * l) ** (1 / 3)
for name, X in (("bounding-rect (old)", Dold), ("area/l", Dnew), ("capsule area", Dcap)):
    e = (X[ok] - D[ok]) / D[ok]
    print("%-22s relative error of D: mean %+.3f sd %.3f  (nm: mean %+.1f sd %.1f)" % (name, e.mean(), e.std(), (X[ok] - D[ok]).mean(), (X[ok] - D[ok]).std()))
print("width: bbox w/d mean %.3f sd %.3f ; area/l / d mean %.3f sd %.3f ; capsule/d mean %.3f sd %.3f" % (
    (w[ok] / d[ok]).mean(), (w[ok] / d[ok]).std(), (wa[ok] / d[ok]).mean(), (wa[ok] / d[ok]).std(), (wc[ok] / d[ok]).mean(), (wc[ok] / d[ok]).std()))
print("length: l / (L*proj) mean %.3f sd %.3f" % ((l[ok] / (L[ok] * proj[ok])).mean(), (l[ok] / (L[ok] * proj[ok])).std()))

print("---- calibration models (calibration uses only w_bb and a, never truth) ----")
# population = all matched rods with good fill (proxy for the run's rod population); in the skill it is ALL rods of the run
pop = (fill >= 0.6) & (l / w >= 2.0) & (w >= 12)
a = A / l
print("pop size", int(pop.sum()))
add = np.median(w[pop] - a[pop]); mul = np.median(w[pop] / a[pop])
k, b = np.polyfit(a[pop], w[pop], 1)
print("additive offset %.2f nm, multiplicative %.3f, regression slope %.3f offset %.2f" % (add, mul, k, b))
for name, west in (("additive", a + add), ("multiplicative", a * mul), ("regression", k * a + b), ("old bbox", w)):
    Dn = (1.5 * west ** 2 * l) ** (1 / 3)
    e = (Dn[ok] - D[ok]) / D[ok]
    print("%-15s D rel err mean %+.3f sd %.3f   | width/d mean %.3f sd %.3f" % (name, e.mean(), e.std(), (west[ok] / d[ok]).mean(), (west[ok] / d[ok]).std()))
# does a vs d look additive?
kk, bb = np.polyfit(d[ok], a[ok], 1)
print("a = %.3f d + %.2f nm (additive erosion if slope~1)" % (kk, bb))
