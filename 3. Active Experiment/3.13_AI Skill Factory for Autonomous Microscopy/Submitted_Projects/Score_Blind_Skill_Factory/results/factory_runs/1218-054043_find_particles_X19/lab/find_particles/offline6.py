"""Offline: F1 of the saved detections of exp4 (all blobs, measured D / aspect) as a function of the window edges."""
import pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import bench

LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
sk = bench()
out = pickle.load(open(LAB + "exp4.pkl", "rb"))
data = {}
for SEED, o in out.items():
    det = o["det"]; ox, oy = o["off"]
    dxy = np.stack([det[:, 0] + ox, det[:, 1] + oy], 1)
    cx, cy = dxy.mean(0)
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
    # region of grading is +-3000 around the true centre ~ centre of the detections box; use box of detections
    want = [p for p in ps if 40 <= p["equivalent_diameter_nm"] <= 120 and sk._aspect(p) >= 3
            and abs(p["x_nm"] - cx) <= 3000 and abs(p["y_nm"] - cy) <= 3000]
    W = np.array([[p["x_nm"], p["y_nm"]] for p in want]); Dw = np.array([p["equivalent_diameter_nm"] for p in want])
    data[SEED] = (det, dxy, W, Dw)


def f1(det, dxy, W, Dw, dlo, dhi, alo, ahi=50.0, lmax=1e9, fmin=0.0):
    sel = (det[:, 2] >= dlo) & (det[:, 2] <= dhi) & (det[:, 3] >= alo) & (det[:, 3] <= ahi) & (det[:, 6] <= lmax) & (det[:, 8] >= fmin)
    pts = dxy[sel]
    used = set(); tp = 0
    for q in pts:
        d = np.hypot(W[:, 0] - q[0], W[:, 1] - q[1])
        for i in np.argsort(d):
            if d[i] > 0.5 * Dw[i] + 5:
                break
            if i not in used:
                used.add(i); tp += 1; break
    return tp, len(pts), len(W)


def recompute(det, pxn=2.936, lo=40.0, hi=120.0):
    det = det.copy()
    area, l, w, fill = det[:, 5], det[:, 6], det[:, 7], det[:, 8]
    rod = (l / np.maximum(w, 1e-6) >= 1.8) & (fill >= 0.55) & (w / pxn >= 2.0)
    a = area / np.maximum(l, 1e-6)
    Dold = (1.5 * w * w * l) ** (1 / 3)
    pop = rod & (w >= 4 * pxn) & (l / w >= 2.0) & (fill >= 0.6) & (Dold >= 0.6 * lo) & (Dold <= 1.6 * hi)
    off = float(np.median(w[pop] - a[pop])) if pop.sum() >= 15 else None
    if off is None:
        return det, None, int(pop.sum())
    we = np.maximum(a + off, 0.5 * w)
    det[:, 2] = np.where(rod, (1.5 * we * we * l) ** (1 / 3), det[:, 2])
    det[:, 3] = np.where(rod, l / we, det[:, 3])
    return det, off, int(pop.sum())

print("OLD vs NEW estimator, nominal window D>=dlo (<=120), aspect >= alo")
for SEED, (det, dxy, W, Dw) in data.items():
    det2, off, npop = recompute(det)
    print("seed", SEED, "offset nm", off, "pop", npop)
    for dlo, alo in ((40, 2.5), (40, 2.0), (38, 2.5), (38, 2.0), (36, 2.5), (42, 2.5)):
        for name, dd_ in (("old", det), ("new", det2)):
            tp, nf, nt = f1(dd_, dxy, W, Dw, dlo, 120.0, alo)
            print("   dlo %d alo %.1f %s: m %d found %d true %d F1 %.3f" % (dlo, alo, name, tp, nf, nt, 2 * tp / (nf + nt)))
