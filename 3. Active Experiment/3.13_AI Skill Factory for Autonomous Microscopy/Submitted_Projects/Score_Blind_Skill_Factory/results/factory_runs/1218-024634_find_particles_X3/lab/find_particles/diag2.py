import pickle, sys, math, importlib.util
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("t2", SK)
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
seed = int(sys.argv[1]); lo, hi = float(sys.argv[2]), float(sys.argv[3]); alo, ahi = float(sys.argv[4]), float(sys.argv[5])
d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]
r = t2._analyse(tiles, d["px"], 1024, x0, y0, (lo, hi), (alo, ahi), debug=True)
dets = np.array(r["detections"])   # x,y,eqd,a,de,area,l,w,fill,depth


def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0


X = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
pas = []
for q in dets:
    ok = lo <= q[2] <= hi and alo / t2.ASPECT_SCATTER <= q[3] <= ahi * t2.ASPECT_SCATTER
    pas.append(ok)
pas = np.array(pas)
print("passing detections", pas.sum())
print("--- missed wanted particles (no passing detection within tolerance)")
for j, p in enumerate(allp):
    if not (lo <= p["equivalent_diameter_nm"] <= hi and alo <= asp(p) <= ahi):
        continue
    tol = 0.5 * p["equivalent_diameter_nm"] + 5
    dist = np.hypot(dets[:, 0] - X[j, 0], dets[:, 1] - X[j, 1])
    ok = np.nonzero((dist <= tol) & pas)[0]
    if len(ok):
        continue
    k = int(np.argmin(dist))
    s = p["size_nm"]
    print("MISS %s D %.0f %s | nearest det dist %.0f: eqd %.0f a %.1f l %.0f w %.0f fill %.2f area %.0f depth %.1f" % (
        p["shape"], p["equivalent_diameter_nm"], {kk: round(v) for kk, v in s.items()}, dist[k], dets[k, 2], dets[k, 3], dets[k, 6], dets[k, 7], dets[k, 8], dets[k, 5], dets[k, 9]))
print("--- false positives")
cnt = 0
for i in np.nonzero(pas)[0]:
    q = dets[i]
    dist = np.hypot(X[:, 0] - q[0], X[:, 1] - q[1])
    j = int(np.argmin(dist)); p = allp[j]
    if dist[j] <= 0.5 * p["equivalent_diameter_nm"] + 5 and lo <= p["equivalent_diameter_nm"] <= hi and alo <= asp(p) <= ahi:
        continue
    cnt += 1
    if cnt <= 40:
        print("FP det eqd %.0f a %.1f l %.0f w %.0f fill %.2f | nearest %s D %.0f %s dist %.0f" % (
            q[2], q[3], q[6], q[7], q[8], p["shape"], p["equivalent_diameter_nm"], {kk: round(v) for kk, v in p["size_nm"].items()}, dist[j]))
print("n FP", cnt)
