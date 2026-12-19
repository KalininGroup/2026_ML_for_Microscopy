import pickle, sys, math, importlib.util
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = sys.argv[2] if len(sys.argv) > 2 else "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("t2", SK)
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
seed = int(sys.argv[1])
d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]


def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0


def f1_of(pos, size, aspect):
    ps = [p for p in allp if size[0] <= p["equivalent_diameter_nm"] <= size[1] and aspect[0] <= asp(p) <= aspect[1]]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x_nm"] - ox - x, p["y_nm"] - oy - y) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(ps), len(pos), tp, round(f1, 3)


queries = [((10, 30), (1, 1.6)), ((20, 60), (1, 1.6)), ((40, 120), (1, 1.6)), ((10, 30), (3, 50)), ((20, 60), (3, 50)), ((40, 120), (3, 50))]
r = t2._analyse(tiles, d["px"], 1024, x0, y0, (20, 60), (1, 1.6), debug=True)
print("seed", seed, "ndet", r["n_detected"], r["n_kinds"], "links", r["links"])
dets = r["detections"]   # x,y,eqd,a,de,area,l,w,fill,depth
for size, aspect in queries:
    pos = []
    for q in dets:
        if not (size[0] <= q[2] <= size[1]):
            continue
        if not (q[3] >= aspect[0] / t2.ASPECT_SCATTER and q[3] <= aspect[1] * t2.ASPECT_SCATTER):
            continue
        if abs(q[0] - x0 * 1e9) > 3000 or abs(q[1] - y0 * 1e9) > 3000:
            continue
        pos.append((q[0], q[1]))
    print("  query", size, aspect, "true/found/matched/f1", f1_of(pos, size, aspect))
X = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
D = np.array([p["equivalent_diameter_nm"] for p in allp])
dd = np.array(dets)
rods, cubes, sph = [], [], []
for j, p in enumerate(allp):
    dist = np.hypot(dd[:, 0] - X[j, 0], dd[:, 1] - X[j, 1])
    k = int(np.argmin(dist))
    if dist[k] > 0.5 * D[j] + 5:
        continue
    s = p["size_nm"]
    if p["shape"] == "rod":
        rods.append((s["L"], s["d"], D[j], dd[k, 6], dd[k, 7], dd[k, 2], dd[k, 3]))
    elif p["shape"] == "cube":
        cubes.append((D[j], dd[k, 2], dd[k, 5], dd[k, 8], dd[k, 6], dd[k, 7]))
    else:
        sph.append((D[j], dd[k, 2], dd[k, 5], dd[k, 8]))
a = np.array(rods)
print(" rods matched", len(a), "| l/L %.2f ; w/d %.2f ; D %.2f spread %.2f ; aspect meas median %.2f (5th-95th %.2f-%.2f)" % (
    np.median(a[:, 3] / a[:, 0]), np.median(a[:, 4] / a[:, 1]), np.median(a[:, 5] / a[:, 2]), np.std(a[:, 5] / a[:, 2]),
    np.median(a[:, 6]), np.percentile(a[:, 6], 5), np.percentile(a[:, 6], 95)))
a = np.array(cubes)
Dt = a[:, 0]; A = a[:, 2]
print(" cubes matched", len(a), "| meas D (as classified)/true %.2f spread %.2f ; cube formula %.2f ; sphere formula %.2f ; fill median %.2f pct10/90 %.2f/%.2f" % (
    np.median(a[:, 1] / Dt), np.std(a[:, 1] / Dt), np.median(1.2407 * np.sqrt(A) / Dt), np.median(np.sqrt(4 * A / np.pi) / Dt),
    np.median(a[:, 3]), np.percentile(a[:, 3], 10), np.percentile(a[:, 3], 90)))
for lo_, hi_ in ((20, 30), (30, 40), (40, 60)):
    sel = (Dt >= lo_) & (Dt < hi_)
    if sel.sum() > 3:
        print("    cube D in [%d,%d) n=%d: cube-formula/true median %.2f (p10 %.2f p90 %.2f); fill median %.2f" % (
            lo_, hi_, sel.sum(), np.median(1.2407 * np.sqrt(A[sel]) / Dt[sel]), np.percentile(1.2407 * np.sqrt(A[sel]) / Dt[sel], 10),
            np.percentile(1.2407 * np.sqrt(A[sel]) / Dt[sel], 90), np.median(a[sel, 3])))
a = np.array(sph)
Dt = a[:, 0]; A = a[:, 2]
print(" spheres matched", len(a), "| meas D/true %.2f spread %.2f ; fill median %.2f" % (np.median(a[:, 1] / Dt), np.std(a[:, 1] / Dt), np.median(a[:, 3])))
for lo_, hi_ in ((4, 8), (8, 12), (12, 20)):
    sel = (Dt >= lo_) & (Dt < hi_)
    if sel.sum() > 3:
        print("    sphere D in [%d,%d) n=%d: meas/true median %.2f (p10 %.2f p90 %.2f) ; meas median %.1f nm" % (
            lo_, hi_, sel.sum(), np.median(a[sel, 1] / Dt[sel]), np.percentile(a[sel, 1] / Dt[sel], 10), np.percentile(a[sel, 1] / Dt[sel], 90), np.median(a[sel, 1])))
