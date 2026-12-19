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
    r = t2._analyse(tiles, d["px"], 1024, x0, y0, size, aspect, debug=False)
    print("  query", size, aspect, "true/found/matched/f1", f1_of(r["positions_nm"], size, aspect))
# measurement quality on rods: nearest detection to each true rod
X = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
D = np.array([p["equivalent_diameter_nm"] for p in allp])
dd = np.array(dets)
errs = {"rod": [], "cube": [], "sphere": []}
for j, p in enumerate(allp):
    dist = np.hypot(dd[:, 0] - X[j, 0], dd[:, 1] - X[j, 1])
    k = int(np.argmin(dist))
    if dist[k] <= 0.5 * D[j] + 5 and dist[k] == dist.min():
        # unique nearest in both directions? check second nearest truth
        s = p["size_nm"]
        if p["shape"] == "rod":
            errs["rod"].append((s["L"], s["d"], D[j], dd[k, 6], dd[k, 7], dd[k, 2], dd[k, 3]))
        else:
            errs[p["shape"]].append((D[j], dd[k, 2], dd[k, 5], dd[k, 8]))
for kname in ("rod",):
    a = np.array(errs[kname])
    if len(a):
        print(" rods matched", len(a), "| true L vs meas l: median ratio %.2f ; true d vs meas w: median ratio %.2f ; D ratio %.2f ; spread D %.2f" % (
            np.median(a[:, 3] / a[:, 0]), np.median(a[:, 4] / a[:, 1]), np.median(a[:, 5] / a[:, 2]), np.std(a[:, 5] / a[:, 2])))
for kname in ("cube", "sphere"):
    a = np.array(errs[kname])
    if len(a):
        print(" %s matched %d | D meas/true median %.2f spread %.2f" % (kname, len(a), np.median(a[:, 1] / a[:, 0]), np.std(a[:, 1] / a[:, 0])))
