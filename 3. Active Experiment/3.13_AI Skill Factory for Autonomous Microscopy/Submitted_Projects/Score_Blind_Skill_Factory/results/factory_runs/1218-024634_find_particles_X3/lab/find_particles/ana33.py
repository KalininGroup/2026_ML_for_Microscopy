import sys, os, pickle, math, importlib.util
sys.path.insert(0, os.getcwd())
import numpy as np
R = "results/factory_runs/1218-024634_find_particles_X3/"
spec = importlib.util.spec_from_file_location("t1", R + "loop2/find_particles/try1/skill.py")
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
seed = int(sys.argv[1])
d = pickle.load(open(R + "lab/find_particles/t1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]
r = t1._analyse(tiles, d["px"], tiles[0]["x"].shape[0], x0, y0, d["params"]["size_nm"], d["params"]["aspect"], debug=True)
dd = np.array(r["detections"])      # x,y,eqd,a,de,area,l,w,fill,depth
lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]


def asp(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


rows = []
for p in allp:
    if not (lo <= p["equivalent_diameter_nm"] <= hi and a_lo <= asp(p) <= a_hi):
        continue
    dist = np.hypot(dd[:, 0] - (p["x_nm"] - ox), dd[:, 1] - (p["y_nm"] - oy))
    k = int(np.argmin(dist))
    tol = 0.5 * p["equivalent_diameter_nm"] + 5
    rows.append((p["shape"], p["equivalent_diameter_nm"], asp(p), dist[k] <= tol, dd[k, 2], dd[k, 3], dd[k, 6], dd[k, 7], dd[k, 8]))
print("wanted", len(rows), "with a detection within tol:", sum(1 for q in rows if q[3]))
for shp in ("cube", "sphere", "rod"):
    sel = [q for q in rows if q[0] == shp]
    if not sel:
        continue
    hit = [q for q in sel if q[3]]
    print(shp, "wanted", len(sel), "detected", len(hit))
    if hit:
        a = np.array([[q[1], q[4], q[5], q[6], q[7], q[8]] for q in hit])
        print("   trueD median %.0f | meas D/trueD median %.2f p10 %.2f p90 %.2f | meas aspect median %.2f | l %.0f w %.0f fill %.2f" % (
            np.median(a[:, 0]), np.median(a[:, 1] / a[:, 0]), np.percentile(a[:, 1] / a[:, 0], 10), np.percentile(a[:, 1] / a[:, 0], 90),
            np.median(a[:, 2]), np.median(a[:, 3]), np.median(a[:, 4]), np.median(a[:, 5])))
    miss = [q for q in sel if not q[3]]
    if miss:
        print("   missed: trueD median %.0f" % np.median([q[1] for q in miss]))
# of the detected wanted, how many pass the window
inwin = [q for q in rows if q[3] and lo <= q[4] <= hi and q[5] >= a_lo / 1.2 and q[5] <= a_hi * 1.2]
print("detected AND classified inside window:", len(inwin))
big = (dd[:, 6] > max(300.0, 3 * hi)).sum()
print("detections with l > cut:", int(big), "of", len(dd))
