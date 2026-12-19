import pickle, sys, math, importlib.util
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("t2", SK)
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
seed = int(sys.argv[1])
size = (float(sys.argv[2]), float(sys.argv[3])); aspect = (float(sys.argv[4]), float(sys.argv[5]))
d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]; allp = d["allp"]; ox, oy = d["ox"], d["oy"]


def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0


r = t2._analyse(tiles, d["px"], 1024, x0, y0, size, aspect, debug=True)
dets = np.array(r["detections"])   # x,y,eqd,a,de,area,l,w,fill,depth
X = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
Dt = np.array([p["equivalent_diameter_nm"] for p in allp])
A = np.array([asp(p) for p in allp])
want = [(i, p) for i, p in enumerate(allp) if size[0] <= Dt[i] <= size[1] and aspect[0] <= A[i] <= aspect[1]]
print("true wanted", len(want), "detections", len(dets), "pos returned", len(r["positions_nm"]))
print("-- missed or mismatched wanted particles: trueD asp (L,d) | nearest det: dist tol eqd a l w fill depth | passes window?")
nm = 0
for i, p in want:
    dist = np.hypot(dets[:, 0] - X[i, 0], dets[:, 1] - X[i, 1])
    k = int(np.argmin(dist)); tol = 0.5 * Dt[i] + 5
    s = p["size_nm"]
    ok_pos = dist[k] <= tol
    q = dets[k]
    inwin = size[0] <= q[2] <= size[1] and aspect[0] / 1.2 <= q[3] <= aspect[1] * 1.2
    if not (ok_pos and inwin):
        nm += 1
        print("  D %.0f asp %.1f (%s) | dist %.0f tol %.0f | eqd %.0f a %.1f l %.0f w %.0f fill %.2f dep %.1f | pos_ok %s inwin %s" % (
            Dt[i], A[i], {kk: round(v) for kk, v in s.items()}, dist[k], tol, q[2], q[3], q[6], q[7], q[8], q[9], ok_pos, inwin))
print("n missed", nm)
print("-- false positives: det vs nearest true particle")
for q in dets:
    if not (size[0] <= q[2] <= size[1] and aspect[0] / 1.2 <= q[3] <= aspect[1] * 1.2):
        continue
    dist = np.hypot(X[:, 0] - q[0], X[:, 1] - q[1])
    k = int(np.argmin(dist)); tol = 0.5 * Dt[k] + 5
    good = dist[k] <= tol and size[0] <= Dt[k] <= size[1] and aspect[0] <= A[k] <= aspect[1]
    if not good:
        s = allp[k]["size_nm"]
        print("  det eqd %.0f a %.1f l %.0f w %.0f fill %.2f dep %.1f de %.0f | nearest true %s D %.0f asp %.1f dist %.0f tol %.0f %s" % (
            q[2], q[3], q[6], q[7], q[8], q[9], q[4], allp[k]["shape"], Dt[k], A[k], dist[k], tol, {kk: round(v) for kk, v in s.items()}))
