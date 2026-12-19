import pickle, sys, math, importlib.util
import numpy as np
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("t1", SK)
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
seed = int(sys.argv[1])
d = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
x0, y0 = d["x0y0"]
r = t1._analyse(tiles, d["px"], 1024, x0, y0, d["params"]["size_nm"], d["params"]["aspect"], debug=True)
allp, ox, oy, params = d["allp"], d["ox"], d["oy"], d["params"]
X = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
shape = [p["shape"] for p in allp]
D = np.array([p["equivalent_diameter_nm"] for p in allp])
def asp(p):
    s = p["size_nm"]
    return s["L"] / s["d"] if "L" in s else 1.0
print("P", r["blur_P_nm"])
# every classified detection that passes size window (eqd) -- list what it is
dets = r["detections"]  # x,y,eqd,a,de,dA,L,W,dark
lo, hi = params["size_nm"]
cnt = {}
for q in dets:
    if not (lo / 1.15 <= q[2] <= hi * 1.15 and q[3] >= params["aspect"][0] / 1.25):
        continue
    dd = np.hypot(X[:, 0] - q[0], X[:, 1] - q[1])
    j = int(np.argmin(dd)); dd2 = np.sort(dd)
    ok = dd[j] <= 0.5 * D[j] + 5 and lo <= D[j] <= hi and asp(allp[j]) >= params["aspect"][0]
    key = (shape[j] if dd[j] < 40 else "none", "OK" if ok else "FP")
    cnt[key] = cnt.get(key, 0) + 1
    if not ok and cnt[key] <= 12:
        print("FP: eqd %.0f a %.1f | dA %.0f L %.0f W %.0f | nearest %s dist %.0f D %.0f d %s L %s | 2nd dist %.0f" % (
            q[2], q[3], q[5], q[6], q[7], shape[j], dd[j], D[j], allp[j]["size_nm"].get("d"), allp[j]["size_nm"].get("L"), dd2[1]))
print(cnt)
# missed wanted
miss = 0
for j, p in enumerate(allp):
    if not (lo <= D[j] <= hi and asp(p) >= params["aspect"][0]):
        continue
    dd = np.hypot(np.array([q[0] for q in dets]) - X[j, 0], np.array([q[1] for q in dets]) - X[j, 1])
    k = int(np.argmin(dd)); q = dets[k]
    passed = lo / 1.15 <= q[2] <= hi * 1.15 and q[3] >= params["aspect"][0] / 1.25
    if dd[k] > 0.5 * D[j] + 5 or not passed:
        miss += 1
        print("MISS: true D %.0f d %.0f L %.0f | det dist %.0f eqd %.0f a %.1f dA %.0f L %.0f W %.0f" % (
            D[j], p["size_nm"]["d"], p["size_nm"]["L"], dd[k], q[2], q[3], q[5], q[6], q[7]))
print("missed", miss)
