import importlib.util
import pickle
import sys
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-024554_find_particles_X1/loop5/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
ox, oy = r["truth"]["offset_nm"]
x0, y0 = r["x0y0"]
M = np.array(r["out"]["image_to_stage"]); pxn = r["out"]["pixel_nm"]; px = pxn * 1e-9
e_all = r["out"]["fringe_inflation_nm"]
tile0 = [t for t in r["tiles"] if t[0] == (0, 0)][0][1].astype(float)
n = tile0.shape[0]
Minv = np.linalg.inv(M)
det = mod._detect(tile0, px)
print("n blobs in tile0", len(det), "e", e_all)
B = np.array([[d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]] for d in det])  # r,c,dA,L,W,dark,Lx,Wx
rows = []
for p in r["particles"]:
    v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
    pr, pc = (v @ Minv) / pxn + (n - 1) / 2.0
    if 14 < pr < n - 14 and 14 < pc < n - 14 and p["material"] == "MgO":
        D = float(p["equivalent_diameter_nm"])
        a = p["size_nm"]["a"]
        rad = 0.5 * D + 5
        dist = np.hypot(B[:, 0] - pr, B[:, 1] - pc) * pxn
        near = np.where(dist <= rad)[0]
        rows.append((D, a, pr, pc, near, dist))
rows.sort(key=lambda q: q[0])
print("D, edge a | n_near | blob dA, Lx, Wx, dark (best)")
tot = 0
res = []
for D, a, pr, pc, near, dist in rows:
    if D < 33:
        continue
    if len(near) == 0:
        res.append((D, a, 0, np.nan, np.nan, np.nan))
        continue
    j = near[np.argmin(dist[near])]
    res.append((D, a, len(near), B[j, 2], B[j, 6], B[j, 7]))
res = np.array(res)
for q in res[:: max(1, len(res) // 45)]:
    print("D %.0f a %.0f | n %d | dA %.0f Lx %.0f Wx %.0f | dA-e %.0f" % (q[0], q[1], q[2], q[3], q[4], q[5], q[3] - e_all))
good = res[:, 2] > 0
print("fraction with a blob:", good.mean(), "of", len(res))
for lo, hi in [(33, 40), (40, 50), (50, 60), (60, 120)]:
    s = good & (res[:, 0] >= lo) & (res[:, 0] < hi)
    t = (res[:, 0] >= lo) & (res[:, 0] < hi)
    if s.sum():
        print("D %d-%d: n=%d blob-found %d; dA-e / D median %.2f p10 %.2f p90 %.2f; frag>1: %d; Lx-e / (a) %.2f" % (
            lo, hi, t.sum(), s.sum(), np.median((res[s, 3] - e_all) / res[s, 0]), np.percentile((res[s, 3] - e_all) / res[s, 0], 10), np.percentile((res[s, 3] - e_all) / res[s, 0], 90), (res[s, 2] > 1).sum(),
            np.median((res[s, 4] - e_all) / res[s, 1])))
