"""m5: what does _detect return at the position of ZnO rods that are returned as compact blobs? (tile 0, seed 344)"""
import importlib.util
import pickle
import sys

import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
SK = sys.argv[1]
spec = importlib.util.spec_from_file_location("skx", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = 344
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
ox, oy = r["truth"]["offset_nm"]
x0, y0 = r["x0y0"]
M = np.array(r["out"]["image_to_stage"]); pxn = r["out"]["pixel_nm"]
tile0 = [t for t in r["tiles"] if t[0] == (0, 0)][0][1].astype(np.float64)
n = tile0.shape[0]
Minv = np.linalg.inv(M)
dets = mod._detect(tile0, pxn * 1e-9)
print("n detections tile0", len(dets))
D = np.array([[d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]] for d in dets])
cnt = 0
for p in r["particles"]:
    if p["population"] != "ZnO rod":
        continue
    v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
    pr, pc = (v @ Minv) / pxn + (n - 1) / 2.0
    if not (60 < pr < n - 60 and 60 < pc < n - 60):
        continue
    Dd = float(p["equivalent_diameter_nm"])
    if not (25 < Dd < 40):
        continue
    dist = np.hypot(D[:, 0] - pr, D[:, 1] - pc) * pxn
    near = np.nonzero(dist <= 0.5 * Dd + 5 + 60)[0]
    s = p["size_nm"]
    print("rod true D %.0f d %.0f L %.0f at px (%.0f,%.0f); detections within tol+60nm:" % (Dd, s.get("d", 0), s.get("L", 0), pr, pc))
    for q in near:
        d = D[q]
        print("    dist %.0f nm  dA %.0f L %.0f W %.0f dark %.1f Lx %.0f Wx %.0f" % (dist[q], d[2], d[3], d[4], d[5], d[6], d[7]))
    cnt += 1
    if cnt >= 8:
        break
