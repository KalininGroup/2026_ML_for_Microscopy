"""Measured vs true size / aspect of detected rods (new detector), seed given."""
import math
import pickle
import sys
import warnings
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles")
warnings.simplefilter("ignore")
from offline_eval import load, LAB, R, aspect

mod = load(sys.argv[2], "mm")
D = pickle.load(open(LAB + "exp1_seed%s.pkl" % sys.argv[1], "rb"))
res, img, px, parts, par = D["res"], D["survey"], D["px"], D["particles"], D["params"]
P = np.array(res["axes_matrix_P"])
Xc = np.array(res.get("mag_offset_nm", [0, 0]))
ox, oy = D["offset"]
cx0, cy0 = D["truth"]["centre_nm"]
dmin, dmax = par["size_nm"]
want_rods = par["aspect"][0] >= 2.0
asp_sel = 0.85 * par["aspect"][0] if want_rods else max(1.7, 1.1 * par["aspect"][1])
objs, nall, mad, inf = mod._detect(img, px, dmin, dmax, want_rods, asp_sel)
n = img.shape[0]
PP = np.array([[p["x_nm"], p["y_nm"]] for p in parts])
rows = []
for (cr, cc, d, asp) in objs:
    q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
    X = -px * (P.T @ q0) - Xc
    if abs(X[0]) > 3000 or abs(X[1]) > 3000:
        continue
    x, y = cx0 + X[0] + ox, cy0 + X[1] + oy
    dd = np.hypot(PP[:, 0] - x, PP[:, 1] - y)
    j = int(np.argmin(dd))
    p = parts[j]
    tol = 0.5 * p["equivalent_diameter_nm"] + 5
    rows.append((d, asp, p["population"] if dd[j] <= tol else "none", p["equivalent_diameter_nm"], aspect(p),
                 p["size_nm"].get("L", 0), p["size_nm"].get("d", p["size_nm"].get("a", 0)), dd[j]))
print("n returned", len(rows))
for r in sorted(rows, key=lambda r: r[2]):
    if r[2] == "ZnO rod" or r[2] == "none" or True:
        print("meas d %5.1f asp %4.1f | %-9s true d_eq %5.1f asp %4.1f L %5.1f w %5.1f  dist %.0f" % r)
