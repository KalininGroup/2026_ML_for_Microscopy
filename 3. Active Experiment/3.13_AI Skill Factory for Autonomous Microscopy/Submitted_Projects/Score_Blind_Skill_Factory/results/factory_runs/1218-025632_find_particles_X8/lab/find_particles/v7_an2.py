"""Offline: measured (d, aspect) of detected blobs against the truth of the matched particle (any class), v6 detector with
the size window opened. Shows the bias and scatter of the size / aspect measurement."""
import importlib.util
import math
import pickle
import sys
import warnings
import numpy as np

warnings.simplefilter("ignore")
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
R = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop3/find_particles/"
spec = importlib.util.spec_from_file_location("v6", R + "try1/skill.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)
v6.TOL_LO, v6.TOL_HI = 0.3, 4.0


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


seed = int(sys.argv[1])
D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
img, px, par = D["survey"], D["px"], D["params"]
res = D["res"]
P = np.array(res["axes_matrix_P"])
Xc = np.array(res.get("mag_offset_nm", [0, 0]))
cx, cy = D["centre"]
n = img.shape[0]
dmin, dmax = par["size_nm"]
want_rods = par["aspect"][0] >= 2.0
parts = D["particles"]
pix = []
for p in parts:
    t = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
    q = -(P @ (t + Xc)) / px
    pix.append((q[0] + (n - 1) / 2.0, q[1] + (n - 1) / 2.0))
pix = np.array(pix)
d_all = np.array([p["equivalent_diameter_nm"] for p in parts])
a_all = np.array([aspect(p) for p in parts])
pop = np.array([p["population"] for p in parts])
objs, nall, mad, inf = v6._detect(img, px, dmin, dmax, want_rods, 0.0 if want_rods else 100.0)
print("seed", seed, par, "objects", len(objs), "hi_sig", inf.get("hi_sig"), "depth_cut", inf.get("depth_cut"))
rows = []
for (cr, cc, d, asp) in objs:
    dd = np.hypot(pix[:, 0] - cr, pix[:, 1] - cc) * px
    j = int(np.argmin(dd))
    if dd[j] <= 0.5 * d_all[j] + 5:
        rows.append((d, asp, d_all[j], a_all[j], pop[j]))
    else:
        rows.append((d, asp, np.nan, np.nan, "none"))
rows_m = [r for r in rows if r[4] != "none"]
print(" detections", len(rows), "matched to some true particle", len(rows_m))
A = np.array([(r[0], r[1], r[2], r[3]) for r in rows_m])
ratio = A[:, 0] / A[:, 2]
print(" d_meas/d_true: median %.2f  p10 %.2f  p90 %.2f" % (np.median(ratio), np.percentile(ratio, 10), np.percentile(ratio, 90)))
for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 45), (45, 70), (70, 200)):
    s = (A[:, 2] >= lo) & (A[:, 2] < hi)
    if s.sum() >= 3:
        print("  true d %3d-%3d: n %3d  d_meas/d_true median %.2f (p10 %.2f p90 %.2f)  asp_meas median %.2f  asp_true median %.2f" % (
            lo, hi, s.sum(), np.median(ratio[s]), np.percentile(ratio[s], 10), np.percentile(ratio[s], 90), np.median(A[s, 1]), np.median(A[s, 3])))
for pp in sorted(set(r[4] for r in rows_m)):
    s = np.array([r[4] == pp for r in rows_m])
    print("  pop", pp, "n", int(s.sum()), "d_meas/d_true median %.2f" % np.median(ratio[s]), "asp_meas median %.2f true %.2f" % (np.median(A[s, 1]), np.median(A[s, 3])))
# how many wanted-class true particles (inside +-3um box) are detected at all (any size) and with what d error
wanted = (d_all >= dmin) & (d_all <= dmax) & (a_all >= par["aspect"][0]) & (a_all <= par["aspect"][1])
box = (np.abs(np.array([p["x_nm"] - cx for p in parts])) <= 3000) & (np.abs(np.array([p["y_nm"] - cy for p in parts])) <= 3000)
w = wanted & box
det = np.zeros(len(parts), bool)
for (cr, cc, d, asp) in objs:
    dd = np.hypot(pix[:, 0] - cr, pix[:, 1] - cc) * px
    j = int(np.argmin(dd))
    if dd[j] <= 0.5 * d_all[j] + 5:
        det[j] = True
print(" wanted in box", int(w.sum()), "detected (any size/aspect)", int((w & det).sum()))
# for wanted & detected: where does the measurement put them against the window
inw, tot = 0, 0
miss_d_lo, miss_d_hi, miss_a = 0, 0, 0
for (cr, cc, d, asp) in objs:
    dd = np.hypot(pix[:, 0] - cr, pix[:, 1] - cc) * px
    j = int(np.argmin(dd))
    if dd[j] <= 0.5 * d_all[j] + 5 and w[j]:
        tot += 1
        okd = 0.9 * dmin <= d <= 1.1 * dmax
        oka = (asp >= 0.85 * par["aspect"][0]) if want_rods else (asp <= max(1.7, 1.1 * par["aspect"][1]))
        if okd and oka:
            inw += 1
        else:
            miss_d_lo += int(d < 0.9 * dmin)
            miss_d_hi += int(d > 1.1 * dmax)
            miss_a += int(not oka)
print(" wanted&detected", tot, "pass the v6 window", inw, "fail: d too small", miss_d_lo, "d too big", miss_d_hi, "aspect", miss_a)
