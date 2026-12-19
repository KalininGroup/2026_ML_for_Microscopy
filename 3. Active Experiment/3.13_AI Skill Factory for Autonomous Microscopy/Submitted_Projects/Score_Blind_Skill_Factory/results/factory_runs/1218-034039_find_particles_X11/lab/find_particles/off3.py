import json, sys, math
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
key = sys.argv[2] if len(sys.argv) > 2 else "n1024_t0.5"
z = np.load(LAB + "e3_seed%d.npz" % seed, allow_pickle=True)
truth = json.loads(str(z["truth"])); params = json.loads(str(z["params"]))
mt = json.loads(str(z["mt_" + key])) if ("mt_" + key) in z.files else None
a = z[key].astype(float)
H = a.shape[0]
fld = 3006.49877956964
pxt = fld / H
print(params, key, a.shape, "median", np.median(a))
# truth in true frame: skill-frame x = x_nm - ox. mtruth centre_nm is in the true frame.
cen = np.array(mt["centre_nm"]); parts = mt["objects"]["particles"]
print("n objects in view", len(parts), "centre", cen)
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts]); D = np.array([p["equivalent_diameter_nm"] for p in parts])
A = np.array([(p["size_nm"].get("L", 0) / max(p["size_nm"].get("d", 1), 1e-6)) if "L" in p["size_nm"] else 1.0 for p in parts])
SH = np.array([p["shape"] for p in parts])
valid = a > 0.5 * np.median(a)
bg = ndi.gaussian_filter(np.where(valid, a, np.median(a)), 30)
r = np.where(valid, a / bg - 1, 0.0)
sig_raw = 1.4826 * np.median(np.abs(r[valid] - np.median(r[valid])))
rs = ndi.gaussian_filter(r, 1.0)
sig_s = 1.4826 * np.median(np.abs(rs[valid] - np.median(rs[valid])))
print("noise sigma raw %.5f (poisson expect %.5f), smoothed(1) %.5f" % (sig_raw, 1 / math.sqrt(np.median(a)), sig_s))
# orientation search
big = D > 25
best = (-1e9, None)
c0 = (H - 1) / 2
for mir in (1, -1):
    for th in np.arange(0, 360, 1.0):
        t = math.radians(th)
        Rm = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) @ np.diag([1, mir])
        q = (P[big] - cen) @ Rm.T / pxt + c0
        col, row = q[:, 0], q[:, 1]
        ok = (col > 5) & (col < H - 6) & (row > 5) & (row < H - 6)
        if ok.sum() < 5:
            continue
        v = ndi.map_coordinates(rs, [row[ok], col[ok]], order=1)
        sc = -v.mean() / sig_s
        if sc > best[0]:
            best = (sc, (mir, th, Rm))
print("best orientation score %.2f" % best[0], "mirror", best[1][0], "theta", best[1][1])
Rm = best[1][2]
# refine with shifts: use local min search
q = (P - cen) @ Rm.T / pxt + c0
col, row = q[:, 0], q[:, 1]
ok = (col > 15) & (col < H - 16) & (row > 15) & (row < H - 16)
# local best-in-3x3 offset statistics
offs = []
for i in np.where(ok & (D > 30))[0]:
    ri, ci = int(round(row[i])), int(round(col[i]))
    w = rs[ri - 4:ri + 5, ci - 4:ci + 5]
    k = np.unravel_index(np.argmin(w), w.shape)
    offs.append((k[0] - 4, k[1] - 4))
offs = np.array(offs)
print("local min offset median (row, col)", np.median(offs, axis=0), "mean", offs.mean(axis=0))
dr, dc = np.median(offs, axis=0)
row = row + dr; col = col + dc
# contrast stats by diameter bin / shape
print("shape/dbin: n, median depth in sigma (smoothed 1px, value at centre), depth in %% (raw smoothed)")
for sh in ("sphere", "cube", "rod"):
    for lo_, hi_ in ((0, 10), (10, 20), (20, 40), (40, 80), (80, 400)):
        sel = ok & (SH == sh) & (D >= lo_) & (D < hi_)
        if sel.sum() < 3:
            continue
        v = np.array([rs[int(round(row[i])) - 1:int(round(row[i])) + 2, int(round(col[i])) - 1:int(round(col[i])) + 2].min() for i in np.where(sel)[0]])
        print(sh, lo_, hi_, "n", sel.sum(), "median depth %.2f sigma, %.3f%%" % (np.median(v) / sig_s, 100 * np.median(v)), " p10/p90 %.1f / %.1f sigma" % (np.percentile(v, 10) / sig_s, np.percentile(v, 90) / sig_s))
# background reference at random places
rng = np.random.default_rng(0)
vv = []
for _ in range(2000):
    ri, ci = rng.integers(20, H - 20, 2)
    if valid[ri, ci]:
        vv.append(rs[ri - 1:ri + 2, ci - 1:ci + 2].min())
print("random 3x3 min depth: median %.2f sigma p90 %.2f sigma" % (np.median(vv) / sig_s, np.percentile(vv, 10) / sig_s))
np.save(LAB + "rot_seed%d.npy" % seed, np.array([best[1][0], best[1][1], dr, dc]))
