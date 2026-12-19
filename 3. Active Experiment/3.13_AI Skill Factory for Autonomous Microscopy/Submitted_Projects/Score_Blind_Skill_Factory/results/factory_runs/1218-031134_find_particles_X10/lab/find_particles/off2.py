"""Contrast of the wanted particles in the recorded tiles (seed 270): why are only 30/167 detected?"""
import importlib.util, math, sys
import numpy as np
from scipy import ndimage as ndi
from factory.twin import bench

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try3", "results/factory_runs/1218-031134_find_particles_X10/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
A = np.array([[0.1086, 0.9941], [0.9941, -0.1086]])
Ainv = np.linalg.inv(A)
seed = 270
z = np.load(LAB + "t3rec_seed%d.npz" % seed)
imgs, pix, cen_t, off, c0 = z["imgs"], z["pix"], z["centres"], z["offset"], z["centre"]
cx0, cy0 = c0 + off
allp = sk._particles("MgO_Au_ZnO_powder", cx0 - 3000, cy0 - 3000, cx0 + 3000, cy0 + 3000)
n = imgs.shape[1]; cc = (n - 1) / 2
rows = []
for k in (0, 1, 4):
    img = imgs[k].astype(float)
    c = mod._flat(img, 600.0 / pix[k])
    sm = ndi.gaussian_filter(c, 1.5)
    sig = 1.4826 * np.median(np.abs(sm - np.median(sm)))
    print("tile", k, "sigma(sm) %.5f" % sig, "raw sigma c %.5f" % (1.4826 * np.median(np.abs(c - np.median(c)))))
    for p in allp:
        d = np.array([p["x_nm"], p["y_nm"]]) - cen_t[k]
        q = Ainv @ d / pix[k] + cc
        x, y = q
        if 20 < x < n - 20 and 20 < y < n - 20:
            r = max(2, int(0.5 * p["equivalent_diameter_nm"] / pix[k]))
            patch = sm[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1]
            rows.append((p["population"], p["equivalent_diameter_nm"], -patch.min() / sig, -np.median(patch) / sig, k))
import collections
rows_a = rows
for pop in ("MgO cube", "ZnO rod", "Au sphere"):
    r = [t for t in rows_a if t[0] == pop]
    if not r: continue
    e = np.array([t[1] for t in r]); dm = np.array([t[2] for t in r]); dmed = np.array([t[3] for t in r])
    print(pop, len(r))
    for lo, hi in ((0, 20), (20, 30), (30, 40), (40, 60), (60, 120)):
        s = (e >= lo) & (e < hi)
        if s.sum():
            print("   eqd %d-%d n=%d  depth(min) pct10/50/90 %s  frac>3.8: %.2f   median-depth pct50 %.1f" % (
                lo, hi, s.sum(), np.percentile(dm[s], [10, 50, 90]).round(1), (dm[s] > 3.8).mean(), np.median(dmed[s])))
