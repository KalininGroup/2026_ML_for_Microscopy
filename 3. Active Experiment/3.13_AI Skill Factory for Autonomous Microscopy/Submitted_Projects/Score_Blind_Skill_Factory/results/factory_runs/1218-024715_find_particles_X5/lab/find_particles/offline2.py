import importlib.util, json, math, collections
import numpy as np
from scipy import ndimage as ndi
from factory.twin import bench
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
d0 = np.load(LAB + "dbg0.npy"); px = 2.93603396
rel = mod._flat(d0)
sm = ndi.gaussian_filter(rel, 1.0)
tr = json.load(open(LAB + "out_157.json"))["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
ps = sk._particles("MgO_Au_ZnO_powder", tcx - 1600, tcy - 1600, tcx + 1600, tcy + 1600)
ang, fl = math.radians(84), -1
ca, sa = math.cos(ang), math.sin(ang)
rows = []
for p in ps:
    dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
    u = ca * dx + sa * dy
    v = -sa * dx + ca * dy
    col, row = u / px + 511.5, fl * v / px + 511.5
    if 8 < col < 1015 and 8 < row < 1015:
        r, c = int(round(row)), int(round(col))
        depth = -sm[r - 3:r + 4, c - 3:c + 4].min()
        rows.append((p["shape"], p["equivalent_diameter_nm"], depth, p["size_nm"], p["material"]))
print("true in image", len(rows))
for shape in ("cube", "sphere", "rod"):
    for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 60), (60, 200)):
        sel = [r for r in rows if r[0] == shape and lo <= r[1] < hi]
        if sel:
            dep = np.array([r[2] for r in sel])
            print(shape, lo, hi, "n", len(sel), "depth pct (10,50,90)", np.round(np.percentile(dep, [10, 50, 90]), 3), "frac depth>0.02", round(float((dep > 0.02).mean()), 2))
mats = collections.Counter(r[4] for r in rows); print(mats)
for mat in mats:
    sel = [r for r in rows if r[4] == mat and r[1] >= 20]
    if sel: print(mat, "n>=20", len(sel), "median depth", np.round(np.median([r[2] for r in sel]), 3))
