import importlib.util, json, sys, math
import numpy as np
from scipy import ndimage as ndi
from factory.twin import bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
d0 = np.load(LAB + "dbg0.npy"); d1 = np.load(LAB + "dbg1.npy")
px = 2.93603396
rel0, rel1 = mod._flat(d0), mod._flat(d1)
# registration of frame 1 on frame 0 (half-size, full field) as in the axis calibration
s0 = mod._prep(ndi.zoom(rel0, 0.5, order=1), 1.0)
d1s = d1.reshape(512, 2, 512, 2).mean(axis=(1, 3))
s1 = mod._prep(mod._flat(d1s), 1.0)
r = mod._xcorr(s0, s1, maxlag=None, min_overlap=0.3)
print("full-field shift (px at 1024)", r[0] * 2, r[1] * 2, "z", r[2])
p0, p1 = mod._prep(rel0, 1.5), mod._prep(rel1, 1.5)
r2 = mod._register(p0, p1, (r[0] * 2, r[1] * 2), 40)
print("refined", r2)
# detection against truth for frame 0 (truth centre = stage readout + offset)
truth = json.load(open(LAB + "out_157.json"))["truth"] if False else None
cx, cy = (-9.476331341658576e-07 * 1e9, 1.4479276899647622e-06 * 1e9)
# offset of seed 157 from out file if present
import os
off = (0.0, 0.0)
if os.path.exists(LAB + "out_157.json"):
    tr = json.load(open(LAB + "out_157.json"))["truth"]
    off = tuple(tr["offset_nm"]); cx, cy = tr["centre_nm"]
tcx, tcy = cx + off[0], cy + off[1]
ps = sk._particles("MgO_Au_ZnO_powder", tcx - 1600, tcy - 1600, tcx + 1600, tcy + 1600)
print("true particles in window", len(ps), "centre", tcx, tcy)
for size, asp in [([20, 60], [1, 1.6]), ([20, 60], [3, 50]), ([10, 30], [1, 1.6]), ([40, 120], [1, 1.6])]:
    split = asp[0] < 2
    blobs, sg = mod._segment(rel0, px, split, float(size[0]))
    w = [b for b in blobs if b["edge"] >= 6 and mod._wanted(b, size, asp)]
    tr_w = [p for p in ps if size[0] <= p["equivalent_diameter_nm"] <= size[1] and asp[0] <= sk._aspect(p) <= asp[1]]
    best = None
    for ang in range(0, 360, 2):
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        for fl in (1, -1):
            pos = []
            for b in w:
                u, v = (b['x'] - 511.5) * px, fl * (b['y'] - 511.5) * px
                pos.append((tcx + ca * u - sa * v, tcy + sa * u + ca * v))
            used, tp = set(), 0
            for (x, y) in pos:
                for i, p in enumerate(tr_w):
                    if i not in used and math.hypot(p['x_nm'] - x, p['y_nm'] - y) <= 0.5 * p['equivalent_diameter_nm'] + 5:
                        used.add(i); tp += 1; break
            if best is None or tp > best[0]:
                best = (tp, ang, fl)
    print(size, asp, "blobs", len(blobs), "wanted det", len(w), "true wanted in window", len(tr_w), "best match", best, "prec", round(best[0]/max(len(w),1),2), "recall(in img ~88%)", round(best[0]/max(0.88*len(tr_w),1),2), "sigma", round(sg, 4))
