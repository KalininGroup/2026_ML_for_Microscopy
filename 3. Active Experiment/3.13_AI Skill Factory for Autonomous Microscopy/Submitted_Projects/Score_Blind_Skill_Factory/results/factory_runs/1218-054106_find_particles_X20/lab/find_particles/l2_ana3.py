"""Bias / scatter of the measured rod width vs the true width for several PROFILE_LEVEL values (saved tiles, no twin)."""
import importlib.util
import math
import sys

import numpy as np

from ana2 import f1_of, load

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skx", sys.argv[1])
skx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skx)
level = float(sys.argv[2])
skx.PROFILE_LEVEL = level
seed = int(sys.argv[3])
d = load(seed)
z = np.load(LAB + "tiles_seed%d.npz" % seed)
tiles = []
for name in sorted(z.files, key=lambda s: int(s.split("_")[0][1:])):
    k, i, j = name[1:].split("_")
    tiles.append(dict(ij=(int(i), int(j)), x=z[name].astype(np.float64)))
px = d["px"]; n = tiles[0]["x"].shape[0]
x0, y0 = d["x0y0"]
lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]
res = skx._analyse(tiles, px, n, x0, y0, d["params"]["size_nm"], d["params"]["aspect"], True, 2164.7)
tr = d["truth"]
want = [t for t in tr if lo <= t["D"] <= hi and a_lo <= t["a"] <= a_hi]
pos = [(p[0], p[1]) for p in res["positions_nm"]]
tp, nf, nw, f1 = f1_of(pos, want)
dets = np.array(res["detections"], dtype=float)
bias = []
for t in tr:
    if "L" not in t["size"] or not (16 <= t["size"]["d"] <= 40):
        continue
    dist = np.hypot(dets[:, 0] - t["x"], dets[:, 1] - t["y"])
    q = dets[int(np.argmin(dist))]
    if dist.min() <= 0.5 * t["D"] + 5 and q[7] >= 14:
        bias.append((q[7] - t["size"]["d"], q[2] / t["D"]))
bias = np.array(bias)
print("seed %d level %.2f  TP %d found %d want %d F1 %.3f | n %d w-d mean %.2f sd %.2f | eqd/D mean %.3f sd %.3f | apop %.2f" % (
    seed, level, tp, nf, nw, f1, len(bias), bias[:, 0].mean(), bias[:, 0].std(), bias[:, 1].mean(), bias[:, 1].std(),
    res["rod_aspect_population"] or 0))
