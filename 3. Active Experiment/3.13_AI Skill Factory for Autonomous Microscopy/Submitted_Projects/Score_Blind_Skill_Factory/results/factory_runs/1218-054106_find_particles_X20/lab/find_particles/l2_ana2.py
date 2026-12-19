"""Loop2 try1: run the CURRENT skill's _analyse on saved tiles (no twin) and break down misses / false positives
by cause (ground truth used only to find causes)."""
import importlib.util
import math
import sys

import numpy as np

from ana2 import f1_of, load

LAB = "<repo>/results/factory_runs/1218-054106_find_particles_X20/lab/find_particles/"
SK = sys.argv[1]
spec = importlib.util.spec_from_file_location("skx", SK)
skx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skx)

tot = []
for seed in [int(s) for s in sys.argv[2:]]:
    d = load(seed)
    z = np.load(LAB + "tiles_seed%d.npz" % seed)
    tiles = []
    for name in sorted(z.files, key=lambda s: int(s.split("_")[0][1:])):
        k, i, j = name[1:].split("_")
        tiles.append(dict(ij=(int(i), int(j)), x=z[name].astype(np.float64)))
    px = d["px"]; n = tiles[0]["x"].shape[0]
    x0, y0 = d["x0y0"]
    lo, hi = d["params"]["size_nm"]
    a_lo, a_hi = d["params"]["aspect"]
    res = skx._analyse(tiles, px, n, x0, y0, d["params"]["size_nm"], d["params"]["aspect"], True, 2164.7)
    tr = d["truth"]
    want = [t for t in tr if lo <= t["D"] <= hi and a_lo <= t["a"] <= a_hi]
    pos = [(p[0], p[1]) for p in res["positions_nm"]]
    tp, nf, nw, f1 = f1_of(pos, want)
    print("seed", seed, "TP %d found %d want %d F1 %.3f" % (tp, nf, nw, f1), "cov %.3f" % res["coverage"], "apop", res["rod_aspect_population"])
    dets = np.array(res["detections"], dtype=float)       # x, y, eqd, a, de, area, l, w, fill, depth
    # misses
    for t in want:
        dist = np.hypot(dets[:, 0] - t["x"], dets[:, 1] - t["y"])
        k = int(np.argmin(dist))
        if dist[k] <= 0.5 * t["D"] + 5:
            q = dets[k]
            inwin = lo <= q[2] <= hi and a_lo / 1.2 <= q[3] <= a_hi * 1.2
            if not inwin:
                print("  MISS(size/aspect) true D %5.1f d %4.1f L %5.1f | det D %5.1f a %4.2f l %5.0f w %5.1f fill %.2f" % (
                    t["D"], t["size"].get("d", 0), t["size"].get("L", 0), q[2], q[3], q[6], q[7], q[8]))
        else:
            near = dist[k]
            print("  MISS(none)        true D %5.1f d %4.1f L %5.1f | nearest det %4.0f nm away" % (
                t["D"], t["size"].get("d", 0), t["size"].get("L", 0), near))
    # false positives
    used = set()
    for (x, y) in pos:
        hit = None
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                hit = i; used.add(i); break
        if hit is not None:
            continue
        dist = np.array([math.hypot(t["x"] - x, t["y"] - y) for t in tr])
        k = int(np.argmin(dist)); t = tr[k]
        q = dets[int(np.argmin(np.hypot(dets[:, 0] - x, dets[:, 1] - y)))]
        print("  FP det D %5.1f a %4.2f l %5.0f w %5.1f | nearest true %s D %5.1f a %4.1f dist %4.0f" % (
            q[2], q[3], q[6], q[7], t["shape"], t["D"], t["a"], dist[k]))
    tot.append((tp, nf, nw))
tp = sum(t[0] for t in tot); nf = sum(t[1] for t in tot); nw = sum(t[2] for t in tot)
print("TOTAL TP %d found %d want %d  F1 %.3f" % (tp, nf, nw, 2 * tp / (nf + nw)))
