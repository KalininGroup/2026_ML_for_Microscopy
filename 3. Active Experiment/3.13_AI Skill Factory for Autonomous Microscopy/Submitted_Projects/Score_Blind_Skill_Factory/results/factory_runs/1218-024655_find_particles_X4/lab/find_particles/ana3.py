"""ana3: does the halo offset dA - D depend on material / darkness (Au spheres)? seed 86 and 329 at df -3."""
import sys, json, math, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location(
    "sk1", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
px = 2.93603396e-09; pxn = px * 1e9
seed = int(sys.argv[1])
gt = json.load(open(LAB + "gt_seed%d.json" % seed))["gt"]
d = np.load(LAB + "tile_seed%d_df-3.0.npy" % seed).astype(np.float64)
dets = S._detect(S._prep(d), px)
used = set(); rows = []
for (r, c, dA, L, W, dark) in dets:
    if min(r, c, 1023 - r, 1023 - c) < 10 or L / max(W, 1) > 1.4:
        continue
    pr = r - 511.5; pc = c - 511.5
    vx = (pr * 0.9941 + pc * 0.1085) * pxn; vy = (-pr * 0.1085 + pc * 0.9941) * pxn
    best = None
    for i, g in enumerate(gt):
        if i in used:
            continue
        dist = math.hypot(g["x"] - vx, g["y"] - vy)
        if dist <= 0.5 * g["D"] + 5 and (best is None or dist < best[0]):
            best = (dist, i)
    if best:
        used.add(best[1]); g = gt[best[1]]
        rows.append((g["mat"], g["shape"], g["D"], dA - g["D"], dark))
import collections
by = collections.defaultdict(list)
for mat, sh, D, off, dark in rows:
    by[(mat, sh)].append((D, off, dark))
for k, v in by.items():
    v = np.array(v)
    print(k, "n=%d D median %.1f  dA-D median %.1f iqr %.1f..%.1f  dark median %.2f" % (
        len(v), np.median(v[:, 0]), np.median(v[:, 1]), np.percentile(v[:, 1], 25), np.percentile(v[:, 1], 75), np.median(v[:, 2])))
