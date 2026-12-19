import sys, pickle, math
import numpy as np
LAB = "results/factory_runs/1218-041416_find_particles_X12/lab/find_particles/"
seed = int(sys.argv[1])
o = pickle.load(open(LAB + "exp2_seed%d.pkl" % seed, "rb"))
lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
want = [t for t in o["truth"] if lo <= t["D"] <= hi and alo <= t["asp"] <= ahi]
det = np.array(o["det"])  # x, y, eqd, a, de, area, l, w, fill, depth
pxn = o["px"] * 1e9
rows = []
for t in want:
    d = np.hypot(det[:, 0] - t["x"], det[:, 1] - t["y"])
    near = np.where(d <= 0.5 * t["D"] + 5)[0]
    if len(near) == 0:
        rows.append((t, None)); continue
    # choose the biggest-area detection among near
    j = near[np.argmax(det[near, 5])]
    rows.append((t, j))
print("wanted", len(want), "no det", sum(1 for r in rows if r[1] is None))
# side a of cube truth
for t, j in rows[:0]:
    pass
ratio_c = []; fill = []; area_ratio = []
for t, j in rows:
    if j is None: continue
    a = t["size"].get("a")
    if a is None: continue
    D = t["D"]
    area = det[j, 5]
    ratio_c.append(1.2407 * math.sqrt(area) / D)
    fill.append(det[j, 8])
    area_ratio.append(area / (a * a))
ratio_c = np.array(ratio_c); fill = np.array(fill); area_ratio = np.array(area_ratio)
print("area / a^2 quantiles (best near detection):", np.percentile(area_ratio, [5, 10, 25, 50, 75, 90, 95]))
print("cube-formula D / D quantiles:", np.percentile(ratio_c, [5, 10, 25, 50, 75, 90, 95]))
# how many near detections per wanted
cnt = [int(np.sum(np.hypot(det[:, 0] - t["x"], det[:, 1] - t["y"]) <= 0.5 * t["D"] + 5)) for t in want]
print("n detections within tol per wanted:", np.bincount(cnt))
# for wanted with best area ratio <0.5: how many fragments? radius search 0.7 D
frag = [int(np.sum(np.hypot(det[:, 0] - t["x"], det[:, 1] - t["y"]) <= 0.7 * t["D"])) for t in want]
print("n detections within 0.7 D:", np.bincount(frag))
# by size bin: median area ratio
for a, b in [(lo, lo * 1.25), (lo * 1.25, lo * 1.6), (lo * 1.6, lo * 2.0), (lo * 2.0, hi + 1)]:
    sel = [i for i, (t, j) in enumerate(rows) if j is not None and a <= t["D"] < b and "a" in t["size"]]
    ar = np.array([det[rows[i][1], 5] / (rows[i][0]["size"]["a"] ** 2) for i in sel])
    print(" D %.0f-%.0f n %d median area/a^2 %.2f q25 %.2f q75 %.2f" % (a, b, len(sel), np.median(ar), np.percentile(ar, 25), np.percentile(ar, 75)))
