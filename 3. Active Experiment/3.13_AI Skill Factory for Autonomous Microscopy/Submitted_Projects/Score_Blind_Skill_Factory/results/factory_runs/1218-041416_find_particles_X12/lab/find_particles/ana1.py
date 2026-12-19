import sys, json, math
import numpy as np
seed = int(sys.argv[1])
o = json.load(open("results/factory_runs/1218-041416_find_particles_X12/lab/find_particles/exp1_seed%d.json" % seed))
lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
T = o["truth"]
want = [t for t in T if lo <= t["D"] <= hi and alo <= t["asp"] <= ahi]
print("n truth", len(T), "wanted", len(want))
from collections import Counter
print("kinds of all", Counter(t["kind"] for t in T))
print("kinds of wanted", Counter(t["kind"] for t in want))
# detections: [x, y, eqd, a, de, area, l, w, fill, depth]
det = np.array(o["det"])
print("n det", len(det))
dxy = det[:, :2]
rows = []
for t in want:
    d = np.hypot(dxy[:, 0] - t["x"], dxy[:, 1] - t["y"])
    tol = 0.5 * t["D"] + 5
    near = np.where(d <= tol)[0]
    if len(near) == 0:
        rows.append((t, None, None))
    else:
        j = near[np.argmin(d[near])]
        rows.append((t, j, d[j]))
nodet = [r for r in rows if r[1] is None]
print("wanted with NO detection within tol:", len(nodet), "of", len(want))
# by kind & size
for kind in set(t["kind"] for t in want):
    k = [r for r in rows if r[0]["kind"] == kind]
    nd = [r for r in k if r[1] is None]
    print(" kind", kind, "n", len(k), "no det", len(nd))
# size bins
bins = [lo, lo * 1.25, lo * 1.6, lo * 2.0, hi + 1]
for a, b in zip(bins[:-1], bins[1:]):
    k = [r for r in rows if a <= r[0]["D"] < b]
    nd = [r for r in k if r[1] is None]
    # detected but classified wrong
    wr = [r for r in k if r[1] is not None and not (lo <= det[r[1]][2] <= hi and alo / 1.2 <= det[r[1]][3] <= ahi * 1.2)]
    print(" D %.0f-%.0f n %d nodet %d detected-but-cut %d" % (a, b, len(k), len(nd), len(wr)))
# detected-but-cut: show ratio det eqd / true D
ratios = []
for t, j, d in rows:
    if j is not None:
        ratios.append((det[j][2] / t["D"], det[j][3], t["kind"], t["D"], det[j][5], det[j][8]))
r = np.array([x[0] for x in ratios])
print("eqd/D ratio quantiles", np.percentile(r, [5, 25, 50, 75, 95]))
for kind in set(t["kind"] for t in want):
    rr = np.array([x[0] for x in ratios if x[2] == kind])
    if len(rr):
        print(" ", kind, "eqd/D median", np.median(rr), "q10/90", np.percentile(rr, [10, 90]), "n", len(rr))
# Reasons for cut
cut_reason = Counter()
for t, j, d in rows:
    if j is None:
        continue
    e, a = det[j][2], det[j][3]
    if e < lo: cut_reason["D low"] += 1
    elif e > hi: cut_reason["D high"] += 1
    elif a > ahi * 1.2: cut_reason["aspect high"] += 1
    elif a < alo / 1.2: cut_reason["aspect low"] += 1
    else: cut_reason["kept"] += 1
print(cut_reason)
# no-det: depth of nearest detection regardless of tolerance and the truth positions in tile edges
print("no-det examples:")
for t, j, d in nodet[:12]:
    dd = np.hypot(dxy[:, 0] - t["x"], dxy[:, 1] - t["y"])
    k = np.argmin(dd)
    print("  %s D %.1f at (%.0f,%.0f) nearest det %.0f nm away (eqd %.1f a %.2f l %.1f w %.1f)" % (t["kind"], t["D"], t["x"], t["y"], dd[k], det[k][2], det[k][3], det[k][6], det[k][7]))
# D vs nodet: kind and size dims
print("true size info sample", [ (t["kind"], t["size"], round(t["D"],1)) for t in want[:5]])
# false positives: returned positions not matched
pos = np.array(o["pos"])
used = set(); fp = 0; tpc = 0
for x, y in pos:
    hit = False
    for i, t in enumerate(want):
        if i in used: continue
        if math.hypot(t["x"] - x, t["y"] - y) <= 0.5 * t["D"] + 5:
            used.add(i); hit = True; break
    if hit: tpc += 1
    else: fp += 1
print("returned", len(pos), "tp", tpc, "fp", fp)
