"""an2: for saved tiles of one seed, match every true particle to the nearest detection and print measured vs true D / aspect
(development only; ground truth is used to find causes, not in the skill)."""
import sys, math
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044718_find_particles_X16/lab/find_particles")
import harness

skill = sys.argv[1]
seed = int(sys.argv[2])
mod = harness.load_mod(skill)
res, sc, z = harness.run_seed(mod, seed)
print("score true/found/matched/f1", sc)
P = z["P"]; off = z["off"]
lo, hi, a0, a1 = float(z["lo"]), float(z["hi"]), float(z["a0"]), float(z["a1"])
det = res["detections"]       # x, y, eqd, a, de, area, l, w, fill, depth
rows = []
for p in P:
    D, A = p[2], p[3]
    wanted = lo <= D <= hi and a0 <= A <= a1
    best = None
    for d in det:
        dist = math.hypot(p[0] - (d[0] + off[0]), p[1] - (d[1] + off[1]))
        if dist <= 0.5 * D + 5 and (best is None or dist < best[0]):
            best = (dist, d)
    rows.append((wanted, D, A, int(p[4]), best))
w = [r for r in rows if r[0]]
print("wanted", len(w), "with any detection", sum(1 for r in w if r[4] is not None))
print("kinds of wanted (0 cube, 1 sphere, 2 rod):", {k: sum(1 for r in w if r[3] == k) for k in (0, 1, 2)})
# measured vs true among wanted+detected
dd = [(r[1], r[2], r[4][1][2], r[4][1][3]) for r in w if r[4] is not None]
dd = np.array(dd)
if len(dd):
    print("median measured/true D %.3f   median measured/true aspect %.3f" % (np.median(dd[:, 2] / dd[:, 0]), np.median(dd[:, 3] / dd[:, 1])))
    print("D ratio quartiles", np.percentile(dd[:, 2] / dd[:, 0], [10, 25, 50, 75, 90]).round(2))
    print("A ratio quartiles", np.percentile(dd[:, 3] / dd[:, 1], [10, 25, 50, 75, 90]).round(2))
# wanted that are detected but rejected by the window
rej = [(r[1], r[2], r[4][1][2], r[4][1][3], r[4][1][6], r[4][1][7]) for r in w if r[4] is not None and not (lo <= r[4][1][2] <= hi and a0 / 1.2 <= r[4][1][3] <= a1 * 1.2)]
print("wanted detected but rejected by window: %d" % len(rej))
for q in rej[:25]:
    print("  true D %.0f A %.1f | meas D %.0f A %.1f l %.0f w %.0f" % q)
miss = [r for r in w if r[4] is None]
print("wanted with no detection: %d" % len(miss), [(round(r[1]), round(r[2], 1), r[3]) for r in miss[:30]])
# false positives: returned positions that match no wanted particle
pos = res["positions_nm"]
ps = [p for p in P if lo <= p[2] <= hi and a0 <= p[3] <= a1]
fp = []
for v in pos:
    x, y = v[0] + off[0], v[1] + off[1]
    ok = any(math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5 for p in ps)
    if not ok:
        near = [(math.hypot(p[0] - x, p[1] - y), p) for p in P]
        near = min(near, key=lambda t: t[0])
        d = None
        for dd_ in det:
            if abs(dd_[0] - v[0] + 0) < 1e-6 and abs(dd_[1] - v[1]) < 1e-6:
                d = dd_
        fp.append((round(near[0]), round(near[1][2]), round(near[1][3], 1), int(near[1][4]), None if d is None else (round(d[2]), round(d[3], 1))))
print("false positives: %d  (dist to nearest true particle, its D, aspect, kind; measured D, A)" % len(fp))
for q in fp[:30]:
    print("  ", q)
