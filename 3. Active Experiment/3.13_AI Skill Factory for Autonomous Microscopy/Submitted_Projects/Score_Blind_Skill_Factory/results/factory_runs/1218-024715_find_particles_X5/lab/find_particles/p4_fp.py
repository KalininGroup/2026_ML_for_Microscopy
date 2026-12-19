"""p4: what are the false crosses of the baseline gate (development only)? uses the p2 replay functions."""
import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
src = open(LAB + "p2_replay.py").read().split("VARS = {")[0]
exec(src)
name = sys.argv[1]
D = json.load(open(LAB + name + ".json"))
gt, blobs = D["gt"], D["blobs"]
lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
x0, y0 = D["start"]
want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
fit = fit_map(blobs)
found = []
for b in blobs:
    if b["edge_ok"] and not b["in_zone"] and wanted(b, lo, hi, alo, ahi, fit, {}):
        found.append((b["x"], b["y"], b["d_area"], b.get("edge", 0.0), b))
acc = []
for f in found:
    if abs(f[0] - x0) > 3000 or abs(f[1] - y0) > 3000:
        continue
    if all(math.hypot(f[0] - a[0], f[1] - a[1]) > 0.5 * f[2] + 4.0 for a in acc):
        acc.append(f)
used = set()
res = []
for x, y, d, e, b in acc:
    hit = None
    for i, p in enumerate(want):
        if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["d"] + 5:
            used.add(i); hit = i; break
    res.append((x, y, d, b, hit))
print(name, "acc", len(acc), "matched", len(used), "true", len(want))
for x, y, d, b, hit in res:
    if hit is not None:
        continue
    dd = [(math.hypot(g["x"] - x, g["y"] - y), g) for g in gt]
    dd.sort(key=lambda t: t[0])
    dmin, g = dd[0]
    near_acc = min((math.hypot(x - a[0], y - a[1]) for a in acc if a[0] != x or a[1] != y), default=-1)
    print("FALSE cross (%.0f,%.0f) dest=%.0f pL/pw=%s pe=%.0f | nearest true particle %.0f nm away: d=%.0f asp=%.1f in-window=%s | nearest other cross %.0f nm | in-want-dist %.0f" % (
        x - x0, y - y0, d, ("%.1f" % (b["pL"] / b["pw"]) if b.get("pw") else None), (eqd_prof(b) if b.get("pw") else -1), dmin, g["d"], g["asp"],
        (lo <= g["d"] <= hi and alo <= g["asp"] <= ahi), near_acc, min(math.hypot(w["x"] - x, w["y"] - y) for w in want)))
