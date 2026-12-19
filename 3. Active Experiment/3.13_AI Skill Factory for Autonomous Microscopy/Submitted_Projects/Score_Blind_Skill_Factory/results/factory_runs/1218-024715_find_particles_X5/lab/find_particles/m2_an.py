"""m2: break down the seed-401 result: what are the false positives, why are true rods missed."""
import json, math, sys, collections
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
D = json.load(open(LAB + f"m1_{seed}.json"))
gt = D["gt"]; blobs = D["blobs"]; out = D["out"]
lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - D["start"][0]) <= 3000 + 0 or False]
# region: the grader uses +-3000 around true centre (cx,cy) = start + offset; in skill frame that is around start (stage) x,y
sx0, sy0 = out["positions_nm"][0] if False else (None, None)
pos = out["positions_nm"]
print("params", D["params"], "check", D["check"])
print("n gt", len(gt), "n out", len(pos))
# truth in skill frame: g["x"], g["y"]; region centre in skill frame = start stage position (x0,y0)
x0, y0 = D["start"]
want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
print("wanted in region", len(want), "start", x0, y0)
# 1. false positives: nearest truth particle
fp = []
used = set()
tp = 0
for (x, y) in pos:
    hit = None
    for i, p in enumerate(want):
        if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["d"] + 5:
            hit = i; break
    if hit is not None:
        used.add(hit); tp += 1
        continue
    dists = [(math.hypot(g["x"] - x, g["y"] - y), g) for g in gt]
    dmin, g = min(dists, key=lambda t: t[0])
    fp.append((x, y, dmin, g))
print("tp", tp, "fp", len(fp))
cat = collections.Counter()
for x, y, dmin, g in fp:
    near = dmin <= 0.5 * g["d"] + 5 + 15
    cat[(g["raw"]["population"], "near" if near else "far")] += 1
print("FP categories (nearest truth particle population):", dict(cat))
for x, y, dmin, g in fp[:40]:
    print("  FP at %.0f,%.0f nearest truth %s d=%.1f asp=%.1f size=%s dist=%.0f" % (x, y, g["raw"]["population"], g["d"], g["asp"], g["size"], dmin))
# 2. missed wanted
miss = [p for i, p in enumerate(want) if i not in used]
print("missed", len(miss))
bx = np.array([b["x"] for b in blobs]); by = np.array([b["y"] for b in blobs])
for p in miss:
    d = np.hypot(bx - p["x"], by - p["y"])
    j = np.argsort(d)[:3]
    s = "  MISS %s d=%.1f asp=%.1f size=%s at %.0f,%.0f ; nearest blobs: " % (p["raw"]["population"], p["d"], p["asp"], p["size"], p["x"], p["y"])
    for k in j:
        b = blobs[k]
        s += "[dist %.0f edge_ok=%s zone=%s want=%s coh=%.2f asp_hat=%.1f elong_raw=%.2f len=%.0f w=%.0f dA=%.0f str=%.0f] " % (
            d[k], b["edge_ok"], b["in_zone"], b["wanted"], b["coh"], b["asp_hat"], b["elong_raw"], b["len"], b["width"], b["d_area"], b["strength"])
    print(s)
# 3. truth population statistics near wanted window
pop = collections.Counter(g["raw"]["population"] for g in gt)
print("truth populations (all):", dict(pop))
