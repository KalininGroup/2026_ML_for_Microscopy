"""n6: seed-401 remaining false positives / misses with blob features (development only)."""
import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
PX = 2.93603396
seed = int(sys.argv[1])
D = json.load(open(LAB + f"n5_{seed}.json"))
gt, blobs, out = D["gt"], D["blobs"], D["out"]
lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
x0, y0 = D["start"]
want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
pos = out["positions_nm"]
used = set(); fps = []
for (x, y) in pos:
    hit = None
    for i, p in enumerate(want):
        if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["d"] + 5:
            hit = i; break
    if hit is not None:
        used.add(hit); continue
    fps.append((x, y))
print("check", D["check"], "tp", len(used), "fp", len(fps), "wanted", len(want))
bx = np.array([b["x"] for b in blobs]); by = np.array([b["y"] for b in blobs])
def bl(x, y):
    d = np.hypot(bx - x, by - y); j = [k for k in np.argsort(d)[:6] if blobs[k]["wanted"] and blobs[k]["edge_ok"] and not blobs[k]["in_zone"]]
    return blobs[j[0]] if j else blobs[int(np.argmin(d))]
print("FALSE POSITIVES")
for x, y in fps:
    dd = [(math.hypot(g["x"] - x, g["y"] - y), g) for g in gt]
    dmin, g = min(dd, key=lambda t: t[0])
    b = bl(x, y)
    pe = (1.5 * (b["pw"] * PX + PX) ** 2 * max(b["pL"] * PX + PX, 3 * (b["pw"] * PX + PX))) ** (1 / 3) if b.get("pw") else float("nan")
    print("  (%5.0f,%5.0f) truth %-8s eqd=%5.1f w=%4.1f L=%5.1f dist=%3.0f | blob pw=%s pL=%s est_prof=%.1f foot len=%.0f w=%.0f asp_hat=%.1f coh=%.2f" % (
        x, y, g["raw"]["population"][:8], g["d"], g["size"].get("d", g["size"].get("a", 0)), g["size"].get("L", 0), dmin,
        ("%.1f" % (b["pw"] * PX)) if b.get("pw") else None, ("%.0f" % (b["pL"] * PX)) if b.get("pL") else None, pe, b["len"], b["width"], b["asp_hat"], b["coh"]))
print("MISSES")
for i, p in enumerate(want):
    if i in used:
        continue
    d = np.hypot(bx - p["x"], by - p["y"]); k = int(np.argmin(d)); b = blobs[k]
    pe = (1.5 * (b["pw"] * PX + PX) ** 2 * max(b["pL"] * PX + PX, 3 * (b["pw"] * PX + PX))) ** (1 / 3) if b.get("pw") else float("nan")
    print("  (%5.0f,%5.0f) rod eqd=%5.1f w=%4.1f L=%5.1f | nearest blob dist %3.0f needle=%s wanted=%s edge_ok=%s zone=%s coh=%.2f asp_hat=%.1f pw=%s pL=%s est=%.1f foot len=%.0f w=%.0f" % (
        p["x"], p["y"], p["d"], p["size"].get("d", 0), p["size"].get("L", 0), d[k], b["needle"], b["wanted"], b["edge_ok"], b["in_zone"], b["coh"], b["asp_hat"],
        ("%.1f" % (b["pw"] * PX)) if b.get("pw") else None, ("%.0f" % (b["pL"] * PX)) if b.get("pL") else None, pe, b["len"], b["width"]))
