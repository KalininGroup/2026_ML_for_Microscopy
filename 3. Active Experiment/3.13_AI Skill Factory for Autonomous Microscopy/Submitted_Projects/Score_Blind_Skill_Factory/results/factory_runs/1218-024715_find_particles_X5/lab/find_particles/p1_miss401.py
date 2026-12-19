"""p1: for each true wanted rod of seed 401 (try2 dump), show the nearest dumped blobs and which gate they fail (development only)."""
import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
PX = 2.93603396
name = sys.argv[1] if len(sys.argv) > 1 else "n5_401"
D = json.load(open(LAB + name + ".json"))
gt, blobs = D["gt"], D["blobs"]
lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
x0, y0 = D["start"]
want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
print(name, D["params"], "true", len(want), "check", D["check"])
bx = np.array([[b["x"], b["y"]] for b in blobs])


def eqd_prof(b, bias=1.0):
    if b.get("pw") is None:
        return None
    w = (b["pw"] + bias) * PX
    L = max((b["pL"] + bias) * PX, 3.0 * w)
    return (1.5 * w * w * L) ** (1 / 3)


def gate(b):
    if not b["edge_ok"]:
        return "edge"
    if b["in_zone"]:
        return "zone"
    if not b["needle"]:
        return "not_needle(coh%.2f elong_raw%.2f)" % (b["coh"], b["elong_raw"])
    if b["asp_hat"] * 1.3 < alo or b["asp_hat"] > ahi * 1.3:
        return "asp_hat %.2f" % b["asp_hat"]
    if b.get("pw") is not None and b["pL"] / max(b["pw"], 1.0) < 2.0:
        return "prof_aspect %.2f" % (b["pL"] / b["pw"])
    if b.get("pw") is not None and b["pL"] * PX > 1.6 * max(b["len"], 1.0):
        return "prof_len>1.6foot (%.0f vs %.0f)" % (b["pL"] * PX, b["len"])
    pe = eqd_prof(b)
    if pe is None:
        return "no_profile (foot eqd %.0f)" % ((1.5 * max(b["width"], 1) ** 2 * b["len"]) ** (1 / 3))
    if not (lo <= pe <= hi):
        return "size %.0f" % pe
    return "PASS (eqd %.0f)" % pe


tally = {}
for g in want:
    tol = 0.5 * g["d"] + 5
    dd = np.hypot(bx[:, 0] - g["x"], bx[:, 1] - g["y"])
    idx = np.where(dd <= max(tol, 60.0))[0]
    s = g["size"]
    desc = []
    for i in idx[np.argsort(dd[idx])][:4]:
        b = blobs[i]
        desc.append("[%.0fnm %s]" % (dd[i], gate(b)))
    cls = "NOBLOB" if not idx.size else gate(blobs[idx[np.argsort(dd[idx])][0]]).split(" ")[0].split("(")[0]
    tally[cls] = tally.get(cls, 0) + 1
    print("true d=%.0f asp=%.1f size=%s | %s" % (g["d"], g["asp"], {k: round(v, 1) for k, v in s.items()} if isinstance(s, dict) else s, " ".join(desc) or "NO BLOB within 60nm"))
print(tally)
