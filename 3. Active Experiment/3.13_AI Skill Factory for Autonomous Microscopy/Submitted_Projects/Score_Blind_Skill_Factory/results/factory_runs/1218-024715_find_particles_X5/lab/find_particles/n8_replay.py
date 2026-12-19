"""n7: replay gate variants on dumped blobs (needle requests), scoring F1 with the grader's matching (development only)."""
import json, math, sys
import numpy as np
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
PX = 2.93603396
SETS = [("n5_401", "n5_401.json"), ("n5_210", "n5_210.json"), ("n1_178", "n1_178.json"), ("n1_401", "n1_401.json"), ("n1_210", "n1_210.json")]

def eqd_prof(b, bias=1.0):
    w = (b["pw"] + bias) * PX
    L = max((b["pL"] + bias) * PX, 3.0 * w)
    return (1.5 * w * w * L) ** (1 / 3)

def foot_eqd(b):
    return (1.5 * max(b["width"], 1.0) ** 2 * b["len"]) ** (1 / 3)

def fit_map(blobs):
    xs, ys = [], []
    for b in blobs:
        if b["needle"] and b["edge_ok"] and not b["in_zone"] and b.get("pw") is not None:
            pe, fe = eqd_prof(b), foot_eqd(b)
            if 0.5 * pe <= fe <= 2 * pe:
                xs.append(fe); ys.append(pe)
    x, y = np.array(xs), np.array(ys)
    a, c = np.polyfit(x, y, 1)
    res = y - (a * x + c); mad = 1.4826 * np.median(np.abs(res - np.median(res)))
    keep = np.abs(res - np.median(res)) <= 2.5 * max(mad, 1e-6)
    a, c = np.polyfit(x[keep], y[keep], 1)
    return a, c

def wanted(b, lo, hi, alo, ahi, fit, var):
    if not b["needle"]:
        return False
    if b["asp_hat"] * 1.3 < alo or b["asp_hat"] > ahi * 1.3:
        return False
    has = b.get("pw") is not None
    if has and b["pL"] / max(b["pw"], 1.0) < 2.0:
        return False
    if has:
        if var.get("cons") and b["pL"] * PX > var["cons"] * max(b["len"], 1.0) + var.get("cons_add", 0.0):
            return False
        e = eqd_prof(b, var.get("bias", 1.0))
    else:
        if var.get("drop_noprof"):
            return False
        e = fit[0] * foot_eqd(b) + fit[1]
    return lo + var.get("lo_shift", 0.0) <= e <= hi

def score(D, var):
    gt, blobs = D["gt"], D["blobs"]
    lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
    x0, y0 = D["start"]
    want = [g for g in gt if lo <= g["d"] <= hi and alo <= g["asp"] <= ahi and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
    fit = fit_map(blobs)
    found = []
    for b in blobs:
        if not b["edge_ok"] or b["in_zone"]:
            continue
        if wanted(b, lo, hi, alo, ahi, fit, var):
            dA = b["d_area"]
            found.append((b["x"], b["y"], dA))
    acc = []
    for f in found:
        if abs(f[0] - x0) > 3000 or abs(f[1] - y0) > 3000:
            continue
        tol = 0.5 * f[2] + 4.0
        if all(math.hypot(f[0] - a[0], f[1] - a[1]) > tol for a in acc):
            acc.append(f)
    used, tp = set(), 0
    for x, y, _d in acc:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["d"] + 5:
                used.add(i); tp += 1; break
    prec = tp / len(acc) if acc else 0.0; rec = tp / len(want) if want else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(want), len(acc), tp, f1

VARS = {"c1.6+drop": {"cons": 1.6, "drop_noprof": 1}, "c1.8+drop": {"cons": 1.8, "drop_noprof": 1}, "c2.0+drop": {"cons": 2.0, "drop_noprof": 1},
        "c1.6+drop+b1.15": {"cons": 1.6, "drop_noprof": 1, "bias": 1.15}, "c1.6+drop+b1.3": {"cons": 1.6, "drop_noprof": 1, "bias": 1.3},
        "c1.8+drop+b1.15": {"cons": 1.8, "drop_noprof": 1, "bias": 1.15}, "c1.6+drop+lo-1": {"cons": 1.6, "drop_noprof": 1, "lo_shift": -1.0},
        "c1.6+drop+lo-2": {"cons": 1.6, "drop_noprof": 1, "lo_shift": -2.0}}
data = {n: json.load(open(LAB + f)) for n, f in SETS}
print("variant".ljust(22), "  ".join(n.ljust(22) for n in data))
for name, var in VARS.items():
    row = []
    for n, D in data.items():
        t, f, tp, f1 = score(D, var)
        row.append(("t%d f%d m%d F%.3f" % (t, f, tp, f1)).ljust(22))
    print(name.ljust(22), "  ".join(row))
