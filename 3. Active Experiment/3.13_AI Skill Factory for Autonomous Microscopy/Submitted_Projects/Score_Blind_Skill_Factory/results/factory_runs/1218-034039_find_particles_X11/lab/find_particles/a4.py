import json, math, importlib.util, sys
import numpy as np
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", BASE + "loop1/find_particles/try3/skill.py")
sk3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk3)
z = np.load(LAB + "t3d_seed2.npz", allow_pickle=True)
mt = json.loads(str(z["mt"]))
px = mt["px_nm"]; cen = np.array(mt["centre_nm"])
P = mt["objects"]["particles"]
T = np.array([[p["x_nm"], p["y_nm"]] for p in P]); D = np.array([p["equivalent_diameter_nm"] for p in P])
shape = np.array([p["shape"] for p in P]); L = np.array([p["size_nm"].get("L", p["size_nm"].get("d", p["size_nm"].get("a", 0))) for p in P])
Wd = np.array([p["size_nm"].get("d", p["size_nm"].get("a", 0)) for p in P])
ASP = np.where(shape == "rod", L / np.maximum(Wd, 1e-6), 1.0)
R = np.load(LAB + "a3_R.npy")
Q = (R @ (T - cen).T).T / px + 512
lo, hi, alo, ahi = 20.0, 60.0, 1.0, 1.6
wanted = (D >= lo) & (D <= hi) & (ASP >= alo) & (ASP <= ahi)
inside = (Q[:, 0] > 30) & (Q[:, 0] < 994) & (Q[:, 1] > 30) & (Q[:, 1] < 994)
for key in ("img_-2000", "img_5000"):
    a = z[key]
    dets, info = sk3._detect(a, px, lo)
    sel = []
    rows = []
    for dd in dets:
        if dd["cut"]:
            continue
        d_eq, asp, kind = sk3._measure(dd, px)
        # nearest truth
        dist = np.hypot(Q[:, 0] - dd["col"], Q[:, 1] - dd["row"]) * px
        j = int(np.argmin(dist))
        rows.append((d_eq, asp, kind, dd["area"], dd["solidity"], dd["z"], dist[j], D[j], ASP[j], shape[j], bool(wanted[j])))
        if not (lo * 0.85 <= d_eq <= hi * 1.15):
            continue
        if dd["area"] >= 30 and dd["solidity"] < 0.7:
            continue
        if not (alo * 0.75 <= asp <= ahi * 1.15):
            continue
        sel.append(rows[-1])
    print(key, "components", len(dets), "uncut", len(rows), "selected", len(sel))
    # of selected: how many are within tolerance of a wanted truth
    tp = sum(1 for r in sel if r[6] <= 0.5 * r[7] + 5 and r[10])
    print("  selected TP", tp, " of", len(sel))
    # false positives breakdown
    fp = [r for r in sel if not (r[6] <= 0.5 * r[7] + 5 and r[10])]
    from collections import Counter
    print("  FP truth shapes", Counter([(r[9], r[10], r[6] <= 0.5 * r[7] + 5) for r in fp]))
    print("  FP measured d pct", np.percentile([r[0] for r in fp], [10, 50, 90]).round(1) if fp else None)
    # wanted truth inside the tile: how many detected-and-selected
    wi = np.where(wanted & inside)[0]
    got = 0; cat = Counter()
    for i in wi:
        # find any detection (uncut or not) within tolerance
        dist = np.array([math.hypot(dd["col"] - Q[i, 0], dd["row"] - Q[i, 1]) * px for dd in dets]) if dets else np.array([1e9])
        j = int(np.argmin(dist))
        if dist[j] > 0.5 * D[i] + 5:
            cat["no detection"] += 1
            continue
        dd = dets[j]
        d_eq, asp, kind = sk3._measure(dd, px)
        if dd["cut"]:
            cat["cut"] += 1
        elif not (lo * 0.85 <= d_eq <= hi * 1.15):
            cat["size out (%s)" % ("small" if d_eq < lo * 0.85 else "big")] += 1
        elif dd["area"] >= 30 and dd["solidity"] < 0.7:
            cat["solidity"] += 1
        elif not (alo * 0.75 <= asp <= ahi * 1.15):
            cat["aspect"] += 1
        else:
            cat["selected"] += 1
    print("  wanted inside tile:", len(wi), dict(cat))
    # ratio of measured d_eq to truth d for matched
    ratios = []
    for dd in dets:
        dist = np.hypot(Q[:, 0] - dd["col"], Q[:, 1] - dd["row"]) * px
        j = int(np.argmin(dist))
        if dist[j] < 0.5 * D[j] + 5 and shape[j] == "cube":
            d_eq, asp, kind = sk3._measure(dd, px)
            ratios.append(d_eq / D[j])
    print("  cube measured/true d_eq ratio pct", np.percentile(ratios, [10, 25, 50, 75, 90]).round(2))
