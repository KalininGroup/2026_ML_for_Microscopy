import json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    D = json.load(open(LAB + f"h1_{seed}.json"))
    out, params, gt = D["out"], D["params"], D["gt"]
    bl = out["debug_blobs"]
    lo, hi = params["size_nm"]; a_lo, a_hi = params["aspect"]
    want = [g for g in gt if lo <= g["d"] <= hi and a_lo <= g["asp"] <= a_hi and abs(g["x"]) < 1e9]
    sx0 = None
    # skill frame positions in debug are absolute stage nm; GT is in the same frame
    gx = np.array([g["x"] for g in want]); gy = np.array([g["y"] for g in want]); gd = np.array([g["d"] for g in want])
    allx = np.array([g["x"] for g in gt]); ally = np.array([g["y"] for g in gt])
    print("seed", seed, params, "n_want", len(want), "n_all_gt", len(gt), "blobs", len(bl))
    # kinds of GT
    kinds = {}
    for g in gt:
        kinds[(g["kind"], round(g["asp"], 1) if g["asp"] > 1 else 1.0)] = kinds.get((g["kind"], round(g["asp"], 1) if g["asp"] > 1 else 1.0), 0) + 1
    print(" gt kinds (kind, aspect)->n:", dict(list(kinds.items())[:12]))
    rows = []
    for b in bl:
        if not b["edge_ok"]:
            continue
        dist = np.hypot(gx - b["x"], gy - b["y"])
        j = int(np.argmin(dist)) if len(dist) else -1
        tp = j >= 0 and dist[j] <= 0.5 * gd[j] + 5
        da = np.hypot(allx - b["x"], ally - b["y"])
        near_any = float(da.min()) if len(da) else 1e9
        rows.append((b, tp, near_any))
    for name, sel in (("all edge_ok", lambda b: True), ("wanted", lambda b: b["wanted"]),
                      ("wanted & !zone", lambda b: b["wanted"] and not b["in_zone"]),
                      ("wanted & zone", lambda b: b["wanted"] and b["in_zone"])):
        rr = [r for r in rows if sel(r[0])]
        tp = sum(1 for r in rr if r[1])
        print("  %-16s n=%5d  tp=%4d  prec=%.2f" % (name, len(rr), tp, tp / max(len(rr), 1)))
    # TP vs FP among 'wanted' (ignoring zone): features
    rw = [r for r in rows if r[0]["wanted"]]
    for key in ("strength", "solidity", "area_px", "d_area", "elong_raw"):
        t = np.array([r[0][key] for r in rw if r[1]]); f = np.array([r[0][key] for r in rw if not r[1]])
        if len(t) and len(f):
            print("   %-9s TP pct10/50/90 %s   FP %s" % (key, np.round(np.percentile(t, [10, 50, 90]), 2), np.round(np.percentile(f, [10, 50, 90]), 2)))
    # FP near any true particle (wrong size class) vs near nothing
    fp = [r for r in rw if not r[1]]
    nn = sum(1 for r in fp if r[2] < 20)
    print("   FP among wanted: %d, of which within 20nm of some GT particle (any size): %d" % (len(fp), nn))
    # how many wanted GT have any blob within tolerance (detected regardless of filter), and with 'wanted'
    cov_x = np.array([b["x"] for b in bl if b["edge_ok"]]); cov_y = np.array([b["y"] for b in bl if b["edge_ok"]])
    anyb = 0; wb = 0
    wx = np.array([b["x"] for b in bl if b["edge_ok"] and b["wanted"]]); wy = np.array([b["y"] for b in bl if b["edge_ok"] and b["wanted"]])
    for g in want:
        if len(cov_x) and np.min(np.hypot(cov_x - g["x"], cov_y - g["y"])) <= 0.5 * g["d"] + 5:
            anyb += 1
        if len(wx) and np.min(np.hypot(wx - g["x"], wy - g["y"])) <= 0.5 * g["d"] + 5:
            wb += 1
    print("   GT wanted with any blob: %d / %d ; with a wanted blob: %d" % (anyb, len(want), wb))
