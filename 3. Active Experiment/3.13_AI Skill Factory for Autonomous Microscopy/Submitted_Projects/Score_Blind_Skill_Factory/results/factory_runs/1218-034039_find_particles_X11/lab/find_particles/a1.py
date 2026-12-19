import json, math
import numpy as np
LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
for seed in (2, 135, 392):
    z = np.load(LAB + "h3_seed%d.npz" % seed, allow_pickle=True)
    truth = json.loads(str(z["truth"]))
    out = json.loads(str(z["out"]))
    params = json.loads(str(z["params"]))
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    T = np.array([[t["x"], t["y"]] for t in truth])
    D = np.array([t["d"] for t in truth]); A = np.array([t["asp"] for t in truth])
    shapes = [t["shape"] for t in truth]
    x0 = out["tile_poses_nm"][0]
    P = np.array(out["positions_nm"])
    wanted = (D >= lo) & (D <= hi) & (A >= alo) & (A <= ahi)
    # box
    inbox = (np.abs(T[:, 0] - x0[0]) <= 3000) & (np.abs(T[:, 1] - x0[1]) <= 3000)
    print("seed", seed, params, "n truth all", len(T), "in box", inbox.sum(), "wanted in box", (wanted & inbox).sum(), "found", len(P))
    # shape / size distribution of all truth in box
    from collections import Counter
    print("  shapes in box", Counter([s for s, b in zip(shapes, inbox) if b]))
    print("  wanted shapes", Counter([s for s, b, w in zip(shapes, inbox, wanted) if b and w]))
    print("  d percentiles wanted", np.percentile(D[wanted & inbox], [5, 25, 50, 75, 95]).round(1))
    # match
    used = set(); matched = np.zeros(len(P), bool); mt = {}
    ps_idx = np.where(wanted & inbox)[0]
    for k, (x, y) in enumerate(P):
        for i in ps_idx:
            if i in used: continue
            if math.hypot(T[i, 0] - x, T[i, 1] - y) <= 0.5 * D[i] + 5:
                used.add(i); matched[k] = True; mt[k] = i; break
    print("  matched", matched.sum(), "prec", matched.mean().round(3), "rec", round(len(used) / len(ps_idx), 3))
    # unmatched wanted: nearest returned point distance, nearest other truth particle distance
    miss = [i for i in ps_idx if i not in used]
    dn_other = []
    for i in miss:
        dd = np.hypot(T[:, 0] - T[i, 0], T[:, 1] - T[i, 1]); dd[i] = 1e9
        dn_other.append(dd.min())
    dret = [np.hypot(P[:, 0] - T[i, 0], P[:, 1] - T[i, 1]).min() for i in miss]
    print("  missed wanted: d pct", np.percentile(D[miss], [10, 50, 90]).round(1), " nearest returned (nm) pct", np.percentile(dret, [10, 25, 50, 75]).round(0),
          " nearest other truth (nm) pct", np.percentile(dn_other, [10, 25, 50, 75]).round(0))
    hit = [i for i in ps_idx if i in used]
    dn_h = []
    for i in hit:
        dd = np.hypot(T[:, 0] - T[i, 0], T[:, 1] - T[i, 1]); dd[i] = 1e9
        dn_h.append(dd.min())
    print("  hit wanted: nearest other truth pct", np.percentile(dn_h, [10, 25, 50, 75]).round(0))
    # false positives: nearest truth particle (any class), its d/asp/shape
    fp = np.where(~matched)[0]
    rows = []
    for k in fp:
        dd = np.hypot(T[:, 0] - P[k, 0], T[:, 1] - P[k, 1])
        j = int(np.argmin(dd))
        rows.append((dd[j], D[j], A[j], shapes[j], bool(wanted[j]), bool(j in used)))
    dd = np.array([r[0] for r in rows])
    print("  FP: n", len(fp), "dist to nearest truth pct", np.percentile(dd, [10, 25, 50, 75, 90]).round(0))
    close = [r for r in rows if r[0] < 0.5 * r[1] + 15]
    print("  FP near a truth particle:", len(close), " of which that truth is wanted (already used by other):", sum(1 for r in close if r[4]), "used:", sum(1 for r in close if r[5]))
    print("   those truth d pct", np.percentile([r[1] for r in close], [10, 50, 90]).round(1) if close else None, "asp pct", np.percentile([r[2] for r in close], [10, 50, 90]).round(2) if close else None)
    print("   shapes", Counter([r[3] for r in close]))
    far = [r for r in rows if r[0] >= 0.5 * r[1] + 15]
    print("  FP not near any truth:", len(far))
    # density of all truth
    print("  all truth density per um2: %.1f; d pct (box) %s" % (inbox.sum() / 36.0, np.percentile(D[inbox], [5, 25, 50, 75, 95]).round(1)))
    print("  det d/asp/z of first 40 selected:", out.get("selected_d_asp_z", [])[:8])
