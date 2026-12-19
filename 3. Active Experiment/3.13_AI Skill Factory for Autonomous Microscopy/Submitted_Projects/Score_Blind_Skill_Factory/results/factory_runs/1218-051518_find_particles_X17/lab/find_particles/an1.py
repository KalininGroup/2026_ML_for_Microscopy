import pickle, sys, math
import numpy as np
LAB = "results/factory_runs/1218-051518_find_particles_X17/lab/find_particles/"
out = pickle.load(open(LAB + "exp1_430_440_226_407.pkl", "rb"))
for seed, o in out.items():
    P = o["params"]; lo, hi = P["size_nm"]; a_lo, a_hi = P["aspect"]
    ps = o["particles"]
    for q in ps: q["shape"] = "rod" if "L" in q["size"] else "compact"
    det = o["det"]; ox, oy = o["ox"], o["oy"]
    tx = np.array([p["x"] for p in ps]); ty = np.array([p["y"] for p in ps])
    D = np.array([p["D"] for p in ps]); A = np.array([p["a"] for p in ps])
    wanted = (D >= lo) & (D <= hi) & (A >= a_lo) & (A <= a_hi)
    # detection columns: x, y, eqd, a, de, area, l, w, fill, depth (skill frame)
    dx = det[:, 0] + ox; dy = det[:, 1] + oy
    print("=== seed", seed, P, "true wanted", wanted.sum(), "of", len(ps), "dets", len(det))
    # for each wanted particle: nearest detection
    rows = []
    for i in np.nonzero(wanted)[0]:
        r = np.hypot(dx - tx[i], dy - ty[i])
        j = int(np.argmin(r))
        tol = 0.5 * D[i] + 5
        rows.append((i, D[i], A[i], r[j], tol, det[j, 2], det[j, 3], det[j, 6], det[j, 7], det[j, 8], ps[i]["shape"]))
    rows = np.array([(r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]) for r in rows])
    found = rows[:, 2] <= rows[:, 3]
    print(" wanted with a detection within tol:", found.sum(), "/", len(rows))
    # among those, how many pass the cut
    ok = found & (rows[:, 4] >= lo) & (rows[:, 4] <= hi) & (rows[:, 5] >= a_lo / 1.2) & (rows[:, 5] <= a_hi * 1.2)
    print(" ... and pass the cut:", ok.sum())
    f = rows[found]
    print(" measured/true D ratio (median, q10, q90):", np.round(np.percentile(f[:, 4] / f[:, 0], [50, 10, 90]), 2))
    print(" measured/true aspect ratio (median, q10, q90):", np.round(np.percentile(f[:, 5] / f[:, 1], [50, 10, 90]), 2))
    print(" measured length/L_true, width/d_true:")
    # list of misses by cause
    miss = ~ok
    print(" wanted not returned:", miss.sum(), " of which no detection:", (~found).sum())
    # print a few of the found-but-rejected
    for k in np.nonzero(found & ~ok)[0][:12]:
        print("   trueD %.0f trueA %.1f -> measD %.0f measA %.1f l=%.0f w=%.0f fill=%.2f" % (rows[k, 0], rows[k, 1], rows[k, 4], rows[k, 5], rows[k, 6]*0+0, rows[k, 7]*0+0, rows[k, 8]))
    # false positives: returned positions
    pos = np.array(o["pos"]) + np.array([ox, oy])
    used = set(); tp = 0; fp = []
    for (x, y) in pos:
        hit = False
        for i in np.nonzero(wanted)[0]:
            if i not in used and math.hypot(tx[i] - x, ty[i] - y) <= 0.5 * D[i] + 5:
                used.add(i); tp += 1; hit = True; break
        if not hit:
            r = np.hypot(tx - x, ty - y)
            j = int(np.argmin(r))
            fp.append((r[j], D[j], A[j], 0.5 * D[j] + 5, ps[j]["shape"], x, y))
    print(" returned", len(pos), "tp", tp, "fp", len(fp))
    near = [f for f in fp if f[0] <= f[3]]
    far = [f for f in fp if f[0] > f[3]]
    print("  fp on a true particle (within tol):", len(near), " not on any particle:", len(far))
    if near:
        nd = np.array([(f[1], f[2]) for f in near])
        print("  fp true D quantiles", np.round(np.percentile(nd[:, 0], [10, 50, 90]), 0), "true A quantiles", np.round(np.percentile(nd[:, 1], [10, 50, 90]), 1))
        sh = {}
        for f in near: sh[f[4]] = sh.get(f[4], 0) + 1
        print("  fp shapes", sh)
        # category: D out of range / aspect out of range
        cat = {"D low": 0, "D high": 0, "A low": 0, "A high": 0}
        for f in near:
            if f[1] < lo: cat["D low"] += 1
            elif f[1] > hi: cat["D high"] += 1
            elif f[2] < a_lo: cat["A low"] += 1
            elif f[2] > a_hi: cat["A high"] += 1
        print("  fp category", cat)
    sh = {}
    for p in ps: sh[p["shape"]] = sh.get(p["shape"], 0) + 1
    print(" all particle shapes", sh, " wanted shapes", {s: int(sum(1 for i in np.nonzero(wanted)[0] if ps[i]["shape"] == s)) for s in set(p["shape"] for p in ps)})
