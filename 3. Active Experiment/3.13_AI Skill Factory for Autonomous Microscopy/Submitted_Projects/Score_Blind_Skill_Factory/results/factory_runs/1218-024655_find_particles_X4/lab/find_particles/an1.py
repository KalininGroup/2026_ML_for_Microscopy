import json, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
d = json.load(open(LAB + "exp1.json"))
for seed in ("432",):
    o = d[seed]; lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
    det = o["det"]; truth = o["truth"]
    print("seed", seed, o["params"])
    # wanted truths with their best detection (nearest within tol)
    for (x, y, D, s, mat) in truth:
        a = s["L"] / max(s.get("d", 1e-6), 1e-6) if "L" in s else 1.0
        if not (lo <= D <= hi and alo <= a <= ahi):
            continue
        near = [(math.hypot(x - dd[0], y - dd[1]), dd) for dd in det if math.hypot(x - dd[0], y - dd[1]) <= 0.5 * D + 5]
        near.sort(key=lambda t: t[0])
        if near:
            dist, dd = near[0]
            # dd = x, y, eqd, a, de, dA, L, W, dark
            print("W D=%5.1f d=%5.1f L=%6.1f a=%5.1f %s | det eqd=%5.1f asp=%5.2f dA=%5.1f L=%6.1f W=%5.1f dark=%5.1f dist=%4.1f n=%d" % (
                D, s.get("d", 0), s.get("L", 0), a, mat, dd[2], dd[3], dd[5], dd[6], dd[7], dd[8], dist, len(near)))
        else:
            print("W D=%5.1f d=%5.1f L=%6.1f a=%5.1f %s | NO DET" % (D, s.get("d", 0), s.get("L", 0), a, mat))
    # false positives: detections passing the class cut but not matched to a wanted truth
    print("--- returned detections (pass the class cut) that are not wanted")
    nfp = 0
    for dd, tp in zip(det, o["tp"]):
        if lo <= dd[2] <= hi and alo <= dd[3] <= ahi:
            if tp is None or not (lo <= tp[1] <= hi and alo <= (tp[2]["L"] / max(tp[2].get("d", 1e-6), 1e-6) if "L" in tp[2] else 1.0) <= ahi):
                nfp += 1
                if tp is None:
                    print("FP no truth: eqd=%5.1f asp=%5.2f dA=%5.1f L=%6.1f W=%5.1f dark=%5.1f at (%.0f,%.0f)" % (dd[2], dd[3], dd[5], dd[6], dd[7], dd[8], dd[0], dd[1]))
                else:
                    s = tp[2]
                    print("FP truth D=%5.1f d=%5.1f L=%6.1f %s: eqd=%5.1f asp=%5.2f dA=%5.1f L=%6.1f W=%5.1f dark=%5.1f" % (tp[1], s.get("d", 0), s.get("L", 0), tp[3], dd[2], dd[3], dd[5], dd[6], dd[7], dd[8]))
    print("n FP", nfp)
