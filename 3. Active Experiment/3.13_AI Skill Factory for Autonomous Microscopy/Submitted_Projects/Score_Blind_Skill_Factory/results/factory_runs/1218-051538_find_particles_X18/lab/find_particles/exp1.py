"""Experiment 1: where is the loss on the 40-120 nm rod query? Run try1 skill with debug, compare detections to truth."""
import importlib.util
import json
import math
import sys

import numpy as np

from factory.twin import twin, bench

SKILL = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try1", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seeds = [int(s) for s in sys.argv[1:]] or [432]
sk = bench()
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("SEED", seed, params, ok, det, "imgs", res.get("n_images"), "cov", res.get("coverage"), flush=True)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        want = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        dets = np.array(res["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth (skill frame, nm)
        # true particles in skill frame
        print("n all particles", len(allp), "wanted", len(want))
        print("example particle keys", {k: allp[0][k] for k in allp[0]} if allp else None)
        # per wanted particle: nearest detection
        print("--- wanted particles: true (D, aspect, L, d) -> nearest detection (dist, eqd, a, l, w, fill)")
        nmiss = 0
        rows = []
        for p in want:
            px_, py_ = p["x_nm"] + ox, p["y_nm"] + oy
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            d = np.hypot(dets[:, 0] - px_, dets[:, 1] - py_)
            i = int(np.argmin(d))
            s = p["size_nm"]
            rows.append((p["equivalent_diameter_nm"], sk._aspect(p), s.get("L", 0), s.get("d", 0), d[i], tol, dets[i, 2], dets[i, 3], dets[i, 6], dets[i, 7], dets[i, 8], dets[i, 4]))
        for r in sorted(rows, key=lambda r: r[4] > r[5]):
            flag = "HIT " if r[4] <= r[5] else "MISS"
            print(flag, "true D %.0f a %.1f L %.0f d %.0f | dist %.0f tol %.0f | meas D %.0f a %.1f l %.0f w %.0f fill %.2f de %.0f" % r)
        # false positives: nearest truth particle of any class
        print("--- returned positions that match nothing: nearest any particle")
        used = set()
        for pos in res["positions_nm"]:
            hit = False
            for i, p in enumerate(want):
                if i in used:
                    continue
                if math.hypot(p["x_nm"] + ox - pos[0], p["y_nm"] + oy - pos[1]) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    used.add(i); hit = True
                    break
            if hit:
                continue
            d = np.array([math.hypot(p["x_nm"] + ox - pos[0], p["y_nm"] + oy - pos[1]) for p in allp])
            i = int(np.argmin(d))
            p = allp[i]
            dd = np.hypot(dets[:, 0] - pos[0], dets[:, 1] - pos[1])
            j = int(np.argmin(dd))
            print("FP at (%.0f, %.0f): nearest true D %.0f a %.1f dist %.0f kind %s | meas D %.0f a %.1f l %.0f w %.0f fill %.2f" % (
                pos[0], pos[1], p["equivalent_diameter_nm"], sk._aspect(p), d[i], p.get("kind", p.get("shape", "?")), dets[j, 2], dets[j, 3], dets[j, 6], dets[j, 7], dets[j, 8]))
