"""exp1: run try0 skill with debug on failing seeds, compare every detection with ground truth (development only)."""
import importlib.util
import json
import math
import sys

import numpy as np

from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-061128_find_particles_X22/loop1/find_particles/try0/skill.py"
OUT = "<repo>/results/factory_runs/1218-061128_find_particles_X22/lab/find_particles/"
seeds = [int(s) for s in sys.argv[1:]] or [357, 481]

spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        print("seed", seed, params, "n_true_all", len(allp), "keys", list(allp[0].keys()))
        print(" example", allp[0])
        want = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        print(" wanted", len(want))
        det = res["detections"]       # [x, y, eqd, a, de, area, l, w, fill, depth] in skill frame (nm abs)
        D = np.array([[d[0] + ox, d[1] + oy] for d in det])
        # for every wanted true particle: nearest detection
        rows = []
        for p in want:
            dd = np.hypot(D[:, 0] - p["x_nm"], D[:, 1] - p["y_nm"])
            j = int(np.argmin(dd))
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            rows.append((p["equivalent_diameter_nm"], sk._aspect(p), p["shape"], dd[j], tol, det[j][2], det[j][3], det[j][6], det[j][7], det[j][8], det[j][4]))
        print(" wanted particle: trueD trueA shape dist tol | measD measA l w fill de")
        for r in sorted(rows, key=lambda r: r[0]):
            flag = "OK " if r[3] <= r[4] else "far"
            print("  %s trueD %.0f trueA %.1f %s dist %.0f tol %.0f | D %.0f A %.1f l %.0f w %.0f fill %.2f de %.0f" % ((flag,) + r))
        # returned positions that are not matched: nearest truth (any)
        P = np.array([[p["x_nm"], p["y_nm"]] for p in allp])
        pos = np.array(res["positions_nm"]) + np.array([ox, oy])
        print(" returned but unmatched to wanted:")
        used = set()
        for q in pos:
            hit = None
            for i, p in enumerate(want):
                if i not in used and math.hypot(p["x_nm"] - q[0], p["y_nm"] - q[1]) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    hit = i; used.add(i); break
            if hit is None:
                dd = np.hypot(P[:, 0] - q[0], P[:, 1] - q[1])
                j = int(np.argmin(dd))
                p = allp[j]
                # the matching detection
                dj = int(np.argmin(np.hypot(D[:, 0] - q[0], D[:, 1] - q[1])))
                print("  FP at %.0f,%.0f: nearest truth dist %.0f D %.0f A %.1f %s | meas D %.0f A %.1f l %.0f w %.0f fill %.2f" % (
                    q[0], q[1], dd[j], p["equivalent_diameter_nm"], sk._aspect(p), p["shape"], det[dj][2], det[dj][3], det[dj][6], det[dj][7], det[dj][8]))
        # statistics for all true rods (aspect>=3) of any size near a size window: measured / true D ratio
        rods = [p for p in allp if sk._aspect(p) >= 3.0 and 20 <= p["equivalent_diameter_nm"] <= 200]
        ratios = []
        for p in rods:
            dd = np.hypot(D[:, 0] - p["x_nm"], D[:, 1] - p["y_nm"])
            j = int(np.argmin(dd))
            if dd[j] <= 0.5 * p["equivalent_diameter_nm"] + 5 and det[j][3] >= 1.8:
                ratios.append((p["equivalent_diameter_nm"], det[j][2], sk._aspect(p), det[j][3], p["size_nm"], det[j][6], det[j][7]))
        json.dump(ratios, open(OUT + "ratios_%d.json" % seed, "w"))
        print(" matched elongated rods (true D>=20): n=%d of %d" % (len(ratios), len(rods)))
        for r in sorted(ratios)[:70]:
            print("   trueD %.0f measD %.0f | trueA %.1f measA %.1f | true size %s | meas l %.0f w %.0f" % r)
        sys.stdout.flush()
