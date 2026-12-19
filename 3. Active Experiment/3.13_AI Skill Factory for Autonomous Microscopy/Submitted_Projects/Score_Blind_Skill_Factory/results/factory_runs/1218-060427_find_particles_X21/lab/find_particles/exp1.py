"""Experiment 1: run the try0 skill with debug=True on rod 40-120 nm seeds; compare every detection with the truth."""
import importlib.util
import json
import math
import sys

import numpy as np

from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-060427_find_particles_X21/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seeds = [int(s) for s in sys.argv[1:]] or [75]
sk = bench()
out = {}
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        ps_all = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        if seed == seeds[0]:
            print("particle keys:", {k: ps_all[0][k] for k in ps_all[0]})
        lo, hi = params["size_nm"]
        a_lo, a_hi = params["aspect"]
        ps = [p for p in ps_all if lo <= p["equivalent_diameter_nm"] <= hi and a_lo <= sk._aspect(p) <= a_hi]
        check = sk.check(m, "find_particles", params, truth, res)
        print("SEED", seed, params, check[1], "passed", check[0])
        det = res.get("detections", [])
        # det rows: x, y (skill frame, nm), eqd, a, de, area, l, w, fill, depth
        det = np.array(det)
        dxy = det[:, :2] + np.array([ox, oy])
        # (1) wanted particles: nearest detection
        rows_w = []
        for p in ps:
            d = np.hypot(dxy[:, 0] - p["x_nm"], dxy[:, 1] - p["y_nm"])
            j = int(np.argmin(d))
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            rows_w.append(dict(D=p["equivalent_diameter_nm"], A=sk._aspect(p), s=p["size_nm"], x=p["x_nm"], y=p["y_nm"],
                               dist=float(d[j]), tol=tol, mD=float(det[j, 2]), mA=float(det[j, 3]), l=float(det[j, 6]),
                               w=float(det[j, 7]), fill=float(det[j, 8]), depth=float(det[j, 9]), de=float(det[j, 4])))
        # (2) returned positions: nearest true particle (any class)
        pos = np.array(res["positions_nm"]) + np.array([ox, oy])
        rows_f = []
        for q in pos:
            d = np.array([math.hypot(p["x_nm"] - q[0], p["y_nm"] - q[1]) for p in ps_all])
            j = int(np.argmin(d))
            p = ps_all[j]
            # matching detection row
            dd = np.hypot(dxy[:, 0] - q[0], dxy[:, 1] - q[1])
            k = int(np.argmin(dd))
            rows_f.append(dict(dist=float(d[j]), tol=0.5 * p["equivalent_diameter_nm"] + 5, D=p["equivalent_diameter_nm"],
                               A=sk._aspect(p), s=p["size_nm"], mD=float(det[k, 2]), mA=float(det[k, 3]),
                               l=float(det[k, 6]), w=float(det[k, 7]), depth=float(det[k, 9])))
        out[seed] = dict(wanted=rows_w, found=rows_f, check=check[1])
        print(" wanted (true D, A, size | dist to nearest det, tol | measured D, A, l, w, fill, depth)")
        for r in sorted(rows_w, key=lambda r: -r["D"]):
            hit = "HIT " if r["dist"] <= r["tol"] else "MISS"
            print("  %s D=%5.1f A=%5.1f L=%6.1f d=%5.1f | dist %6.1f tol %5.1f | mD=%5.1f mA=%5.1f l=%6.1f w=%5.1f fill=%.2f dep=%.1f"
                  % (hit, r["D"], r["A"], r["s"].get("L", 0), r["s"].get("d", 0), r["dist"], r["tol"], r["mD"], r["mA"],
                     r["l"], r["w"], r["fill"], r["depth"]))
        print(" returned positions: nearest true particle")
        for r in rows_f:
            ok = "ok  " if r["dist"] <= r["tol"] else "FALSE"
            print("  %s nearestD=%5.1f A=%5.1f s=%s dist=%6.1f | mD=%5.1f mA=%5.1f l=%6.1f w=%5.1f dep=%.1f"
                  % (ok, r["D"], r["A"], {k: round(v, 1) for k, v in r["s"].items()}, r["dist"], r["mD"], r["mA"], r["l"], r["w"], r["depth"]))
json.dump(out, open("<repo>/results/factory_runs/1218-060427_find_particles_X21/lab/find_particles/exp1.json", "w"), default=float)
