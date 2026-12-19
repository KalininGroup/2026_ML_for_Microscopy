"""Experiment 1: where is the recall lost in the best version (try0)? Compare debug detections with ground truth."""
import importlib.util
import json
import math
import sys
import numpy as np

from factory.twin import twin, bench

SKILL = "<repo>/results/factory_runs/1218-044638_find_particles_X14/loop1/find_particles/try0/skill.py"
OUT = "<repo>/results/factory_runs/1218-044638_find_particles_X14/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk0", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
seeds = [int(a) for a in sys.argv[1:]] or [139]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        if seed == seeds[0]:
            print("sample particle:", allp[0])
        lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
        want = [p for p in allp if lo <= p["equivalent_diameter_nm"] <= hi and alo <= sk._aspect(p) <= ahi]
        det = np.array(res.get("detections", []))  # x, y, eqd, a, de, area, l, w, fill, depth (skill frame, nm)
        print("seed", seed, params, "true wanted", len(want), "all", len(allp), "detections", len(det), "returned", len(res["positions_nm"]))
        rows = []
        for p in allp:
            px_, py_ = p["x_nm"] - ox, p["y_nm"] - oy
            if len(det):
                dd = np.hypot(det[:, 0] - px_, det[:, 1] - py_)
                j = int(np.argmin(dd))
                dmin = float(dd[j])
                meas = det[j]
            else:
                dmin, meas = 1e9, None
            D = p["equivalent_diameter_nm"]
            tol = 0.5 * D + 5
            rows.append(dict(D=float(D), a=float(sk._aspect(p)), kind=str(p.get("shape", "?")), dmin=float(dmin), tol=float(tol),
                             md=0.0 if meas is None else float(meas[2]), ma=0.0 if meas is None else float(meas[3]),
                             mdepth=0.0 if meas is None else float(meas[9]),
                             wanted=bool(lo <= D <= hi and alo <= sk._aspect(p) <= ahi)))
        json.dump(rows, open(OUT + "exp1_seed%d.json" % seed, "w"))
        # summary of the wanted ones
        W = [r for r in rows if r["wanted"]]
        det_ok = [r for r in W if r["dmin"] <= r["tol"]]
        print(" wanted detected (any class, within tol): %d / %d" % (len(det_ok), len(W)))
        inwin = [r for r in det_ok if lo <= r["md"] <= hi and r["ma"] >= alo / 1.2 and r["ma"] <= ahi * 1.2]
        print(" detected and inside the window (should be returned):", len(inwin))
        # for the detected-but-rejected: measured D / true D, aspect
        rej = [r for r in det_ok if r not in inwin]
        if rej:
            print(" rejected after detection: n=%d  median md/D=%.2f  median ma=%.2f" % (
                len(rej), np.median([r["md"] / r["D"] for r in rej]), np.median([r["ma"] for r in rej])))
            for lo_, hi_ in ((lo, lo * 1.5), (lo * 1.5, hi)):
                s = [r for r in W if lo_ <= r["D"] < hi_]
                dt = [r for r in s if r["dmin"] <= r["tol"]]
                print("   true D in [%.0f,%.0f): wanted %d detected %d" % (lo_, hi_, len(s), len(dt)))
        md_ratio = [r["md"] / r["D"] for r in det_ok]
        print(" measured/true D of detected wanted: median %.2f  p10 %.2f  p90 %.2f" % (
            np.median(md_ratio), np.percentile(md_ratio, 10), np.percentile(md_ratio, 90)))
        # by true D bins: detection rate and in-window rate
        bins = np.linspace(lo, hi, 5)
        for b0, b1 in zip(bins[:-1], bins[1:]):
            s = [r for r in W if b0 <= r["D"] < b1 + 1e-9]
            d1 = [r for r in s if r["dmin"] <= r["tol"]]
            d2 = [r for r in d1 if r in inwin]
            md = np.median([r["md"] / r["D"] for r in d1]) if d1 else float("nan")
            print("   D %.0f-%.0f: wanted %d, detected %d, returned-by-window %d, median md/D %.2f" % (b0, b1, len(s), len(d1), len(d2), md))
        print(" true aspect of wanted: p10 %.2f median %.2f p90 %.2f" % tuple(np.percentile([r["a"] for r in W], [10, 50, 90])))
        print(" kinds:", {k: sum(1 for r in W if r["kind"] == k) for k in set(r["kind"] for r in W)})
        print(" not detected at all (nearest det farther than 3 tol):", sum(1 for r in W if r["dmin"] > 3 * r["tol"]))
        print(" coverage", res.get("coverage"), "n_detected", res.get("n_detected"))
