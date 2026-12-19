"""Experiment 3: compare detections (debug) with the true particles, to see where F1 is lost (development only)."""
import importlib.util
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

SK = sys.argv[3] if len(sys.argv) > 3 else "<repo>/results/factory_runs/1218-042606_find_particles_X13/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("sk0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
bk = bench()
seeds = [int(a) for a in sys.argv[1].split(",")]
tc = float(sys.argv[2])
if hasattr(mod, "TARGET_COUNTS"):
    mod.TARGET_COUNTS = tc
with twin(slot=17) as port:
    for seed in seeds:
        m = bk.connect(port)
        params, truth = bk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = bk.check(m, "find_particles", params, truth, res)
        print(json.dumps({"seed": seed, "params": params, "ok": bool(ok), "det": det, "sec": round(dt, 1)}), flush=True)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = bk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        print("example particle", allp[0])
        want = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
                and params["aspect"][0] <= bk._aspect(p) <= params["aspect"][1]]
        dets = np.array([[d[0] + ox, d[1] + oy] + list(d[2:]) for d in res.get("detections", [])])
        print("n true all", len(allp), "wanted", len(want), "n det", len(dets))
        lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
        # (1) wanted particles: nearest detection and its measurement
        miss = 0
        rows = []
        for p in want:
            dd = np.hypot(dets[:, 0] - p["x_nm"], dets[:, 1] - p["y_nm"])
            j = int(np.argmin(dd))
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            s = p["size_nm"]
            rows.append((dd[j] <= tol, p["equivalent_diameter_nm"], bk._aspect(p), s.get("L", 0), s.get("d", 0),
                         dets[j, 2], dets[j, 3], dets[j, 6], dets[j, 7], dd[j], p.get("shape", p.get("kind", "?"))))
        print("WANTED: found?, trueD, trueA, L, d | measD, measA, l, w | dist, shape")
        nin = 0
        for r in rows:
            inwin = lo <= r[5] <= hi and alo / 1.2 <= r[6] <= ahi * 1.2
            nin += inwin
            print("%d  D%6.1f A%5.1f L%6.1f d%5.1f | D%6.1f A%5.1f l%6.1f w%5.1f | %6.1f %s  inwin=%d" % (
                (r[0],) + r[1:5] + r[5:9] + (r[9], r[10], inwin)))
        # (2) detections inside the window without a match: nearest true particle
        fp = 0
        print("FALSE POSITIVES: measD, measA, l, w | nearest true (any class): dist, D, A, shape")
        for d in dets:
            if not (lo <= d[2] <= hi and alo / 1.2 <= d[3] <= ahi * 1.2):
                continue
            dd = np.hypot(np.array([p["x_nm"] for p in allp]) - d[0], np.array([p["y_nm"] for p in allp]) - d[1])
            j = int(np.argmin(dd))
            p = allp[j]
            ok_ = dd[j] <= 0.5 * p["equivalent_diameter_nm"] + 5 and p in want
            if not ok_:
                fp += 1
                print("FP D%6.1f A%5.1f l%6.1f w%5.1f | dist %6.1f trueD %6.1f trueA %5.1f %s" % (
                    d[2], d[3], d[6], d[7], dd[j], p["equivalent_diameter_nm"], bk._aspect(p), p.get("shape", p.get("kind", "?"))))
        print("n false positives", fp)
