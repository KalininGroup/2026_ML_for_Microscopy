"""Experiment 1: where are the true wanted rods lost in the try0 skill (40-120 nm rods)?
Runs the skill with debug=True, and for every true wanted particle finds the nearest detection (any D / aspect)."""
import importlib.util, json, math, sys, time
import numpy as np
from factory.twin import twin, bench

SKILL = sys.argv[1]
SEEDS = [int(s) for s in sys.argv[2].split(",")]
OUT = sys.argv[3]

spec = importlib.util.spec_from_file_location("skill_under_test", SKILL)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
res_all = {}
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in SEEDS:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        r = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, r)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = [p for p in sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
              if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        dets = np.array(r.get("detections", []), dtype=float)   # x, y, eqd, a, de, area, l, w, fill, depth (skill frame)
        found = r["positions_nm"]
        print("seed", seed, params, "ok", ok, det, "sec %.1f" % dt, "img", r.get("n_images"), "ndet", len(dets))
        rows = []
        for p in ps:
            px_, py_ = p["x_nm"] - ox, p["y_nm"] - oy        # true position in the skill frame
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            best = None
            if len(dets):
                d = np.hypot(dets[:, 0] - px_, dets[:, 1] - py_)
                j = int(np.argmin(d)); best = (float(d[j]), dets[j])
            hit = any(math.hypot(f[0] - px_, f[1] - py_) <= tol for f in found)
            rows.append(dict(D=p["equivalent_diameter_nm"], a=sk._aspect(p), tol=tol, hit=hit,
                             dist=None if best is None else best[0],
                             dD=None if best is None else float(best[1][2]), da=None if best is None else float(best[1][3]),
                             l=None if best is None else float(best[1][6]), w=None if best is None else float(best[1][7]),
                             size=p["size_nm"]))
        for q in sorted(rows, key=lambda q: q["D"]):
            st = "HIT " if q["hit"] else "miss"
            dd = "none" if q["dist"] is None else "dist %5.1f detD %6.1f deta %5.2f l %6.1f w %5.1f" % (q["dist"], q["dD"], q["da"], q["l"], q["w"])
            print("  %s trueD %6.1f a %5.2f tol %5.1f | %s | size %s" % (st, q["D"], q["a"], q["tol"], dd, q["size"]))
        res_all[seed] = dict(rows=rows, f1=det["f1"], found=len(found), true=len(ps),
                             keys={k: v for k, v in r.items() if k in ("n_images", "coverage", "focus_offset_um", "rod_mask_erosion_nm", "notes")})
        # false positives: found positions without a match
        fp = []
        for f in found:
            ok_ = any(math.hypot(p["x_nm"] - ox - f[0], p["y_nm"] - oy - f[1]) <= 0.5 * p["equivalent_diameter_nm"] + 5 for p in ps)
            if not ok_:
                # nearest detection params and nearest true particle of any class
                allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
                dd_ = [(math.hypot(p["x_nm"] - ox - f[0], p["y_nm"] - oy - f[1]), p) for p in allp]
                dd_.sort(key=lambda t: t[0])
                dist, pp = dd_[0]
                j = int(np.argmin(np.hypot(dets[:, 0] - f[0], dets[:, 1] - f[1])))
                fp.append((float(dist), pp["equivalent_diameter_nm"], sk._aspect(pp), float(dets[j][2]), float(dets[j][3])))
        print("  false positives (dist to nearest true particle of any class, its D, aspect | detected D, aspect):")
        for q in fp:
            print("    dist %6.1f trueD %6.1f a %5.2f | detD %6.1f deta %5.2f" % q)
json.dump(res_all, open(OUT, "w"), default=float)
