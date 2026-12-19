import sys, json, math, importlib.util, pickle
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("t0", SK)
t0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t0)
sk = bench()
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
seeds = [int(s) for s in sys.argv[1:]] or [350]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = t0.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        print("seed", seed, params, "n true all", len(allp), "found", len(res["positions_nm"]))
        # type census
        kinds = {}
        for p in allp:
            s = p["size_nm"]; k = (p.get("shape") or p.get("kind") or p.get("type") or str(sorted(s.keys())))
            kinds[k] = kinds.get(k, 0) + 1
        print(kinds)
        print("sample particle:", allp[0])
        det = res["detections"]  # x,y,eqd,a,de,dA,L,W,dark
        dets = np.array([d[:2] + [d[2], d[3]] + d[5:] for d in det])
        # match each truth particle to nearest detection
        rows = []
        for p in allp:
            px_, py_ = p["x_nm"] - ox, p["y_nm"] - oy   # truth in skill frame (sk adds ox back)
            # skill frame = truth - offset? check['found'] adds ox to found, so found + o == truth => found = truth - o
            d2 = np.hypot(dets[:, 0] - px_, dets[:, 1] - py_)
            j = int(np.argmin(d2))
            rows.append((p, j, d2[j]))
        pickle.dump(dict(allp=allp, dets=dets, rows=[(r[1], r[2]) for r in rows], ox=ox, oy=oy, params=params,
                         pos=res["positions_nm"], tiles=res["tiles"], px=res["px"], x0y0=res["x0y0"],
                         truth=truth), open(OUT + "exp1_seed%d.pkl" % seed, "wb"))
        tl = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        print("true wanted", len(tl))
        for p, j, dist in rows:
            if p in tl:
                s = p["size_nm"]
                tol = 0.5 * p["equivalent_diameter_nm"] + 5
                print("TRUE D=%.0f asp=%.1f %s | nearest det dist %.0f (tol %.0f) eqd %.0f a %.1f dA %.0f L %.0f W %.0f dark %.1f" % (
                    p["equivalent_diameter_nm"], sk._aspect(p), {k: round(v) for k, v in s.items()}, dist, tol,
                    dets[j, 2], dets[j, 3], dets[j, 4], dets[j, 5], dets[j, 6], dets[j, 7]))
        sk.check
        print(sk.check(m, "find_particles", params, truth, res))
