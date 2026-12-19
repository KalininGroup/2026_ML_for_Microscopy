"""End-to-end check of try2 with ground-truth breakdown; saves tiles for offline tuning."""
import importlib.util, json, sys, time, pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [126, 282, 7]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        keep = {k: v for k, v in out.items() if k not in ("candidates", "positions_nm")}
        print("SEED", seed, params, "ok", ok, "sec %.1f" % dt, det)
        print(json.dumps(keep, default=float)[:1500])
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        tp = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        T = np.array([[p["x_nm"] - cx, p["y_nm"] - cy] for p in tp]); TD = np.array([p["equivalent_diameter_nm"] for p in tp])
        TA = np.array([sk._aspect(p) for p in tp])
        c = np.array([[v[0], v[1]] for v in out.get("candidates", [])])
        cd = np.array([[v[2], v[3]] for v in out.get("candidates", [])])
        if len(c) and len(T):
            tree = cKDTree(c)
            hit = 0
            rows = []
            for i in range(len(T)):
                dist, j = tree.query(T[i])
                if dist <= 0.5 * TD[i] + 5:
                    hit += 1
                    rows.append((round(TD[i]), round(cd[j][0]), round(TA[i], 1), round(cd[j][1], 1)))
            print("  true wanted", len(T), "detected (any size/aspect) near a true wanted particle:", hit)
            print("  (trueD, estD, trueAsp, estAsp) first 15:", rows[:15])
            # false positives: found positions not near any wanted particle
            ttree = cKDTree(T)
            fps = [(round(v[2]), round(v[3], 1)) for v in out["candidates"] if v[4] and ttree.query([v[0], v[1]])[0] > 0.5 * 20 + 5]
            print("  found-not-wanted (D, asp) first 15:", fps[:15], "n", len(fps))
        pickle.dump({"seed": seed, "params": params, "out": {k: v for k, v in out.items()}, "truth_wanted": T, "truth_D": TD, "truth_asp": TA,
                     "all_truth": np.array([[p["x_nm"] - cx, p["y_nm"] - cy, p["equivalent_diameter_nm"], sk._aspect(p)] for p in allp])},
                    open(LAB + "outC_%d.pkl" % seed, "wb"))
