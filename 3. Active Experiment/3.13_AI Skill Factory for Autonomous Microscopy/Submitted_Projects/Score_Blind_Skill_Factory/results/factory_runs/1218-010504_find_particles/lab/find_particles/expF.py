"""End-to-end check of try3 with ground-truth breakdown; saves candidates for offline cut tuning."""
import importlib.util, json, sys, time, pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [126, 282, 248]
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
        print(json.dumps(keep, default=float)[:2500])
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        A = np.array([[p["x_nm"] - cx, p["y_nm"] - cy, p["equivalent_diameter_nm"], sk._aspect(p)] for p in allp])
        c = np.array([[v[0], v[1], v[2], v[3]] for v in out.get("candidates", [])])
        if len(c):
            tree = cKDTree(A[:, :2])
            hit = [(tree.query(v[:2])[0] <= 0.5 * A[tree.query(v[:2])[1], 2] + 5) for v in c]
            print("  candidates:", len(c), "near some true particle (any class):", int(np.sum(hit)))
        pickle.dump({"seed": seed, "params": params, "out": out, "all_truth": A}, open(LAB + "outF_%d.pkl" % seed, "wb"))
