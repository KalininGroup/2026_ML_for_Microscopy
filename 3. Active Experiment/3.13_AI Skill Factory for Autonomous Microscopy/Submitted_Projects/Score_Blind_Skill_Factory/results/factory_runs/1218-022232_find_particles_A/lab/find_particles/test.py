import sys, time, json, importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print(seed, params, ok, round(dt, 1), det)
        print(json.dumps(out["measured"], default=float))
        import numpy as np, math
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        ps = [q for q in ps if params["size_nm"][0] <= q["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= sk._aspect(q) <= params["aspect"][1]]
        T = np.array([[q["x_nm"] - ox - cx, q["y_nm"] - oy - cy] for q in ps])
        F = np.array(out["positions_nm"]) - np.array([cx, cy])
        ctr = F[(np.abs(F[:, 0]) < 1300) & (np.abs(F[:, 1]) < 1300)]
        off = []
        for f in ctr:
            dd = T - f; k = np.argmin(np.hypot(*dd.T))
            if np.hypot(*dd[k]) < 150: off.append(dd[k])
        off = np.array(off)
        print("central found", len(ctr), "with truth <150nm", len(off), "mean off", off.mean(0) if len(off) else None, "std", off.std(0) if len(off) else None)
