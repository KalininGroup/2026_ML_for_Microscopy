import sys, time, json, importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022232_find_particles_A/loop3/find_particles/try1/skill.py")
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
        import numpy as np
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = [q for q in sk._particles("MgO_Au_ZnO_powder", cx-3000, cy-3000, cx+3000, cy+3000)
              if params["size_nm"][0] <= q["equivalent_diameter_nm"] <= params["size_nm"][1]]
        T = np.array([[q["x_nm"], q["y_nm"]] for q in ps])
        F = np.array(out["positions_nm"]) + np.array([ox, oy])
        if len(F):
            v = np.array([T[np.argmin(np.hypot(*(T - f).T))] - f for f in F])
            print("  nearest-truth vec median", np.median(v, 0), "dist med", np.median(np.hypot(*v.T)))
        meas = out["measured"]
        print(seed, params, ok, round(dt, 1), det)
        print("  ", {k: v for k, v in meas.items()})
