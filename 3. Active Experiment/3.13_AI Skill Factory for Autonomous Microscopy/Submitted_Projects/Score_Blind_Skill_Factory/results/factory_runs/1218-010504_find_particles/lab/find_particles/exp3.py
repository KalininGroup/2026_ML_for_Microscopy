import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]] or [7, 248]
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
        print(json.dumps(keep, default=float)[:1600])
        # error breakdown vs truth: count candidates matched to any true particle regardless of filter
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        c = np.array([[v[0] + 0, v[1] + 0] for v in out.get("candidates", [])]) if out.get("candidates") else np.zeros((0, 2))
        # candidates are relative to start-view centre; skill frame = x0 + rel; truth in start-view-centre frame:
        tx = np.array([[p["x_nm"] - cx, p["y_nm"] - cy] for p in allp]) if allp else np.zeros((0, 2))
        dd = np.array([p["equivalent_diameter_nm"] for p in allp])
        n_hit = 0; dsd = []
        for r in c:
            if len(tx):
                j = int(np.argmin(np.hypot(*(tx - r).T)))
                if np.hypot(*(tx[j] - r)) <= 0.5 * dd[j] + 5:
                    n_hit += 1; dsd.append((out["candidates"][list(map(list, c)).index(list(r))][2], dd[j]))
        print("all true in ROI", len(allp), "candidates", len(c), "candidates matching any true", n_hit)
        print("D est vs true (first 12):", [(round(a), round(b)) for a, b in dsd[:12]])
