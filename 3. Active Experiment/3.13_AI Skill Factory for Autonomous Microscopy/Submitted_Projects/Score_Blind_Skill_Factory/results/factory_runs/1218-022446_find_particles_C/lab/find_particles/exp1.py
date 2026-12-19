import sys, json, math, importlib.util
import numpy as np
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s1", "<repo>/results/factory_runs/1218-022446_find_particles_C/loop3/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
from mlm3 import skills as S
with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in (246, 453):
        params, truth = sk.prepare(m, "find_particles", seed)
        out = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = S._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        print("seed", seed, params, "n true all", len(ps))
        print(ps[0])
        det = out["detections"]
        rows = []
        for d in det:
            x, y = d[0] + ox, d[1] + oy
            best = None
            for p in ps:
                dd = math.hypot(p["x_nm"] - x, p["y_nm"] - y)
                if dd <= 0.5 * p["equivalent_diameter_nm"] + 5 and (best is None or dd < best[0]):
                    best = (dd, p)
            rows.append((d, best[1] if best else None))
        for d, p in rows:
            tag = "none" if p is None else "%s/%.0f/%.1f" % (p.get("material", p.get("kind", p.get("type", "?"))), p["equivalent_diameter_nm"], S._aspect(p))
            print("eqd %.1f asp %.1f dA %.1f L %.1f W %.1f dark %.2f -> %s" % (d[2], d[3], d[4], d[5], d[6], d[7] if len(d) > 7 else 0, tag))
