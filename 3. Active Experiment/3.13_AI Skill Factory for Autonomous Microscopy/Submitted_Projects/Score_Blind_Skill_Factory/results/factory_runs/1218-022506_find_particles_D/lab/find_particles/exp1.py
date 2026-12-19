import sys, math, json
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-022506_find_particles_D/loop2/find_particles/try2")
import importlib.util
spec = importlib.util.spec_from_file_location("sk2", "results/factory_runs/1218-022506_find_particles_D/loop2/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
from factory.twin import twin, bench
sk = bench(); S = sk
seed = int(sys.argv[1])
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    res = mod.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
    ps = S._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print(params, len(ps))
    print(ps[0])
    det = res["detections"]
    # match each true particle (all) to nearest detection
    rows = []
    for p in ps:
        best = None
        for d in det:
            dist = math.hypot(p["x_nm"] - (d[0] + ox), p["y_nm"] - (d[1] + oy))
            if best is None or dist < best[0]:
                best = (dist, d)
        wanted = params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= S._aspect(p) <= params["aspect"][1]
        near = best and best[0] <= 0.5 * p["equivalent_diameter_nm"] + 5
        rows.append((wanted, p, best, near))
    print("true particles all:", len(ps), "wanted:", sum(r[0] for r in rows))
    print("wanted-matched-to-detection (any class):", sum(1 for r in rows if r[0] and r[3]))
    for w, p, b, near in rows:
        if w:
            s = p["size_nm"]
            d = b[1] if near else None
            print("W", p.get("material"), s, "eqd %.0f asp %.1f" % (p["equivalent_diameter_nm"], S._aspect(p)),
                  "->", None if d is None else "eqd %.0f a %.1f dA %.0f L %.0f W %.0f dark %.1f" % tuple(d[2:8]))
    # false positives: detections in window passing class but not matching a wanted particle
    n = 0
    for d in det:
        eqd, a = d[2], d[3]
        if params["size_nm"][0] <= eqd <= params["size_nm"][1] and params["aspect"][0] <= a <= params["aspect"][1]:
            hit = None
            for p in ps:
                if math.hypot(p["x_nm"] - (d[0] + ox), p["y_nm"] - (d[1] + oy)) <= 0.5 * p["equivalent_diameter_nm"] + 5:
                    hit = p; break
            if hit is None or not (params["size_nm"][0] <= hit["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= S._aspect(hit) <= params["aspect"][1]):
                n += 1
                if n <= 25:
                    print("FP eqd %.0f a %.1f dA %.0f L %.0f W %.0f dark %.1f" % tuple(d[2:8]), "true:", None if hit is None else (hit["size_nm"], hit["equivalent_diameter_nm"], hit.get("material")))
    print("FP total", n)
