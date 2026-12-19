import json, math, sys, importlib.util, numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-022506_find_particles_D/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk2", "results/factory_runs/1218-022506_find_particles_D/loop3/find_particles/try2/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
sk = bench()
rows = []
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed, DF in ((458, -1e-6), (458, -0.5e-6), (282, -1e-6)):
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        p0 = m.specimen.stage.position
        x0, y0 = p0.x * 1e9, p0.y * 1e9
        m.optics.focusing.tem.defocus = DF
        m.optics.intensity = 0.6
        d, px = S._grab(m, 1024, 4.0)
        x = S._prep(d)
        pxn = px * 1e9
        dets = S._detect(x, px)
        M = np.array([[0.9941, -0.1085], [0.1085, 0.9941]])
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 1500, cy + oy - 1500, cx + ox + 1500, cy + oy + 1500)
        # detection positions in skill frame relative to start
        dpos = []
        for dd in dets:
            pr, pc = dd[0] - 511.5, dd[1] - 511.5
            v = np.array([pr, pc]) * pxn @ M
            dpos.append(v)
        dpos = np.array(dpos)
        for p in ps:
            tx, ty = p["x_nm"] - ox - x0, p["y_nm"] - oy - y0
            dist = np.hypot(dpos[:, 0] - tx, dpos[:, 1] - ty)
            j = int(np.argmin(dist))
            # inside the central region only
            if abs(tx) > 1300 or abs(ty) > 1300:
                continue
            s = p["size_nm"]
            asp = s["L"] / s["d"] if "L" in s else 1.0
            ok = dist[j] < 0.5 * p["equivalent_diameter_nm"] + 5
            dd = dets[j]
            rows.append((seed * 1000 + int(-DF * 1e7),p["material"], p["shape"], float(p["equivalent_diameter_nm"]), asp, s.get("d", 0), s.get("L", 0),
                         int(ok), dist[j], dd[2], dd[3], dd[4], dd[5]))
        print(seed, params, len(ps), len(dets))
import pickle
pickle.dump(rows, open(LAB + "rows2.pkl", "wb"))
