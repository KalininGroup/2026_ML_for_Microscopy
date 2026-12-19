import json, math, sys
import numpy as np
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
# (seed, px nm, n, P) from the loop-1 try-3 runs (notebook)
cfgs = {193: (1.745, 4096, [[-0.994, 0.1098], [-0.1098, -0.994]], (5.5, 4.1)),
        403: (3.49, 2048, [[-0.994, 0.1096], [-0.1096, -0.994]], (5.4, 4.0))}
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed, (px, n, P, Xc) in cfgs.items():
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"][0] + ox, truth["centre_nm"][1] + oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
        P = np.array(P)
        rows = []
        for p in ps:
            X = np.array([p["x_nm"] - cx, p["y_nm"] - cy]) + np.array(Xc) * 0  # X + Xc = true offset ; X = -px P^T q - Xc
            Xs = X - np.array(Xc)
            q = -(P @ Xs) / px
            asp = (p["size_nm"]["L"] / max(p["size_nm"].get("d", 1.0), 1e-6)) if "L" in p["size_nm"] else 1.0
            rows.append([q[0] + (n - 1) / 2.0, q[1] + (n - 1) / 2.0, float(p["equivalent_diameter_nm"]), asp,
                         1.0 if (params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= asp <= params["aspect"][1]) else 0.0])
        rows = np.array(rows)
        np.save(LAB + "t4truth_%d.npy" % seed, rows)
        print(seed, params, "n_all", len(rows), "wanted", int(rows[:, 4].sum()), "pop keys", list(ps[0].keys()), ps[0]["population"] if ps else None)
