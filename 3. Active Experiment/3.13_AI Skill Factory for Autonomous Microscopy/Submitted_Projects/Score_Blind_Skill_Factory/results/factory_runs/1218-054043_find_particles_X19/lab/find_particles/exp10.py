"""Exp 10 (dev only): where do the wanted 40-120 nm rods of seed 151 go in the try0 skill? (ground truth only to score)"""
import importlib.util, pickle
import numpy as np
from scipy.spatial import cKDTree
from factory.twin import twin, bench

P0 = "results/factory_runs/1218-054043_find_particles_X19/loop2/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("sk0", P0)
sk0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk0)
sk = bench()
SEED = 151
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", SEED)
    res = sk0.run(m, debug=True, **params)
    ok, chk = sk.check(m, "find_particles", params, truth, res)
    print("SEED", SEED, ok, chk, "cov", res["coverage"], "sec", res["seconds"])
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    want = [p for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
            and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
    det = np.array(res["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth (x,y in readback nm)
    dxy = np.stack([det[:, 0] + ox, det[:, 1] + oy], 1)
    tr = cKDTree(dxy)
    pos = np.array(res["positions_nm"]) + np.array([ox, oy])
    trp = cKDTree(pos)
    x0y0 = res["x0y0"]
    print("x0y0", x0y0, "centre", cx, cy)
    rows = []
    for p in want:
        tol = 0.5 * p["equivalent_diameter_nm"] + 5
        dd, ii = tr.query([p["x_nm"], p["y_nm"]], k=1)
        dp, _ = trp.query([p["x_nm"], p["y_nm"]], k=1)
        L = p["size_nm"]["L"]; d = p["size_nm"]["d"]; D = p["equivalent_diameter_nm"]
        r = det[ii] if dd <= tol else None
        rows.append(dict(x=p["x_nm"] - cx, y=p["y_nm"] - cy, D=D, L=L, d=d, a=L / d, matched=bool(dp <= tol),
                         det=None if r is None else dict(eqd=r[2], a=r[3], l=r[6], w=r[7], fill=r[8], de=r[4]),
                         dnear=float(dd)))
    n_matched = sum(r["matched"] for r in rows)
    print("wanted", len(rows), "matched", n_matched)
    for r in sorted(rows, key=lambda r: r["matched"]):
        dt = r["det"]
        print("%s x %6.0f y %6.0f D %5.1f L %5.0f d %4.1f a %4.1f | %s" % (
            "OK  " if r["matched"] else "MISS", r["x"], r["y"], r["D"], r["L"], r["d"], r["a"],
            "no detection (nearest %.0f nm)" % r["dnear"] if dt is None else
            "det eqd %.1f a %.1f l %.0f w %.0f fill %.2f de %d" % (dt["eqd"], dt["a"], dt["l"], dt["w"], dt["fill"], dt["de"])))
    pickle.dump(dict(rows=rows, res={k: v for k, v in res.items() if k not in ("tiles",)}),
                open("results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/exp10.pkl", "wb"))
