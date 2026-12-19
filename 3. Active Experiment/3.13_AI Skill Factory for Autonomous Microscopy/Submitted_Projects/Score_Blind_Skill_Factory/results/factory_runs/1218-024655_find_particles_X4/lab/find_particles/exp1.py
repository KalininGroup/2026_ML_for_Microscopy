"""Experiment 1: where does recall go? Run the try2 skill in debug mode, compare ALL detections (any size) with the
true wanted particles. Development only (ground truth)."""
import importlib.util, json, math, pickle, sys
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try2/skill.py"
OUT = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

seeds = [int(s) for s in sys.argv[1:]] or [262]
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        if seed == seeds[0]:
            print("particle keys", allp[0])
        ps = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        det = np.array([[d[0] + ox, d[1] + oy] + d[2:] for d in res["detections"]])  # x,y,eqd,a,de,dA,L,W,dark
        print("seed", seed, params, "true", len(ps), "all", len(allp), "returned", len(res["positions_nm"]),
              "n_det", len(det), "h", res["halo_nm_on_diameter"])
        rows = []
        for p in ps:
            dd = np.hypot(det[:, 0] - p["x_nm"], det[:, 1] - p["y_nm"])
            tol = 0.5 * p["equivalent_diameter_nm"] + 5
            j = int(np.argmin(dd))
            near = np.nonzero(dd <= tol)[0]
            rows.append(dict(x=p["x_nm"], y=p["y_nm"], D=p["equivalent_diameter_nm"], a=sk._aspect(p), size=p["size_nm"],
                             shape=p.get("shape") or p.get("type") or p.get("kind"), mat=p.get("material"),
                             ndet=len(near), j=j, dmin=float(dd[j]), est=det[j, 2:].tolist() if len(near) else None))
        has = [r for r in rows if r["ndet"] > 0]
        print("  wanted with a detection within tol:", len(has), "/", len(rows))
        # of those, how many estimated inside window
        ins = [r for r in has if params["size_nm"][0] <= r["est"][0] <= params["size_nm"][1]
               and params["aspect"][0] <= r["est"][1] <= params["aspect"][1]]
        print("  of those, estimate inside class window:", len(ins))
        pickle.dump(dict(seed=seed, params=params, rows=rows, det=det, res={k: v for k, v in res.items() if k not in ("tiles", "x_cal")},
                         allp=allp), open(OUT + "exp1_seed%d.pkl" % seed, "wb"))
        # missed ones: no detection at all
        miss = [r for r in rows if r["ndet"] == 0]
        if miss:
            Ds = np.array([r["D"] for r in miss]); As = np.array([r["a"] for r in miss])
            print("  no-detection: n", len(miss), "D quantiles", np.percentile(Ds, [10, 50, 90]).round(1),
                  "aspect q", np.percentile(As, [10, 50, 90]).round(2))
        Dh = np.array([r["D"] for r in has]); print("  detected D quantiles", np.percentile(Dh, [10, 50, 90]).round(1))
        # ratio est/true eqd for detected
        rat = np.array([r["est"][0] / r["D"] for r in has])
        print("  est/true eqd quantiles", np.percentile(rat, [10, 25, 50, 75, 90]).round(2))
        if has and params["aspect"][0] >= 3:
            ra = np.array([r["est"][1] / r["a"] for r in has])
            print("  est/true aspect quantiles", np.percentile(ra, [10, 25, 50, 75, 90]).round(2))
