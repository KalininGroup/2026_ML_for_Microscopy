"""run try2 on a few seeds; save the 9 tiles, stage readback, truth particles, skill result for offline detector work."""
import importlib.util, json, sys, time, os
import numpy as np
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1217-231536_raster/lab/raster_count"
sk = bench()
SKILL = "<repo>/results/factory_runs/1217-231536_raster/round1/raster_count/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seeds = [int(s) for s in sys.argv[1:]]
orig = mod._img
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "raster_count", seed)
        rec = []

        def spy(mm, n, t):
            im = orig(mm, n, t)
            if abs(t - mod.EXPOSURE_S) < 1e-9:
                p = mm.specimen.stage.position
                rec.append((np.asarray(im.data).astype(np.float32), (p.x * 1e9, p.y * 1e9)))
            return im
        mod._img = spy
        out = mod.run(m, **params)
        mod._img = orig
        ok, det = sk.check(m, "raster_count", params, truth, out)
        ps = sk._particles("Au_on_holey_carbon", *params["region_nm"])
        np.savez_compressed(os.path.join(LAB, "tiles_%d.npz" % seed), tiles=np.stack([r[0] for r in rec]),
                            stage=np.array([r[1] for r in rec]))
        json.dump({"params": params, "out": {k: v for k, v in out.items() if k in ("count", "px_nm", "tiles", "dark", "bright")},
                   "check": det, "particles": [{k: p[k] for k in ("x_nm", "y_nm", "equivalent_diameter_nm")} for p in ps]},
                  open(os.path.join(LAB, "meta_%d.json" % seed), "w"), default=float)
        d = np.array([p["equivalent_diameter_nm"] for p in ps])
        print("seed", seed, ok, det, "ntiles", len(rec), "px", out.get("px_nm"), flush=True)
        print("  diam pct 5/25/50/75/95/max:", np.percentile(d, [5, 25, 50, 75, 95, 100]).round(1), flush=True)
        print("  stage readback:", [(round(r[1][0]), round(r[1][1])) for r in rec], flush=True)
