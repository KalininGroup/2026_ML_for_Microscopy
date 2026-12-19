"""Experiment 1: run the loop2/try1 skill on a few seeds, record every tile (+ pixel size + stage readout) and the
full true particle list (all kinds, skill frame). Used to analyse false positives offline."""
import importlib.util, pickle, sys, time
import numpy as np
from factory.twin import twin, bench

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
SKILL = ROOT + "loop2/find_particles/try2/skill.py"

spec = importlib.util.spec_from_file_location("skill_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        print("seed", seed, params, flush=True)
        rec = []
        orig = mod._grab

        def grab(mm, n, t, _rec=rec, _orig=orig):
            a, p = _orig(mm, n, t)
            pos = mm.specimen.stage.position
            _rec.append({"n": int(n), "t": float(t), "pix": p, "stage": (pos.x * 1e9, pos.y * 1e9), "data": a.astype(np.float32)})
            return a, p
        mod._grab = grab
        t0 = time.time()
        out = mod.run(m, **params)
        mod._grab = orig
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        parts = []
        for p in ps:
            s = p["size_nm"]
            parts.append({"x": p["x_nm"] - ox, "y": p["y_nm"] - oy, "eqd": p["equivalent_diameter_nm"], "asp": sk._aspect(p),
                          "size": dict(s), "kind": p.get("kind", p.get("type", None))})
        res = sk.check(m, "find_particles", params, truth, out)
        print(" check", res, "%.1fs" % (time.time() - t0), {k: v for k, v in out.items() if k in ("weak_link", "retaken", "fallback_links", "n_detected_deep", "n_shallow_dropped", "n_returned", "box_covered_fraction", "returned_eqd_hist", "axes_det", "error", "n_images")}, flush=True)
        pickle.dump({"seed": seed, "params": params, "truth": truth, "rec": rec, "particles": parts, "out": out,
                     "start": truth["centre_nm"]}, open(LAB + "x2_seed%d.pkl" % seed, "wb"))
