"""e1: run the loop2/try0 skill (debug) on seeds; compare all detections with ground truth (development only)."""
import sys, importlib.util, time, json
import numpy as np
sys.path.insert(0, "external/repo")
from factory.twin import twin, bench
from mlm3 import skills as S

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t0", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1].split(",")]
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = S._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
        print("seed", seed, params, "n particles", len(ps))
        print(" keys", list(ps[0].keys()), ps[0])
        out = mod.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print(" check", ok, det)
        dets = np.array(out["detections"])   # x, y, eqd, a, de, dA, L, W, dark  (skill frame, nm; skill frame = graded frame)
        rows = []
        for p in ps:
            s = p["size_nm"]
            rows.append([p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], S._aspect(p), s.get("d", 0) if isinstance(s, dict) else 0,
                         s.get("L", 0) if isinstance(s, dict) else 0, str(p.get("shape", p.get("kind", p.get("type", "?")))),
                         str(p.get("material", "?"))])
        np.savez(LAB + "e1_seed%d.npz" % seed, dets=dets, truth=np.array([[float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in rows]),
                 shapes=np.array([r[6] for r in rows]), mats=np.array([r[7] for r in rows]), params=np.array(list(params["size_nm"]) + list(params["aspect"])),
                 pos=np.array(out["positions_nm"]), cxy=np.array([cx, cy]), tiles=np.array([t[1] for t in out["tiles"]]))
        print(" saved")
