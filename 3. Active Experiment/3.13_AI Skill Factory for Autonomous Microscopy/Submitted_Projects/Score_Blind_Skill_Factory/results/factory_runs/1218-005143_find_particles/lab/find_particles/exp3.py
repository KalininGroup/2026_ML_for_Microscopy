import json, time, sys, math, importlib.util
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-005143_find_particles/lab/find_particles/"
SK = "results/factory_runs/1218-005143_find_particles/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", SK)
skill = importlib.util.module_from_spec(spec); spec.loader.exec_module(skill)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [95, 246]


def probe(m):
    return json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]


with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        print("== seed", seed, params, flush=True)
        # intensity walk check (truth): image centre at several intensities
        i0 = m.optics.intensity
        for I in (i0, 0.40, 0.35, 0.30):
            m.optics.intensity = I
            skill._grab(m, 256, 0.05)
            print("  I=%.3f true view centre" % I, probe(m))
        m.optics.intensity = i0
        t0 = time.time()
        d = skill._acquire(m, probe=probe)
        t_acq = time.time() - t0
        print("acq time %.1f s, tiles %d, notes %s, intensity %s flat %s px %.3f" % (
            t_acq, len(d["tiles"]), d["notes"], d.get("intensity"), d.get("flat_found"), d["px_nm"]), flush=True)
        print("true centres:", [t["probe"] for t in d["tiles"]])
        print("restored: intensity", m.optics.intensity, "stage", m.specimen.stage.position)
        np.savez_compressed(LAB + "exp3_%d.npz" % seed, tiles=np.stack([t["img"] for t in d["tiles"]]).astype(np.float32),
                            cal=np.stack([c["img"] for c in d["cal"]]).astype(np.float32))
        meta = {"x0": d["x0_nm"], "y0": d["y0_nm"], "px": d["px_nm"], "cmds": [t["cmd"] for t in d["tiles"]],
                "ij": [t.get("ij") for t in d["tiles"]], "cal_cmds": [c["cmd"] for c in d["cal"]], "i0": d["i0"],
                "intensity": d.get("intensity"), "probes": [t["probe"] for t in d["tiles"]], "params": params,
                "offset": truth["offset_nm"], "centre": truth["centre_nm"]}
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 4000, cy + oy - 4000, cx + ox + 4000, cy + oy + 4000)
        meta["particles"] = [{"x": p["x_nm"], "y": p["y_nm"], "d": float(p["equivalent_diameter_nm"]), "a": sk._aspect(p),
                              "shape": p["shape"], "pop": p["population"], "size": p["size_nm"]} for p in ps]
        json.dump(meta, open(LAB + "exp3_%d.json" % seed, "w"))
        res = skill._analyze(d, params["size_nm"], params["aspect"], return_all=True)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("RESULT seed", seed, "ok", ok, det, flush=True)
        print("info", json.dumps({k: v for k, v in res["info"].items() if k != "noise_sigma"}, default=str)[:1800])
        print("noise sigma", res["info"]["noise_sigma"])
