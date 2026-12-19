import importlib.util, json, sys, time, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try1/skill.py")
skill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skill)

sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [2, 135, 392]
rec = []
orig_grab = skill._grab
def grab(m, n, t):
    a, px = orig_grab(m, n, t)
    rec.append((n, t, a.copy(), px))
    return a, px
skill._grab = grab

with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in seeds:
        rec.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        met0 = sk.metrics(m)
        t0 = time.time()
        out = skill.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        met1 = sk.metrics(m)
        print("seed", seed, params, "ok", ok, det, "%.1f s" % dt, "images", len(rec))
        print({k: v for k, v in out.items() if k not in ("positions_nm", "all_detections")})
        print("defocus_nm", met0["defocus_nm"], "->", met1["defocus_nm"], "eucZ", met0["eucentricZ_um"])
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        tc = (cx + ox, cy + oy)
        ps = sk._particles("MgO_Au_ZnO_powder", tc[0] - 3200, tc[1] - 3200, tc[0] + 3200, tc[1] + 3200)
        tp = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, d=p["equivalent_diameter_nm"], asp=sk._aspect(p), shape=p["shape"], size=p["size_nm"]) for p in ps]
        np.savez_compressed(LAB + "seed%d.npz" % seed, n=np.array([r[0] for r in rec]), t=np.array([r[1] for r in rec]),
                            px=np.array([r[3] for r in rec]), imgs=np.array([r[2] for r in rec], dtype=object),
                            truth=json.dumps(tp), out=json.dumps(out, default=float), params=json.dumps(params),
                            centre=np.array(truth["centre_nm"]), offset=np.array(truth["offset_nm"]))
        if seed == seeds[0]:
            # defocus sweep (development only) at the start position
            o = m.optics
            I0 = o.intensity
            o.intensity = out.get("intensity_used", I0)
            f = m.optics.focusing.tem
            d0 = f.defocus
            sw = []
            for dz in (-1000, -500, 500, 1000):
                f.defocus = d0 + dz * 1e-9
                a, px = orig_grab(m, 1024, 0.5)
                sw.append((dz, sk.metrics(m)["defocus_nm"], a))
            f.defocus = d0
            o.intensity = I0
            np.savez_compressed(LAB + "sweep%d.npz" % seed, dz=np.array([s[0] for s in sw]), df=np.array([s[1] for s in sw]),
                                imgs=np.array([s[2] for s in sw]))
            print("sweep defocus truth", [s[1] for s in sw])
