import sys, importlib.util, json
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 83
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    i0 = o.intensity
    mag0 = o.magnification.value
    cfg = sk._cfg(m)
    i1, lit = mod._spread_beam(m, i0)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - 28500))
    out = {}
    for name, n, t in [("t04", 1024, 0.4), ("t16", 1024, 1.6), ("t02", 1024, 0.1)]:
        im, px = mod._acq(m, n, t)
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        out[name] = im
        print(name, "mean", im.mean(), "px", px, "lod", last["lod"], "n objs", len(last["objects"]), "centre", last["centre_nm"], "field", last["field_nm"])
        if name == "t04":
            print("objects", json.dumps(last["objects"], default=float)[:1200])
            json.dump(last, open(LAB + "exp5_last_seed%d.json" % seed, "w"), default=float)
    np.savez(LAB + "exp5_seed%d.npz" % seed, **out)
    print("truth", truth, "stage", mod._stage_xy_nm(m))
    o.magnification.value = mag0
    o.intensity = i0
