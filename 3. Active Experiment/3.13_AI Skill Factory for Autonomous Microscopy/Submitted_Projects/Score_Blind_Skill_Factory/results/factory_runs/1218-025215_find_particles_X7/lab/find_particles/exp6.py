"""Defocus scan on the twin: how visible are the true wanted particles vs objective defocus?"""
import sys, importlib.util, json, math
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
magn = float(sys.argv[2]) if len(sys.argv) > 2 else 11000
texp = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
deltas = [float(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else [-1500, -1000, -600, -300, 0, 300, 600, 1000, 1500]

with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    o = m.optics
    cfg = sk._cfg(m)
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - magn))
    i1, lit, cnt = mod._spread_beam(m, i0)
    print("intensity", i0, "->", i1, lit, cnt)
    f = o.focusing.tem
    base = f.defocus
    res = {}
    lo, hi = params["size_nm"]
    a_lo, a_hi = params["aspect"]
    for d in deltas:
        f.defocus = base + d * 1e-9
        img, px = mod._acq(m, 1024, texp)
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        mt = sk.metrics(m)
        res[d] = img
        print("delta", d, "true defocus", round(mt["defocus_nm"], 1), "mean", round(img.mean()), "px", round(px, 3), "lod", last["lod"])
        np.save(LAB + "exp6_s%d_d%d.npy" % (seed, int(d)), img.astype(np.float32))
    cx, cy = last["centre_nm"]
    fov = last["field_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx - fov / 2, cy - fov / 2, cx + fov / 2, cy + fov / 2)
    wanted = [p for p in ps if lo <= p["equivalent_diameter_nm"] <= hi and a_lo <= sk._aspect(p) <= a_hi]
    print("particles in view", len(ps), "wanted", len(wanted))
    from collections import Counter
    print(Counter((p["population"]) for p in ps))
    print(Counter((p["population"]) for p in wanted))
    json.dump([{"x": p["x_nm"], "y": p["y_nm"], "d": p["equivalent_diameter_nm"], "pop": p["population"], "shape": p["shape"],
                "wanted": p in wanted} for p in ps], open(LAB + "exp6_s%d_parts.json" % seed, "w"))
    json.dump({"cx": cx, "cy": cy, "fov": fov, "px": px}, open(LAB + "exp6_s%d_meta.json" % seed, "w"))
    f.defocus = base
    print("restored defocus", sk.metrics(m)["defocus_nm"])
