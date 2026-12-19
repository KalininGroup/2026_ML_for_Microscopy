"""Through-focus series on the start field (no stage move): scan for the contrast minimum like the skill, then
image at several defocus offsets from the minimum.  Stores images + particle truth + image centre (skill frame).
usage: l4_focus.py <seed>"""
import importlib.util, json, sys, time, pickle
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-030747_find_particles_X9/loop3/find_particles/try1/skill.py"
LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("cand", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
OFFS = [0.0, -300.0, -700.0, -1500.0, -3000.0, 700.0]
with twin(slot=25) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    ox, oy = truth["offset_nm"]
    log = {"images": 0}
    t0 = time.time()
    mod._spread_beam(m, log)
    foc = m.optics.focusing.tem
    df0 = float(foc.defocus)
    dz = mod._focus_scan(m, 1024, 1.0, log)
    print("scan", log["focus_scan"], "min offset nm", None if dz is None else dz * 1e9, "t", time.time() - t0)
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    allp = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
    P = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, d=float(p["equivalent_diameter_nm"]), asp=sk._aspect(p), shape=p["shape"])
         for p in allp]
    res = []
    for off in OFFS:
        foc.defocus = df0 + dz + off * 1e-9
        d, px = mod._grab(m, 1024, 1.0)
        c = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]["centre_nm"]
        met = sk.metrics(m)
        res.append({"off": off, "img": d.astype(np.float32), "px": px, "centre": (c[0] - ox, c[1] - oy),
                    "defocus_nm": met.get("defocus_nm")})
        print("off", off, "true defocus", met.get("defocus_nm"), "t", round(time.time() - t0, 1))
    foc.defocus = df0
    pickle.dump({"params": params, "P": P, "res": res, "scan": log["focus_scan"]}, open(LAB + "l4_focus_s%d.pkl" % seed, "wb"))
