import sys, math, json, importlib.util, numpy as np
from factory.twin import twin, bench
sk = bench()
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
P = "results/factory_runs/1218-022232_find_particles_A/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", P); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=23) as port:
    m = sk.connect(port)
    for s in seeds:
        params, truth = sk.prepare(m, "find_particles", s)
        mags = list(m.optics.magnification.available_values)
        i0 = m.optics.intensity
        m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - 8300))
        m.optics.intensity = i0 * 0.6
        W, pxw = S._snap(m, 2048, 1.0)
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        np.save(D + "W_%d.npy" % s, W)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx += ox; cy += oy
        ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        print(s, params, "true all", len(ps), "wide centre", mt["centre_nm"], "start centre", cx, cy)
        sel = [p for p in ps if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1] and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
        print(" wanted", len(sel))
        np.save(D + "T_%d.npy" % s, np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps]))
        np.save(D + "C_%d.npy" % s, np.array(mt["centre_nm"]))
