"""j2: run try1 on one seed with debug=True; list wanted truths that were not returned, with the nearest detection."""
import sys, math, pickle, importlib.util
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
path = "results/factory_runs/1218-024554_find_particles_X1/loop4/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("s_try1", path)
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
sk = bench()
seed = int(sys.argv[1])
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
    res = s.run(m, debug=True, **params)
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print("seed", seed, params, ok, det, flush=True)
T = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, eqd=float(p["equivalent_diameter_nm"]), shape=p["shape"], size=dict(p["size_nm"])) for p in ps]
pickle.dump(dict(seed=seed, params=params, T=T, det=res["detections"], pos=res["positions_nm"], check=det,
                 tiles=[(t[0], t[1]) for t in res["tiles"]], x0y0=res["x0y0"], M=res["image_to_stage"], pxn=res["pixel_nm"]),
            open(LAB + "j2_%d.pkl" % seed, "wb"))
lo, hi = params["size_nm"]; a0, a1 = params["aspect"]
D = np.array(res["detections"])
print("detections (all rods candidates):", len(D))
want = []
for p in T:
    a = p["size"]["L"] / p["size"]["d"] if "L" in p["size"] else 1.0
    if lo <= p["eqd"] <= hi and a0 <= a <= a1:
        want.append((p, a))
print("wanted", len(want))
pos = np.array(res["positions_nm"])
for p, a in want:
    dd = np.hypot(D[:, 0] - p["x"], D[:, 1] - p["y"])
    j = int(np.argmin(dd))
    tol = 0.5 * p["eqd"] + 5
    ret = bool(len(pos) and (np.hypot(pos[:, 0] - p["x"], pos[:, 1] - p["y"]) <= tol).any())
    near = "nearest det %.0f nm: eqd %.1f a %.2f edgepx %.0f" % (dd[j], D[j, 2], D[j, 3], D[j, 4]) if dd[j] < 60 else "no det within 60 nm"
    print("  %s true d %.1f L %.1f eqd %.1f a %.2f | %s | %s" % ("RET " if ret else "MISS", p["size"]["d"], p["size"]["L"], p["eqd"], a, near, ""))
