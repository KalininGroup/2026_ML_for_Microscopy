import sys, importlib.util, json, time, math
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 390
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    out = mod.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = [p for p in sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
          if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
          and params["aspect"][0] <= sk._aspect(p) <= params["aspect"][1]]
    T = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"]] for p in ps])
    F = np.array([[v[0] + ox, v[1] + oy] for v in out["positions_nm"]])
    allc = out.get("debug_candidates", [])
    C = np.array([[d["x"] + ox, d["y"] + oy, d["eq"], d["aspect"], d["z"]] for d in allc])
    json.dump({"T": T.tolist(), "F": F.tolist(), "C": C.tolist(), "centre": [cx, cy]}, open(LAB + "exp8_s%d.json" % seed, "w"))
    # nearest-neighbour displacement of found to true
    d = F[:, None, :] - T[None, :, :2]
    dist = np.hypot(d[..., 0], d[..., 1])
    nn = dist.argmin(1)
    print("found", len(F), "true", len(T), "median nn dist", np.median(dist.min(1)))
    vec = d[np.arange(len(F)), nn]
    close = dist.min(1) < 120
    print("close (<120nm) n", close.sum(), "mean vec", vec[close].mean(0), "std", vec[close].std(0))
    # displacement vs radius
    r = np.hypot(F[:, 0] - cx, F[:, 1] - cy)
    for lo_, hi_ in ((0, 1000), (1000, 2000), (2000, 3000), (3000, 5000)):
        mk = (r >= lo_) & (r < hi_) & close
        print("radius", lo_, hi_, "n", mk.sum(), "mean vec", vec[mk].mean(0) if mk.sum() else None)
    # how many true are matched at tolerances; and recall of candidates ignoring size/aspect
    Call = C[:, :2]
    dd = np.hypot(Call[:, None, 0] - T[None, :, 0], Call[:, None, 1] - T[None, :, 1])
    print("candidates", len(C), "true wanted with a candidate within 25 nm:", int((dd.min(0) < 25).sum()), "of", len(T))
    print("candidates z<-6:", int((C[:, 4] < -6).sum()))
