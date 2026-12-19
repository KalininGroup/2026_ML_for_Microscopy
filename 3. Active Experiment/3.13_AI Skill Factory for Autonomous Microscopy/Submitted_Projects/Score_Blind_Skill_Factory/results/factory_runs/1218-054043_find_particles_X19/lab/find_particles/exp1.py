"""Experiment 1: run try0 skill on a seed in debug mode, compare detections with the true particle list."""
import sys, json, math, importlib.util, pickle
import numpy as np
from factory.twin import twin, bench

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 172
LAB = "results/factory_runs/1218-054043_find_particles_X19/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk0", "results/factory_runs/1218-054043_find_particles_X19/loop1/find_particles/try0/skill.py")
sk0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk0)

sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", SEED)
    print("params", params, "truth", truth)
    res = sk0.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print("n all particles in box", len(ps), "keys", list(ps[0].keys()), ps[0])
    T = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps])
    det = np.array(res["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth (skill frame, nm)
    dx = det[:, 0] + ox; dy = det[:, 1] + oy
    # nearest true particle for each detection (all sizes)
    from scipy.spatial import cKDTree
    tr = cKDTree(T[:, :2])
    d, i = tr.query(np.stack([dx, dy], 1))
    ok = d < 60
    print("detections", len(det), "within 60 nm of a true particle", ok.sum())
    off = np.stack([T[i, 0] - dx, T[i, 1] - dy], 1)
    # binned offsets: in rows of position
    for name, sel in (("all", ok),):
        print(name, "median offset", np.median(off[sel], 0))
    # offset as a function of position (grid 3x3)
    gx = np.digitize(dx - cx, [-1000, 1000]); gy = np.digitize(dy - cy, [-1000, 1000])
    for a in range(3):
        for b in range(3):
            s = ok & (gx == a) & (gy == b)
            if s.sum() > 5:
                print("cell", a, b, "n", s.sum(), "med off", np.round(np.median(off[s], 0), 1), "frac<20nm", np.mean(d[(gx == a) & (gy == b)] < 20).round(2))
    pickle.dump(dict(res={k: v for k, v in res.items() if k != "tiles"}, T=T, ox=ox, oy=oy, cx=cx, cy=cy, det=det), open(LAB + "exp1_%d.pkl" % SEED, "wb"))
    print({k: v for k, v in res.items() if k not in ("positions_nm", "detections", "tiles")})
    print(sk.check(m, "find_particles", params, truth, res))
