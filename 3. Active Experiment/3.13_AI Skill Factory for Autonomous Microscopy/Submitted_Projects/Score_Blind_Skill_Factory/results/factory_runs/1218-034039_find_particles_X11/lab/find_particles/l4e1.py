"""L4 exp 1: run a skill (path in argv[2], default try2) on one seed, save every camera image it takes, the result and the
truth in the skill frame (development only)."""
import json, sys, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 204
path = sys.argv[2] if len(sys.argv) > 2 else "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try2/skill.py"
tag = sys.argv[3] if len(sys.argv) > 3 else "e1"
spec = importlib.util.spec_from_file_location("skrun", path)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
saved = []
orig = S._grab


def grab(m, n, t):
    img, px = orig(m, n, t)
    saved.append((int(n), float(t), img.astype(np.float32), px))
    return img, px


S._grab = grab
sk = bench()
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    before = sk.metrics(m)
    t0 = time.time()
    res = S.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    after = sk.metrics(m)
    print("seed", seed, "ok", ok, det, "seconds %.1f" % dt, "images", len(saved))
    for k, v in res.items():
        if k in ("positions_nm", "selected_d_asp_z", "note"):
            continue
        print("  ", k, v)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3300, cy + oy - 3300, cx + ox + 3300, cy + oy + 3300)
    tr = np.array([[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], sk._aspect(p),
                    {"MgO": 0, "Au": 1, "ZnO": 2}[p["material"]]] for p in ps])
    out = dict(truth=tr, start=np.array([cx, cy]))
    big = [(i, a) for i, a in enumerate(saved) if a[0] >= 1024 and a[1] >= 1.0]
    for j, (i, a) in enumerate(big):
        out["img%d" % j] = a[2]
        out["pxs%d" % j] = np.array([a[3], a[1], a[0]])
    out["n_big"] = np.array([len(big)])
    np.savez(LAB + "l4%s_seed%d.npz" % (tag, seed), **out)
    json.dump(dict(res=res, det=det, params=params), open(LAB + "l4%s_seed%d.json" % (tag, seed), "w"), default=float)
