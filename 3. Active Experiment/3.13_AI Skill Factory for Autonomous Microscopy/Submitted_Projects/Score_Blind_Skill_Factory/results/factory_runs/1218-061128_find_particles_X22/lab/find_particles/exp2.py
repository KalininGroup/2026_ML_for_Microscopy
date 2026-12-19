"""exp2: run try0 on seeds, capture the registered tiles + geometry + ground truth, pickle for offline estimator tests."""
import importlib.util
import pickle
import sys

from factory.twin import twin, bench

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
SK = BASE + "loop1/find_particles/try0/skill.py"
OUT = BASE + "lab/find_particles/"
seeds = [int(s) for s in sys.argv[1:]] or [357, 481, 482]

spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
orig = mod._analyse
cap = {}


def wrapper(tiles, geo, px, n, x0, y0, size_nm, aspect, cov, debug=False):
    cap["args"] = dict(tiles=[dict(ij=t["ij"], cmd=t["cmd"], x=t["x"].astype("float32")) for t in tiles],
                       geo={k: geo[k] for k in ("off", "linked", "axes", "n_pairs", "n_drop", "resid_px")},
                       nl=len(geo["eqs"]), px=px, n=n, x0=x0, y0=y0, size_nm=size_nm, aspect=aspect, cov=cov)
    return orig(tiles, geo, px, n, x0, y0, size_nm, aspect, cov, debug)


mod._analyse = wrapper
sk = bench()
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, debug=False, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
        keep = [dict(x=p["x_nm"], y=p["y_nm"], D=float(p["equivalent_diameter_nm"]), A=float(sk._aspect(p)),
                     shape=p["shape"], size=p["size_nm"]) for p in allp]
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, det)
        cap["truth"] = keep
        cap["offset"] = (ox, oy)
        cap["params"] = params
        cap["check"] = det
        pickle.dump(cap, open(OUT + "cap_%d.pkl" % seed, "wb"))
        sys.stdout.flush()
