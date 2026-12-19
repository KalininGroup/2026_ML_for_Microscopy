"""Diagnostic (development only, uses truth): where are the true wanted particles lost in loop4/try1 skill?
Runs the skill on one seed with _detect wrapped so that the survey frame and the pre-cut blob features are saved,
then matches blobs and the final list with the true wanted particles."""
import importlib.util, json, sys, time, math, pickle
import numpy as np
from factory.twin import twin, bench

BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_t1", BASE + "loop4/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._KEEP_FEAT = True
cap = {}
_orig = mod._detect


def wrap(a, px, dmin, dmax, want_rods, asp_sel, hi_sig=None):
    r = _orig(a, px, dmin, dmax, want_rods, asp_sel, hi_sig)
    cap["a"] = a.copy(); cap["px"] = px; cap["inf"] = r[3]
    return r


mod._detect = wrap
seed = int(sys.argv[1])
sk = bench()
from mlm3 import skills as S
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    res = mod.run(m, **params)
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print("seed", seed, params, ok, det)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    allp = S._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print("example particle", allp[0])
    wanted = [p for p in allp if params["size_nm"][0] <= p["equivalent_diameter_nm"] <= params["size_nm"][1]
              and params["aspect"][0] <= S._aspect(p) <= params["aspect"][1]]
    pickle.dump({"a": cap["a"], "px": cap["px"], "inf": cap["inf"], "res": res, "truth": truth, "params": params,
                 "allp": allp, "wanted": wanted}, open(LAB + "l5_%d.pkl" % seed, "wb"))
    print("n all", len(allp), "wanted", len(wanted))
    # materials among wanted
    from collections import Counter
    print(Counter([p.get("material", p.get("kind", "?")) for p in wanted]))
    print("keys", list(allp[0].keys()))
