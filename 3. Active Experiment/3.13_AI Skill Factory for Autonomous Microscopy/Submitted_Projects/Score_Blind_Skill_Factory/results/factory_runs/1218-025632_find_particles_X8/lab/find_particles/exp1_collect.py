"""Experiment 1: run the previous best skill on a few seeds, keep the survey frame, the skill's result and the true
particles (all classes) of the region, for offline analysis (no twin needed afterwards)."""
import importlib.util
import json
import pickle
import sys
import numpy as np
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop3/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("prev", SK)
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)

seeds = [int(s) for s in sys.argv[1:]] or [126, 280, 313]
sk = bench()
orig = prev._grab
store = []


def grab(m, n, exp):
    a, px = orig(m, n, exp)
    store.append((a.copy(), px, exp))
    return a, px


prev._grab = grab
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed in seeds:
        store.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        res = prev.run(m, **params)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
        # the survey frame is the first frame with the largest size
        N = max(t[0].shape[0] for t in store)
        surv = [t for t in store if t[0].shape[0] == N][0]
        pickle.dump({"seed": seed, "params": params, "truth": truth, "res": res, "particles": allp,
                     "survey": surv[0], "px": surv[1], "exp": surv[2], "centre": (cx, cy), "offset": (ox, oy)},
                    open(LAB + "exp1_seed%d.pkl" % seed, "wb"))
        print(seed, params, "n particles", len(allp), "keys", list(allp[0].keys()) if allp else None, flush=True)
        print(allp[0] if allp else None, flush=True)
        print("res ok", res.get("ok"), "n", len(res.get("positions_nm", [])), res.get("notes"), flush=True)
