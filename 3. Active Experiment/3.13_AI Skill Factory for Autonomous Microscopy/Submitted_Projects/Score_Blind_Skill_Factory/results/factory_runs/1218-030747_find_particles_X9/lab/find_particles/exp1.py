"""Experiment 1: run the previous best skill on seeds 28 and 199 (slot 25), save tile images, tile centres and the
true particles (skill frame) for offline analysis."""
import importlib.util
import json
import pickle
import sys

import numpy as np

from factory.twin import twin, bench

LAB = "results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/"
SK = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try1/skill.py"

spec = importlib.util.spec_from_file_location("prev_skill", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [28, 199]
with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        rec = []
        orig = mod._detect

        def wrapped(d, px, lo, hi, asp, stats, _rec=rec, _orig=orig):
            _rec.append((np.array(d, dtype=np.float32), px))
            return _orig(d, px, lo, hi, asp, stats)

        mod._detect = wrapped
        out = mod.run(m, **params)
        mod._detect = orig
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        ps = sk.ms.build("MgO_Au_ZnO_powder").truth(cx + ox - 3300, cy + oy - 3300, cx + ox + 3300, cy + oy + 3300)
        parts = ps.get("particles") or []
        # to skill frame
        for p in parts:
            p["sx"] = p["x_nm"] - ox
            p["sy"] = p["y_nm"] - oy
            p["asp"] = sk._aspect(p)
        res = {"seed": seed, "params": params, "out": out, "ox": ox, "oy": oy, "centre": (cx, cy), "parts": parts,
               "check": sk.check(m, "find_particles", params, truth, out)[1],
               "keys": [k for k in (parts[0].keys() if parts else [])]}
        pickle.dump(res, open(LAB + "exp1_seed%d.pkl" % seed, "wb"))
        np.savez_compressed(LAB + "exp1_tiles_seed%d.npz" % seed, imgs=np.array([r[0] for r in rec]),
                            px=rec[0][1])
        print(seed, out["status"], out["log"]["seconds"], res["check"], len(parts), parts[0] if parts else None)
        print(json.dumps({k: v for k, v in out["log"].items() if k in ("tile_centres_rel_nm", "axis_matrix_A", "stage_gain_matrix")}))
