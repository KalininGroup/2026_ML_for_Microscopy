"""Run try2 skill on one seed, capture the tile images (sum of frames) + detections + truth. usage: exp61.py seed"""
import sys, importlib.util, json, time
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop3/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_t", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
cap = []
orig_detect = mod._detect
def det_wrap(img, px, lo, hi):
    out = orig_detect(img, px, lo, hi)
    cap.append(img.copy())
    return out
mod._detect = det_wrap
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    out = mod.run(m, debug=True, **params)
    ok, det = sk.check(m, "find_particles", params, truth, out)
    print(seed, params, ok, det)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print(ps[0])
    rows = [[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps]
    cands = out["debug_candidates"]
    keys = ["x", "y", "col", "row", "eq", "d_area", "aspect", "rect", "edge", "area_px", "z", "weak", "d_mf", "centrality"]
    cl = [[float(d[k]) for k in keys] for d in cands]
    json.dump({"truth": rows, "cands": cl, "keys": keys, "params": params, "info": {k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm")},
               "positions": out["positions_nm"], "species": [str(p.get("species", p.get("material", ""))) for p in ps],
               "shape": [str(p.get("shape", "")) for p in ps]}, open(LAB + "exp61_s%d.json" % seed, "w"), default=float)
    np.save(LAB + "exp61_s%d_tiles.npy" % seed, np.array(cap, dtype=np.float32))
    print(len(cap), cap[0].shape, out["px_nm"])
