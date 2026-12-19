"""Loop5 try2: run a skill on one seed, capture raw tile images + per-tile detections (tile index, pixel and frame
position) + truth (ground truth only for analysis). usage: exp110.py seed [skill_path]"""
import sys, importlib.util, json
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = sys.argv[2] if len(sys.argv) > 2 else "results/factory_runs/1218-025215_find_particles_X7/loop5/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_t", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1])
cap = []
alld = []
orig_detect = mod._detect
def det_wrap(img, px, lo, hi, round_task=False):
    out = orig_detect(img, px, lo, hi, round_task)
    k = len(cap)
    cap.append(img.copy())
    for d in out[0]:
        d["tile"] = k
        alld.append(d)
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
    rows = [[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"], sk._aspect(p)] for p in ps]
    lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
    wanted = [bool(lo <= r[2] <= hi and alo <= r[3] <= ahi) for r in rows]
    keys = ["x", "y", "col", "row", "eq", "aspect", "edge", "area_px", "z", "weak", "centrality", "tile", "d_mf"]
    cl = [[float(d.get(k, -1)) for k in keys] for d in alld if "x" in d]
    json.dump({"truth": rows, "wanted": wanted, "dets": cl, "keys": keys, "params": params,
               "px": out["px_nm"], "p0": [float(v) for v in out.get("p0", [0, 0])],
               "info": {k: v for k, v in out.items() if k not in ("debug_candidates", "positions_nm")},
               "positions": out["positions_nm"]}, open(LAB + "exp110_s%d.json" % seed, "w"), default=float)
    np.save(LAB + "exp110_s%d_tiles.npy" % seed, np.array(cap, dtype=np.float32))
    print(len(cap), cap[0].shape, out["px_nm"], len(out["positions_nm"]))
