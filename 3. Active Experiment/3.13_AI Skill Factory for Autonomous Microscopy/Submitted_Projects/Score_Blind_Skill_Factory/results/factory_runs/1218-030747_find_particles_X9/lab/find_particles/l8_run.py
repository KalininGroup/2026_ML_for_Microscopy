"""Run the loop5/try1 skill (analysis copy) on seeds, store tiles + tile centres + A + truth (analysis only).
usage: l8_run.py <skill.py> <out_prefix> seed [seed ...]   (slot 25)."""
import math, pickle, sys, time
import numpy as np
from factory.twin import twin, bench

SKILL = sys.argv[1]
PREFIX = sys.argv[2]
seeds = [int(s) for s in sys.argv[3:]]
sk = bench()
src = open(SKILL).read()
a = "        dets = []\n        per_tile = []\n"
assert a in src
src = src.replace(a, "        _DUMP.update(tiles=[dict(img=t['img'].astype(np.float32), px=t['px'], centre=np.array(t['centre'])) for t in tiles], A=A, kv=kv, uf_nm=uf_nm, x0=x0, y0=y0)\n" + a, 1)
mod = type(sys)("skill_dump")
mod.__dict__["_DUMP"] = {}
exec(compile(src, "skill_dump", "exec"), mod.__dict__)

with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in seeds:
        mod._DUMP.clear()
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, det, flush=True)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3600, cy - 3600, cx + 3600, cy + 3600)
        P = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, d=p["equivalent_diameter_nm"], asp=sk._aspect(p), shape=p["shape"],
                  size=p["size_nm"]) for p in allp]
        pickle.dump({"params": params, "out": out, "P": P, "det": det, "dump": dict(mod._DUMP), "ok": ok, "sec": dt},
                    open("%s_s%d.pkl" % (PREFIX, seed), "wb"))
        print("  status", out.get("status"), {k: v for k, v in out["log"].items() if k in ("edge_detector", "n_found", "n_raw_detections", "n_edge_added", "median_deq_nm", "tiles")}, flush=True)
