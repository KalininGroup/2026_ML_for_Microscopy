"""Exp 1: compare debug detections of the try0 skill with ground truth on one seed (development only)."""
import sys, math, json, importlib.util
import numpy as np
from factory.twin import twin, bench

seed = int(sys.argv[1])
skill_path = sys.argv[2]
out = sys.argv[3]
sk = bench()
spec = importlib.util.spec_from_file_location("skill_under_test", skill_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

with twin(slot=29) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params)
    res = mod.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx += ox; cy += oy
    allp = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print("example particle", allp[0])
    lo, hi = params["size_nm"]; a0, a1 = params["aspect"]
    ps = [p for p in allp if lo <= p["equivalent_diameter_nm"] <= hi and a0 <= sk._aspect(p) <= a1]
    dets = res.get("detections", [])
    print("n wanted", len(ps), "n detections", len(dets), "returned", len(res["positions_nm"]))
    rows = []
    for p in allp:
        D = p["equivalent_diameter_nm"]
        best = None
        for d in dets:
            dist = math.hypot(p["x_nm"] - (d[0] + ox), p["y_nm"] - (d[1] + oy))
            if dist <= 0.5 * D + 5 and (best is None or dist < best[0]):
                best = (dist, d)
        wanted = lo <= D <= hi and a0 <= sk._aspect(p) <= a1
        kind = p.get("kind") or p.get("shape") or p.get("type")
        rows.append(dict(D=D, asp=sk._aspect(p), kind=str(kind), wanted=wanted,
                         det=None if best is None else dict(eqd=best[1][2], a=best[1][3], l=best[1][6], w=best[1][7], fill=best[1][8], depth=best[1][9], dist=best[0])))
    json.dump(rows, open(out, "w"), default=lambda o: bool(o) if isinstance(o, (np.bool_, bool)) else float(o))
    print(json.dumps(res["n_kinds"]), "f1", None)
    print(sk.check(m, "find_particles", params, truth, res))
