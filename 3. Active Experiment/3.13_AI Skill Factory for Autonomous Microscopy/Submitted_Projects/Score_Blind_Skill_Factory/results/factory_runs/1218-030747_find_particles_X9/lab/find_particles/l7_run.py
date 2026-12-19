"""Run a skill on given seeds, dump every returned detection with its features and a truth label (analysis only).
usage: l6_run.py <skill.py> <out.pkl> seed [seed ...]"""
import importlib.util, json, math, pickle, sys, time
import numpy as np
from factory.twin import twin, bench

sk = bench()
SKILL = sys.argv[1]
OUT = sys.argv[2]
seeds = [int(s) for s in sys.argv[3:]]
src = open(SKILL).read()
# instrumentation (analysis copy only): carry zmin / Lm / w through the detections
src = src.replace("import numpy as np\n", "import numpy as np\n\n\nclass TT(tuple):\n    pass\n\n", 1)
src = src.replace("            out.append((cx, cy, deq, ae, edge))\n",
                  "            _t = TT((cx, cy, deq, ae, edge)); _t.ex = dict(zmin=zmin, el=el, Lm=Lm, w=(A / max(Lm, 1e-6)), area=p.area, fw=fw, fl=fl, dh=dh); out.append(_t)\n", 1)
src = src.replace("            for (cx, cy, deq, ae, edge) in found:\n",
                  "            for _f in found:\n                cx, cy, deq, ae, edge = _f\n", 1)
src = src.replace("                dets.append((P[0], P[1], deq, ae, edge))\n",
                  "                _d = TT((P[0], P[1], deq, ae, edge)); _d.ex = dict(getattr(_f, 'ex', {})); dets.append(_d)\n", 1)
src = src.replace("        for (x, y, deq, ae, edge) in dets:\n", "        for _dd in dets:\n            x, y, deq, ae, edge = _dd\n", 1)
src = src.replace("            keep.append((x, y, deq, ae, edge))\n", "            keep.append(_dd)\n", 1)
src = src.replace("        result[\"positions_nm\"] = [[float(k_[0]), float(k_[1])] for k_ in keep]\n",
                  "        result[\"positions_nm\"] = [[float(k_[0]), float(k_[1])] for k_ in keep]\n        result[\"dbg\"] = [[float(k_[0]), float(k_[1]), float(k_[2]), float(k_[3]), getattr(k_, 'ex', {})] for k_ in keep]\n", 1)
mod = type(sys)("skill_dump")
exec(compile(src, "skill_dump", "exec"), mod.__dict__)

res = {}
with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, params, "ok", ok, "%.1fs" % dt, det, flush=True)
        ox, oy = truth["offset_nm"]
        cx, cy = truth["centre_nm"]
        cx, cy = cx + ox, cy + oy
        allp = sk._particles("MgO_Au_ZnO_powder", cx - 3300, cy - 3300, cx + 3300, cy + 3300)
        lo, hi = params["size_nm"]
        a0, a1 = params["aspect"]

        def wanted(p):
            return lo <= p["equivalent_diameter_nm"] <= hi and a0 <= sk._aspect(p) <= a1
        rows = []
        for (x, y, deq, ae, ex) in out.get("dbg", []):
            X, Y = x + ox, y + oy
            tp = None
            nearest = None
            bd = 1e9
            for p in allp:
                dd = math.hypot(p["x_nm"] - X, p["y_nm"] - Y)
                if dd <= 0.5 * p["equivalent_diameter_nm"] + 5 and wanted(p):
                    tp = p
                if dd < bd:
                    bd, nearest = dd, p
            row = dict(x=x, y=y, deq=deq, ae=ae, ex=ex, tp=tp is not None, dnear=bd)
            q = tp if tp is not None else nearest
            if q is not None:
                row.update(shape=q["shape"], tdeq=q["equivalent_diameter_nm"], tasp=sk._aspect(q), tsize=q["size_nm"])
            rows.append(row)
        res[seed] = dict(rows=rows, params=params, check=det, log=out.get("log"), n_all=len(allp),
                         wanted=[(p["x_nm"] - ox, p["y_nm"] - oy, p["shape"], p["equivalent_diameter_nm"], sk._aspect(p)) for p in allp if wanted(p)])
        pickle.dump(res, open(OUT, "wb"))
        print("  status", out.get("status"), flush=True)
