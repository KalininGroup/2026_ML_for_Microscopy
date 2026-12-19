import importlib.util, math, pickle, sys
import numpy as np
spec = importlib.util.spec_from_file_location("s0", "<repo>/results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try0/skill.py")
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)
data = pickle.load(open("<repo>/results/factory_runs/1218-022252_find_particles_B/lab/find_particles/exp2.pkl", "rb"))
orig = s0._detect

def score(d, k, cf, cc):
    s0._detect = lambda x, px, **kw: orig(x, px, k=k, close_fine=cf, close_coarse=cc)
    tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in d["tiles"]]
    r = s0._analyse(tiles, d["px"], 1024, d["x0y0"][0], d["x0y0"][1], d["params"]["size_nm"], d["params"]["aspect"], False)
    ox, oy = d["off"]
    lo, hi = d["params"]["size_nm"]; a0, a1 = d["params"]["aspect"]
    W = [p for p in d["P"] if lo <= p[2] <= hi and a0 <= p[3] <= a1]
    used = set(); tp = 0
    for x, y in r["positions_nm"]:
        x += ox; y += oy
        for i, p in enumerate(W):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1; break
    n = len(r["positions_nm"])
    pr = tp / max(n, 1); rc = tp / max(len(W), 1)
    return 2 * pr * rc / (pr + rc) if pr + rc else 0, n, tp, len(W)

cfgs = [(3, 4, 9), (2.5, 4, 9), (2.0, 4, 9), (3.5, 4, 9), (3, 3, 9), (3, 5, 9), (2.5, 3, 9)]
for k, cf, cc in [cfgs[int(sys.argv[1])]]:
    res = [score(d, k, cf, cc) for d in data]
    print(k, cf, cc, " | ".join("F1 %.3f n%d tp%d/%d" % r for r in res), flush=True)
