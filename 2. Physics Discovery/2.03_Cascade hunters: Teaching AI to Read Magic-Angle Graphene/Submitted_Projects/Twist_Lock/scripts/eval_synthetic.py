import pickle, sys, time, collections
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cascade_hunt.matcher import Matcher, Theory

def near(p, t):
    return abs(p[0]-t[0]) <= 0.021 and abs(p[1]-t[1]) <= 1.0001 and abs(p[2]-t[2]) < 1e-6

items = pickle.load(open(sys.argv[1], "rb"))
step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
strict = (sys.argv[3] == "strict") if len(sys.argv) > 3 else True
out_path = sys.argv[4] if len(sys.argv) > 4 else None
items = items[::step]
th = Theory()
M = Matcher(th, strict_range=strict)
res = collections.defaultdict(lambda: [0, 0, 0])
t0 = time.time()
saved = []
for it in items:
    sc = M.match(it["didv"], it["bias"], it["gate"], it["level"])
    best = max(sc, key=lambda n: sc[n]["score"])
    lab = th.label[best]
    p = (lab["theta"], lab["eps"], lab["w0w1"]); t = (it["theta"], it["eps"], it["w0w1"])
    ex = p == t; nr = near(p, t)
    for key in [(it["level"], it["profile"]), (it["level"], "ALL")]:
        r = res[key]; r[0] += 1; r[1] += ex; r[2] += nr
    saved.append(dict(id=it["id"], level=it["level"], profile=it["profile"], cascade=it["cascade"],
                      scores={n: (v["score"], v["lse"]) for n, v in sc.items()}, best=best,
                      fit=(sc[best]["gate"], sc[best]["shift"]), true_params=it["params"]))
print(f"{len(items)} items, {time.time()-t0:.1f}s, strict={strict}")
for k in sorted(res):
    n, e, nr = res[k]; print(f"{k[0]:7s} {k[1]:14s} n={n:3d} exact={e/n:.2f} near={nr/n:.2f}")
lv = {l: res[(l, "ALL")][2] / res[(l, "ALL")][0] for l in ("easy", "medium", "hard") if (l, "ALL") in res}
if len(lv) == 3: print("overall (argmax)", (lv["easy"] + 2*lv["medium"] + 3*lv["hard"]) / 6)
if out_path: pickle.dump(saved, open(out_path, "wb"))
