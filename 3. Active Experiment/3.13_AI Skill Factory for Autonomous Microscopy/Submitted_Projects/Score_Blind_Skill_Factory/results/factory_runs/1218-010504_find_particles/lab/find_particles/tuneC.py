import pickle, itertools, math
import numpy as np
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
data = {s: pickle.load(open(LAB + "outC_%d.pkl" % s, "rb")) for s in (126, 282, 7)}


def f1(d, dlo_f, dhi_f, alo_f, ahi_f, edge_min=0):
    lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]
    c = d["out"]["candidates"]
    T, TD = d["truth_wanted"], d["truth_D"]
    sel = [v for v in c if lo / dlo_f <= v[2] <= hi * dhi_f and a_lo / alo_f <= v[3] <= a_hi * ahi_f]
    used, tp = set(), 0
    for v in sel:
        for i in range(len(T)):
            if i not in used and math.hypot(T[i][0] - v[0], T[i][1] - v[1]) <= 0.5 * TD[i] + 5:
                used.add(i); tp += 1; break
    p = tp / len(sel) if sel else 0.0
    r = tp / len(T) if len(T) else 1.0
    return (2 * p * r / (p + r) if p + r else 0.0), len(sel), tp, p, r


for s, d in data.items():
    print("seed", s, d["params"], "baseline", [round(x, 3) for x in f1(d, 1, 1, 1.3, 1 / 1.25 if False else 1.25)])
    best = []
    for dlo_f, dhi_f, alo_f, ahi_f in itertools.product((1.0, 1.2, 1.4, 1.6, 2.0), (1.0, 1.3, 1.6), (1.0, 1.3, 1.6, 2.0), (1.25, 1.6)):
        best.append((f1(d, dlo_f, dhi_f, alo_f, ahi_f), (dlo_f, dhi_f, alo_f, ahi_f)))
    best.sort(key=lambda b: -b[0][0])
    for b in best[:5]:
        print("   ", [round(x, 3) for x in b[0]], b[1])
# common choice
for params in ((1.4, 1.3, 1.6, 1.25), (1.5, 1.3, 1.8, 1.25), (1.3, 1.3, 1.6, 1.25), (1.4, 1.5, 1.8, 1.5)):
    print(params, [round(f1(d, *params)[0], 3) for d in data.values()], [f1(d, *params)[1:3] for d in data.values()])
# distribution of est D / asp for true wanted nearest candidates in seed 7 (cubes) to see systematic bias
