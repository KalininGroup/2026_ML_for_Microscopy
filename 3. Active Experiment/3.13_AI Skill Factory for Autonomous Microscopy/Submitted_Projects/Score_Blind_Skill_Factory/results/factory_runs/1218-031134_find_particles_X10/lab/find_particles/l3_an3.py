import importlib.util, pickle, sys, math, itertools
import numpy as np

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop3/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l3_det%d.pkl" % seed, "rb"))
rows, T, E, A, want, pix = D["rows"], D["T"], D["E"], D["A"], D["want"], D["pix"]
lo, hi, amin, amax = D["lo"], D["hi"], D["amin"], D["amax"]
for o in rows:
    o["eqd"], o["asp"] = mod._size(o, pix, o["s_px"])
rows_sorted = sorted(rows, key=lambda o: -o["edge"])
W = np.where(want)[0]


def f1_of(sel):
    used, tp = set(), 0
    for p in sel:
        for i in W:
            if i not in used and math.hypot(T[i][0] - p[0], T[i][1] - p[1]) <= 0.5 * E[i] + 5:
                used.add(i); tp += 1
                break
    n = len(sel)
    prec = tp / n if n else 0.0
    rec = tp / len(W)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec, n


def run(depth_min, lo_f, hi_f, amin_f, amax_f, merge_f=0.5):
    kept = []
    for o in rows_sorted:
        if o["edge"] <= 1 or o["depth"] < depth_min:
            continue
        dup = False
        for kk in kept:
            r = max(6.0, merge_f * min(o["eqd"], kk["eqd"]))
            if abs(o["pos"][0] - kk["pos"][0]) < r and abs(o["pos"][1] - kk["pos"][1]) < r and \
                    math.hypot(*(o["pos"] - kk["pos"])) < r:
                dup = True
                break
        if not dup:
            kept.append(o)
    sel = [o["pos"] for o in kept if abs(o["pos"][0]) <= 3000 and abs(o["pos"][1]) <= 3000
           and lo_f * lo <= o["eqd"] <= hi_f * hi and amin_f * amin <= o["asp"] <= amax_f * amax]
    return f1_of(sel)


print("seed", seed, "lo hi", lo, hi, "aspect", amin, amax)
res = []
for dm in ([5.5, 6.5, 8, 10, 12] if amax > 2.1 else [4.5, 6, 8, 10, 12, 15]):
    for lo_f in (0.7, 0.85, 1.0):
        for hi_f in (1.1, 1.4):
            for am in ((0.7, 1.3), (1.0, 1.0)):
                r = run(dm, lo_f, hi_f, am[0], am[1])
                res.append(((dm, lo_f, hi_f, am), r))
res.sort(key=lambda t: -t[1][0])
for k, r in res[:14]:
    print("depth>=%.1f lo_f %.2f hi_f %.1f asp_f %s -> f1 %.3f prec %.3f rec %.3f n %d" % (k + r))
print("baseline-like:", [(k, r) for k, r in res if k[0] == (5.51 if amax > 2.1 else 4.5) and k[1] == 0.85][:2])
