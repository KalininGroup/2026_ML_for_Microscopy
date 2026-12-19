import json, math, sys, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("skl", "results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
base = dict(mod.RULE)

def score(D, size, asp, rule, lo_s, hi_s, a_lo_s):
    ps = [t for t in D["truth"] if size[0] <= t[2] <= size[1] and asp[0] <= t[3] <= asp[1]]
    pos = []
    for d in D["det"]:
        ca = mod._classify(d[5], d[6], d[7], d[8], rule=rule)
        if ca is None: continue
        e, a = ca
        if size[0] * lo_s <= e <= size[1] * hi_s and asp[0] * (a_lo_s if asp[0] > 1.5 else 1) <= a <= asp[1] * (1.0 if asp[0] > 1.5 else 1.0):
            pos.append(d[:2])
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1; break
    P = tp / len(pos) if pos else 0; R = tp / len(ps) if ps else 1
    return (2 * P * R / (P + R) if P + R else 0), len(ps), len(pos), tp

seeds = [int(s) for s in sys.argv[1:]]
Ds = {s: json.load(open("results/factory_runs/1218-022252_find_particles_B/lab/find_particles/d%d.json" % s)) for s in seeds}
queries = [([10, 30], [3, 50]), ([20, 60], [3, 50]), ([40, 120], [3, 50]), ([10, 30], [1, 1.6]), ([20, 60], [1, 1.6]), ([40, 120], [1, 1.6])]
variants = {
    "base": (base, 1, 1, 1),
    "frod1.0": (dict(base, f_rodk=1.0), 1, 1, 1),
    "frod.95": (dict(base, f_rodk=0.95), 1, 1, 1),
    "frod.95 lo.88": (dict(base, f_rodk=0.95), 0.88, 1.1, 1),
    "base lo.88 hi1.1": (base, 0.88, 1.1, 1),
    "frod.95 lo.88 a.8": (dict(base, f_rodk=0.95), 0.88, 1.1, 0.8),
    "rodasp2.0": (dict(base, rod_asp=2.0, f_rodk=0.95), 0.88, 1.1, 1),
    "rodasp2.4": (dict(base, rod_asp=2.4, f_rodk=0.95), 0.88, 1.1, 1),
    "fr.95 lo.88 hi1.0": (dict(base, f_rodk=0.95), 0.88, 1.0, 1),
}
for name, (r, lo, hi, al) in variants.items():
    line = []
    for s in seeds:
        for q in queries:
            f, nt, nf, tp = score(Ds[s], q[0], q[1], r, lo, hi, al)
            line.append("%.2f(%d/%d/%d)" % (f, nt, nf, tp))
        line.append("|")
    print(name, " ".join(line))
