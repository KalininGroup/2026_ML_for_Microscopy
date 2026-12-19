import json, math, sys, importlib.util
import numpy as np
spec = importlib.util.spec_from_file_location("skl", "results/factory_runs/1218-022252_find_particles_B/loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = json.load(open("results/factory_runs/1218-022252_find_particles_B/lab/find_particles/d325.json"))
size, asp = [40, 120], [3, 50]
ps = [t for t in D["truth"] if size[0] <= t[2] <= size[1] and asp[0] <= t[3] <= asp[1]]
print("wanted truth D/L:", sorted(round(t[2]) for t in ps))
M, U = [], []
for d in D["det"]:
    ca = mod._classify(d[5], d[6], d[7], d[8])
    if ca is None: continue
    e, a = ca
    if not (size[0] <= e <= size[1] and a >= 3): continue
    hit = any(math.hypot(p[0] - d[0], p[1] - d[1]) <= 0.5 * p[2] + 5 for p in ps)
    (M if hit else U).append((e, a, d[6], d[7], d[5], d[8], d[4]))
for nm, L in (("matched", M), ("unmatched", U)):
    A = np.array(L)
    print(nm, len(A))
    for c, n in enumerate(["eqd", "asp", "L", "W", "dA", "dark", "edge"]):
        print("  ", n, np.percentile(A[:, c], [10, 25, 50, 75, 90]).round(1))
print("unmatched sorted by W:", sorted(round(u[3]) for u in U))
print("matched sorted by W:", sorted(round(u[3]) for u in M))
print("unmatched dark:", sorted(round(u[5],1) for u in U))
print("matched dark:", sorted(round(u[5],1) for u in M))
