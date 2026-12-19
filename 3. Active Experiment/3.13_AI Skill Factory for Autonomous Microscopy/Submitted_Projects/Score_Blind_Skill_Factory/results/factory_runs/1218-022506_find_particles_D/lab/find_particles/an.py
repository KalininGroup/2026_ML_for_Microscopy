import pickle, numpy as np
rows = pickle.load(open("results/factory_runs/1218-022506_find_particles_D/lab/find_particles/rows.pkl", "rb"))
# seed, mat, shape, eqd, asp, d, L, ok, dist, dA, Lm, Wm, dark
import collections
g = collections.defaultdict(list)
for r in rows:
    g[(r[1], r[2])].append(r)
for k, v in g.items():
    big = [r for r in v if r[3] >= 15]
    print(k, "n", len(v), "n>=15nm", len(big), "detected", sum(r[7] for r in big))
print("--- cubes/spheres eqd>=25: true eqd vs dA, Lm, Wm, dark")
for k, v in g.items():
    if k[1] == "rod" or k[0] == "ZnO":
        continue
    vv = [r for r in v if r[7] and r[3] >= 25]
    if len(vv) < 3: continue
    a = np.array([[r[3], r[9], r[10], r[11], r[12]] for r in vv])
    print(k, len(vv), "ratio dA/eqd mean %.2f sd %.2f" % ((a[:, 1] / a[:, 0]).mean(), (a[:, 1] / a[:, 0]).std()), "dark", a[:, 4].mean())
print("--- ZnO rods detected: true d, L, eqd, asp vs Wm, Lm, dA")
for r in sorted([r for r in rows if r[1] == "ZnO" and r[7]], key=lambda r: r[3])[::6]:
    print("eqd %.0f asp %.1f d %.0f L %.0f | dA %.0f Lm %.0f Wm %.0f dark %.1f" % (r[3], r[4], r[5], r[6], r[9], r[10], r[11], r[12]))
print("rods total >=35 eqd", sum(1 for r in rows if r[1] == "ZnO" and r[3] >= 35), "detected", sum(1 for r in rows if r[1] == "ZnO" and r[3] >= 35 and r[7]))
print("--- ZnO regression: Wm vs d, Lm vs L")
z = np.array([[r[5], r[6], r[10], r[11], r[9]] for r in rows if r[1] == "ZnO" and r[7] and r[6] > 40])
print(len(z), np.polyfit(z[:, 0], z[:, 3], 1), np.polyfit(z[:, 1], z[:, 2], 1))
print("--- MgO/Au miss list (eqd>=30 not detected)")
for r in rows:
    if r[1] != "ZnO" and r[3] >= 30 and not r[7]:
        print(r[:5], "dist %.0f" % r[8])
