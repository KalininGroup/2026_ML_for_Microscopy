import json, math, collections
import numpy as np
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
d = json.load(open(LAB + "exp1.json"))
o = d["432"]; det = o["det"]; truth = o["truth"]; params = o["params"]
print(params, len(det), len(truth))
lo, hi = params["size_nm"]; alo, ahi = params["aspect"]
# detections: x, y, eqd, a, de, dA, L, W, dark
def asp(s):
    return s["L"] / s["d"] if "L" in s else 1.0
wanted = [(x, y, D, s, mat) for (x, y, D, s, mat) in truth if lo <= D <= hi and alo <= asp(s) <= ahi]
print("wanted", len(wanted))
print("wanted D/d/L/aspect:")
for (x, y, D, s, mat) in sorted(wanted, key=lambda r: r[2]):
    near = [(math.hypot(x - dd[0], y - dd[1]), dd) for dd in det if math.hypot(x - dd[0], y - dd[1]) <= 0.5 * D + 5]
    near.sort(key=lambda t: t[0])
    if near:
        dd = near[0][1]
        print("D %5.1f d %5.1f L %6.1f a %5.1f %s | n=%d  eqd %5.1f asp %5.2f dA %5.1f L %6.1f W %5.1f dark %5.2f" % (D, s["d"], s["L"], asp(s), mat, len(near), dd[2], dd[3], dd[5], dd[6], dd[7], dd[8]))
    else:
        print("D %5.1f d %5.1f L %6.1f a %5.1f %s | NO DETECTION" % (D, s["d"], s["L"], asp(s), mat))
# population: rods with D between 25 and 40, aspect>=3 (below the class)
pop = collections.Counter()
for (x, y, D, s, mat) in truth:
    kind = "rod" if "L" in s else ("cube" if "a" in s else "sph")
    pop[(kind, mat)] += 1
print(pop)
rods = [(D, s) for (x, y, D, s, mat) in truth if "L" in s]
print("rods total", len(rods))
Ds = np.array([r[0] for r in rods]); As = np.array([asp(r[1]) for r in rods])
print("rod D hist", np.histogram(Ds, bins=[0, 10, 20, 30, 40, 60, 80, 120, 400])[0])
print("rods aspect>=3 D hist", np.histogram(Ds[As >= 3], bins=[0, 10, 20, 30, 40, 60, 80, 120, 400])[0])
print("rods aspect<3", (As < 3).sum(), " aspect 2.5-3.2:", ((As > 2.5) & (As < 3.2)).sum())
# classification of the false positives: returned objects (in class) and what's nearest
ret = [dd for dd in det if lo <= dd[2] <= hi and alo <= dd[3] <= ahi and dd[6] <= 600]
print("returned", len(ret))
cnt = collections.Counter()
for dd in ret:
    best = None
    for (x, y, D, s, mat) in truth:
        dist = math.hypot(x - dd[0], y - dd[1])
        if dist <= 0.5 * D + 5 and (best is None or dist < best[0]):
            best = (dist, D, s, mat)
    if best is None:
        # any truth within 150 nm ?
        far = [math.hypot(x - dd[0], y - dd[1]) for (x, y, D, s, mat) in truth]
        cnt["no truth within tol (min dist %s)" % ("<100" if min(far) < 100 else ("<200" if min(far) < 200 else ">=200"))] += 1
    else:
        kind = "rod" if "L" in best[2] else ("cube" if "a" in best[2] else "sph")
        ok = lo <= best[1] <= hi and alo <= asp(best[2]) <= ahi
        cnt[(kind, "wanted" if ok else "not wanted: D %s a %s" % ("<lo" if best[1] < lo else ("ok" if best[1] <= hi else ">hi"), "<alo" if asp(best[2]) < alo else "ok"))] += 1
for k, v in sorted(cnt.items(), key=lambda t: -t[1]): print(v, k)
