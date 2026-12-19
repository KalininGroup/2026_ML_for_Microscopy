import numpy as np, math, collections
from factory.twin import bench
sk = bench()
ms = sk.ms
rows = []
for seed in range(1, 40):
    rng = np.random.default_rng(seed)
    sx, sy = rng.uniform(-2e-6, 2e-6), rng.uniform(-2e-6, 2e-6)
    lo = float(rng.choice([10, 20, 40]))
    asp = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
    rows.append((seed, lo, asp[0]))
print(rows)
sample = ms.build("MgO_Au_ZnO_powder")
tr = sample.truth(-3000, -3000, 3000, 3000)
print(tr.keys())
ps = tr["particles"]
print(len(ps))
for p in ps[:3]:
    print(p)
rods = [p for p in ps if "L" in p["size_nm"]]
print("n rods", len(rods))
for p in rods[:8]:
    s = p["size_nm"]
    print(s, p["equivalent_diameter_nm"], "L/d", s["L"] / s.get("d", 1), "sqrt(L d)", math.sqrt(s["L"] * s["d"]), "sqrt(4Ld/pi)", math.sqrt(4 * s["L"] * s["d"] / math.pi))
kinds = collections.Counter(tuple(sorted(p["size_nm"].keys())) for p in ps)
print(kinds)
print(collections.Counter(p.get("kind", p.get("shape", p.get("material", "?"))) for p in ps))
eq = np.array([p["equivalent_diameter_nm"] for p in ps])
print("eq diam percentiles", np.percentile(eq, [0, 10, 25, 50, 75, 90, 100]))
