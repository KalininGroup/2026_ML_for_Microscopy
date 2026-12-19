import numpy as np, collections
from factory.twin import bench
sk = bench()
ps = sk._particles("MgO_Au_ZnO_powder", -3000, -3000, 3000, 3000)
print(len(ps)); print(ps[0]); print(ps[1])
kinds = collections.Counter((p.get("kind") or p.get("shape") or p.get("type") or "?") for p in ps)
print(kinds)
ed = np.array([p["equivalent_diameter_nm"] for p in ps])
asp = np.array([sk._aspect(p) for p in ps])
print("eqd percentiles", np.percentile(ed, [0, 10, 25, 50, 75, 90, 100]))
for lo in (10, 20, 40):
    for a in ([1, 1.6], [3, 50]):
        n = sum(1 for e, s in zip(ed, asp) if lo <= e <= 3 * lo and a[0] <= s <= a[1])
        print(lo, a, n)
nd = [p for p in ps if "L" in p["size_nm"]][:5]
for p in nd: print(p)
print("needles", sum(1 for p in ps if "L" in p["size_nm"]))
print("needle aspects", np.percentile([sk._aspect(p) for p in ps if "L" in p["size_nm"]], [0, 25, 50, 75, 100]))
print("needle eqd", np.percentile([p["equivalent_diameter_nm"] for p in ps if "L" in p["size_nm"]], [0, 25, 50, 75, 100]))
