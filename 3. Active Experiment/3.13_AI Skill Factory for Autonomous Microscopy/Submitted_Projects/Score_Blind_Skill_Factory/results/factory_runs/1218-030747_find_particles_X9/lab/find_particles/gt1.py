import json, math
import numpy as np
from factory.twin import bench
sk = bench()
ps = sk._particles("MgO_Au_ZnO_powder", 0, 0, 1500, 1500)
print(len(ps))
for p in ps[:6]:
    print(json.dumps(p, default=float))
kinds = {}
for p in ps:
    k = tuple(sorted(p["size_nm"].keys())) if isinstance(p["size_nm"], dict) else "scalar"
    kinds[k] = kinds.get(k, 0) + 1
print(kinds)
print(set(p.get("kind") or p.get("material") or p.get("shape") for p in ps))
ps = sk._particles("MgO_Au_ZnO_powder", -4000, -4000, 4000, 4000)
d = np.array([p["equivalent_diameter_nm"] for p in ps])
asp = np.array([sk._aspect(p) for p in ps])
print(len(ps), np.percentile(d, [0, 10, 25, 50, 75, 90, 100]))
print("aspect>=3:", (asp >= 3).sum(), "aspect<=1.6:", (asp <= 1.6).sum(), "between:", ((asp > 1.6) & (asp < 3)).sum())
for lo in (10, 20, 40):
    for a in ([1, 1.6], [3, 50]):
        n = sum(1 for p, s in zip(ps, asp) if lo <= p["equivalent_diameter_nm"] <= 3 * lo and a[0] <= s <= a[1])
        print(lo, a, n)
# rods: look at relation of equivalent diameter with L and d
for p in [p for p, s in zip(ps, asp) if s >= 3][:6]:
    print(json.dumps(p, default=float))
