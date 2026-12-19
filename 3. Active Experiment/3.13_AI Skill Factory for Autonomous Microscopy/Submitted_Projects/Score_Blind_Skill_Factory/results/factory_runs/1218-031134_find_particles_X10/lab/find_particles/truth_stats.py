import numpy as np
from factory.twin import bench
sk = bench()
ps = sk._particles("MgO_Au_ZnO_powder", -3000, -3000, 3000, 3000)
print(len(ps))
print(ps[0])
for p in ps[:6]:
    print(p)
kinds = {}
for p in ps:
    s = p["size_nm"]
    k = tuple(sorted(s.keys()))
    kinds.setdefault(k, []).append(p)
for k, v in kinds.items():
    d = np.array([p["equivalent_diameter_nm"] for p in v])
    a = np.array([sk._aspect(p) for p in v])
    print(k, len(v), "eqd pct", np.percentile(d, [0, 10, 50, 90, 100]).round(1), "aspect pct", np.percentile(a, [0, 10, 50, 90, 100]).round(2))
    print("  other keys", [kk for kk in v[0].keys()])
    for p in v[:3]:
        print("  ", p)
