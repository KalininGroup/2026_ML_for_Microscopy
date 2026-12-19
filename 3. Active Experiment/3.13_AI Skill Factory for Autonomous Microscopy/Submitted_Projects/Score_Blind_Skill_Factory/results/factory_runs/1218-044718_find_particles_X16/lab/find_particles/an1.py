import json, sys
import numpy as np
from collections import Counter

rows = json.load(open(sys.argv[1]))
W = [r for r in rows if r["wanted"]]
print("wanted", len(W), Counter(r["kind"] for r in W))
print("all kinds", Counter(r["kind"] for r in rows))
bins = [10, 20, 25, 30, 35, 40, 50, 60, 80, 120, 1e9]
for kind in sorted(set(r["kind"] for r in W)):
    for a, b in zip(bins[:-1], bins[1:]):
        s = [r for r in W if r["kind"] == kind and a <= r["D"] < b]
        if not s:
            continue
        det = [r for r in s if r["det"]]
        me = np.round(np.median([r["det"]["eqd"] / r["D"] for r in det]), 2) if det else None
        ma = np.round(np.median([r["det"]["a"] for r in det]), 2) if det else None
        print(kind, a, b, "n", len(s), "det", len(det), "median eqd/D", me, "median aspect", ma)
