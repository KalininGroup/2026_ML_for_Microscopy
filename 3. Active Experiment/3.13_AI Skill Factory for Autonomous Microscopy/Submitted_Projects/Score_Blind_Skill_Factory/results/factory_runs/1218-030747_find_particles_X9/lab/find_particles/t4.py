import sys, math, time
import numpy as np
import h, t2

seed = int(sys.argv[1])
R, imgs, px = h.load(seed)
lo, hi = R["params"]["size_nm"]; asp = R["params"]["aspect"]
edge_all = t2.make_edge(T=6.0, se_frac=0.12, lo_f=0.0, hi_f=100.0)
store = {}
t0 = time.time()
for ti in range(len(imgs)):
    d = imgs[ti]
    store[ti] = (h.prev._detect(d, px, lo, hi, asp, {}), edge_all(d, px, lo, hi, asp, {}))
print("detect time", time.time() - t0)
diffs = []
for dk, eg in store.values():
    for (cx, cy, dd, _, _) in dk:
        for (ex, ey, ed, el, _) in eg:
            if math.hypot(cx - ex, cy - ey) * px < 0.35 * dd:
                diffs.append(ed - dd)
print("pairs", len(diffs), "median diff %.1f  IQR %.1f %.1f" % (np.median(diffs), np.percentile(diffs, 25), np.percentile(diffs, 75)))
c_cal = float(np.median(diffs)) if diffs else 0.0


def make_comb(c):
    it = {'i': -1}
    def comb(d, px, lo, hi, asp, stats):
        it['i'] += 1
        dk, eg = store[it['i']]
        out = list(dk)
        for (ex, ey, ed, el, edge) in eg:
            de = ed - c
            if de < lo or de > hi:
                continue
            if any(math.hypot(ex - cx, ey - cy) * px < 0.5 * max(de, dd) + 4.0 for (cx, cy, dd, _, _) in dk):
                continue
            out.append((ex, ey, de, el, edge))
        return out
    return comb


for c in (c_cal, 10.0, 15.0, 20.0, 25.0):
    print("c %.1f" % c, end="  ")
    h.evaluate(seed, make_comb(c))
