import sys, math, time
import numpy as np
import h

seed = int(sys.argv[1])
R, imgs, px = h.load(seed)
lo, hi = R["params"]["size_nm"]; asp = R["params"]["aspect"]
store = {}
for ti in range(len(imgs)):
    store[ti] = h.prev._detect(imgs[ti], px, lo, hi, asp, {})


def make(f):
    it = {"i": -1}

    def comb(d, px_, lo_, hi_, asp_, stats):
        it["i"] += 1
        return [t for t in store[it["i"]] if t[2] >= f * lo]
    return comb


allq = [t[2] for v in store.values() for t in v]
print("deq quantiles of raw detections", np.percentile(allq, [10, 25, 50, 75, 90]))
for f in (1.0, 1.05, 1.1, 1.15, 1.2, 1.3):
    print("f", f, end="  ")
    h.evaluate(seed, make(f))
