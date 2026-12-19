"""Baseline: climb the band sharpness of focus.py one lattice step at a time, every image counted, 50 at most."""
import itertools, sys
import numpy as np
from focus import reduce
VOL = [f"vol_{k:02d}" for k in range(1, 41)]
AX = [tuple(int(s * (a == b)) for b in range(3)) for a in range(3) for s in (1, -1)]
DIAG = [d for d in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, d)) == 2]


def run(F, h, s, check):
    seen = {}
    def f(p):
        if p not in seen:
            if len(seen) >= 49: raise StopIteration
            if max(map(abs, p)) > h + 2: return -9
            seen[p] = F[tuple(a + h + 2 for a in p)]
        return seen[p]
    best, last = s, None
    try:
        f(s)
        while True:
            for d in ([last] if last else []) + [a for a in AX if a != last] + (DIAG if check else []):
                q = tuple(a + b for a, b in zip(best, d))
                if f(q) > f(best): best, last = q, d; break
            else: break
    except StopIteration: pass
    return best == (0, 0, 0), len(seen) + 1, sum(map(abs, best)) <= 1


if __name__ == "__main__":
    for check in (0, 1):
        R = []
        for v in VOL:
            z = np.load(f"../../outputs/3.25/tables/{v}.npz"); h = int(z["half"][0]); F = reduce(z["P"])[2]
            for s in itertools.product(range(-h, h + 1), repeat=3): R.append((v, *run(F, h, s, check)))
        a = np.array([r[1:] for r in R], float); print("diagonals checked" if check else "axes only", "exact %.3f images %.2f within1 %.3f" % tuple(a.mean(0)))
