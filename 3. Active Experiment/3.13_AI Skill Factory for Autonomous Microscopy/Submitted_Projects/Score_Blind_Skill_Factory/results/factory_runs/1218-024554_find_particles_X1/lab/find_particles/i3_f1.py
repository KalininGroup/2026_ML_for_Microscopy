"""i3: offline F1 on tile 0 for the dark-bar rod path with window variants."""
import sys, math
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles")
from i1_rods import load, bars, n


def f1_of(sel, T, size, asp, pxn):
    ps = [p for p in T if size[0] <= p["eqd"] <= size[1] and asp[0] <= p["asp"] <= asp[1] and 10 < p["pix"][0] < n - 10 and 10 < p["pix"][1] < n - 10]
    used = set(); tp = 0
    for r, c in sel:
        for i, p in enumerate(ps):
            if i in used:
                continue
            if math.hypot(p["pix"][0] - r, p["pix"][1] - c) * pxn <= 0.5 * p["eqd"] + 5:
                used.add(i); tp += 1; break
    P = tp / len(sel) if sel else 0.0; Rr = tp / len(ps) if ps else 1.0
    f1 = 2 * P * Rr / (P + Rr) if P + Rr else 0.0
    return len(ps), len(sel), tp, f1


for seed in [int(a) for a in sys.argv[1:]]:
    D, T, pxn = load(seed)
    x = D["preps"][0].astype(float)
    size = D["params"]["size_nm"]; asp = D["params"]["aspect"]
    for k, minpx in ((4.0, 8), (3.0, 8), (3.0, 12), (4.0, 12)):
        B = bars(x, pxn, k=k, minpx=minpx)
        for fac in (0.866, 0.80, 0.843):
            for tolr in (0.0, 0.08, 0.15):
                sel = []
                for res, dep in B:
                    r0, c0, L, W, npx = res[0.15]
                    if min(r0, c0, n - 1 - r0, n - 1 - c0) < 10:
                        continue
                    if L / max(W, 1e-6) < 2.0:
                        continue
                    d = max(W / fac, 1e-6); Ll = max(L, d)
                    eq = (1.5 * d * d * Ll) ** (1 / 3); a = Ll / d
                    if eq < size[0] * (1 - tolr) or eq > size[1] * (1 + tolr) or a < asp[0] * (1 - tolr) or a > asp[1] * (1 + tolr):
                        continue
                    sel.append((r0, c0))
                nt, nf, tp, f1 = f1_of(sel, T, size, asp, pxn)
                print("seed %d k=%.0f minpx=%d fac %.3f tol %.2f: true %d found %d matched %d F1 %.3f" % (seed, k, minpx, fac, tolr, nt, nf, tp, f1))
