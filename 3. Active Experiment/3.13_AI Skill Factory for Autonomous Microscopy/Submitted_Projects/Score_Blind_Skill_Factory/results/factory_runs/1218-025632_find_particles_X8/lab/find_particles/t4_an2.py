import importlib.util, math, sys
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop1/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("s3", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
px = {193: 1.745, 403: 3.49}[seed]
dmin, dmax, rods, asp_sel = {193: (20.0, 60.0, False, 1.7), 403: (40.0, 120.0, True, 2.55)}[seed]
a = np.load(LAB + "t3diag_%d.npy" % seed).astype(float)
T = np.load(LAB + "t4truth_%d.npy" % seed)
n = a.shape[0]
W = T[T[:, 4] > 0]
half = 3000.0 / px
cen = (n - 1) / 2.0
inbox = lambda r, c: abs(r - cen) <= half and abs(c - cen) <= half
Wb = np.array([w for w in W if inbox(w[0], w[1])])
print("wanted in box", len(Wb))
for lo, hi in [(2.5, 4.5), (3.5, 6.0), (4.5, 8.0), (6.0, 10.0), (8.0, 14.0)]:
    objs, nall, mad = mod._detect(a, px, dmin, dmax, rods, asp_sel, lo_sig=lo, hi_sig=hi)
    objs = [o for o in objs if inbox(o[0], o[1])]
    used = set(); tp = 0; tpa = 0
    A = T
    for (r, c, d, asp) in objs:
        best, bi = 1e9, -1
        for i, w in enumerate(Wb):
            if i in used:
                continue
            dd = math.hypot(w[0] - r, w[1] - c) * px
            if dd <= 0.5 * w[2] + 5 and dd < best:
                best, bi = dd, i
        if bi >= 0:
            used.add(bi); tp += 1
        dall = np.hypot(A[:, 0] - r, A[:, 1] - c) * px
        if np.any(dall <= 0.5 * A[:, 2] + 5):
            tpa += 1
    prec = tp / max(len(objs), 1); rec = tp / len(Wb)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    print("lo %.1f hi %.1f: nall %d returned %d tp %d (any-class %d) prec %.2f rec %.2f f1 %.2f" % (lo, hi, nall, len(objs), tp, tpa, prec, rec, f1))
