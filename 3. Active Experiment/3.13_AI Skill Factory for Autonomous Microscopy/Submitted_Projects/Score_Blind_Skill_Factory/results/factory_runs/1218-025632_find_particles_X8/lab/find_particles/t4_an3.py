import importlib.util, math, sys, time, json
import numpy as np

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("s4", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
px = {193: 1.745, 403: 3.49}[seed]
dmin, dmax, rods, asp_sel = {193: (20.0, 60.0, False, 1.7), 403: (40.0, 120.0, True, 2.55)}[seed]
a = np.load(LAB + ("t4run_%d.npy" if seed == 193 else "t3diag_%d.npy") % seed).astype(float)
T = np.load(LAB + "t4truth_%d.npy" % seed)
n = a.shape[0]
W = T[T[:, 4] > 0]
half = 3000.0 / px
cen = (n - 1) / 2.0
inbox = lambda r, c: abs(r - cen) <= half and abs(c - cen) <= half
Wb = np.array([w for w in W if inbox(w[0], w[1])])
t0 = time.time()
objs, nall, mad, inf = mod._detect(a, px, dmin, dmax, rods, asp_sel)
print("seed", seed, "time %.1f s" % (time.time() - t0), "wanted in box", len(Wb), "nall", nall)
print(json.dumps(inf))
objs = [o for o in objs if inbox(o[0], o[1])]
used = set(); tp = 0; tpa = 0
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
    dall = np.hypot(T[:, 0] - r, T[:, 1] - c) * px
    if np.any(dall <= 0.5 * T[:, 2] + 5):
        tpa += 1
prec = tp / max(len(objs), 1); rec = tp / len(Wb)
f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
print("returned %d tp %d (any-class %d) prec %.2f rec %.2f f1 %.2f" % (len(objs), tp, tpa, prec, rec, f1))
