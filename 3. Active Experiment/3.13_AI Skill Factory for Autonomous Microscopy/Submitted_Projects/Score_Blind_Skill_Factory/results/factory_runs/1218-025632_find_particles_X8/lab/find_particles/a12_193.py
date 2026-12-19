import importlib.util, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
R = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/"
which = sys.argv[1]
spec = importlib.util.spec_from_file_location("s12", R + which + "/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 1.745
a = np.load(LAB + "t4run_193.npy").astype(float)
T = np.load(LAB + "t4truth_193.npy")          # row, col, d_eq, asp, wanted  (mapping carries ~6 px offset error)
n = a.shape[0]
objs, nall, mad, inf = mod._detect(a, px, 20.0, 60.0, False, 1.76)
O = np.array(objs).reshape(-1, 4)
half = 3000.0 / px
c0 = (n - 1) / 2.0
W = np.where((T[:, 4] > 0) & (np.abs(T[:, 0] - c0) <= half) & (np.abs(T[:, 1] - c0) <= half))[0]
# estimate the global offset of the truth mapping from the confident detections (analysis only)
best = None
for dr in range(-8, 9):
    for dc in range(-8, 9):
        tp = 0
        for (r, c, d, asp) in O:
            dd = np.hypot(T[W, 0] + dr - r, T[W, 1] + dc - c) * px - (0.5 * T[W, 2] + 5)
            if (dd <= 0).any():
                tp += 1
        if best is None or tp > best[0]:
            best = (tp, dr, dc)
tp_, dr, dc = best
used = set(); tp = 0
inreg = [(r, c) for (r, c, d, asp) in O if abs(r - c0) <= half and abs(c - c0) <= half]
for r, c in inreg:
    dd = np.hypot(T[W, 0] + dr - r, T[W, 1] + dc - c) * px - (0.5 * T[W, 2] + 5)
    for j in np.argsort(dd):
        if dd[j] > 0:
            break
        if W[j] not in used:
            used.add(W[j]); tp += 1; break
nf = len(inreg)
pr, rc = tp / max(nf, 1), tp / len(W)
print(which, "offset fit", (dr, dc), "wanted", len(W), "found", nf, "tp", tp, "prec %.2f rec %.2f f1 %.3f" % (pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)),
      {k: v for k, v in inf.items() if k not in ("null_table",)})
