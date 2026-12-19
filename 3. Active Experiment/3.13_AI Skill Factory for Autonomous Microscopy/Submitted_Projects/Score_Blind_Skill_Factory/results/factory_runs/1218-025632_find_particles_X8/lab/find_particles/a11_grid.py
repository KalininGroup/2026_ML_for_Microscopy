import json, sys
import numpy as np
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
seed = int(sys.argv[1])
meta = json.load(open(LAB + "t5meta_%d.json" % seed))
P = np.array(meta["P"]); Xc = np.array(meta["Xc"]); px = meta["px"]; n = meta["n"]
T = np.load(LAB + "t5truth_%d.npy" % seed)
F = np.load(LAB + "a10_feat_%d.npy" % seed)
X = T[:, 7:9]
q0 = F[:, :2] - (n - 1) / 2.0
Xd = np.array([-px * (P.T @ q) - Xc for q in q0])
reg = (np.abs(Xd[:, 0]) <= 3000) & (np.abs(Xd[:, 1]) <= 3000)
Wn = int(((np.abs(X[:, 0]) <= 3000) & (np.abs(X[:, 1]) <= 3000) & (T[:, 4] > 0)).sum())
# greedy match like the grader for a subset
def score(mask):
    idx = np.where(mask & reg)[0]
    used = set(); tp = 0
    Wi = np.where((np.abs(X[:, 0]) <= 3000) & (np.abs(X[:, 1]) <= 3000) & (T[:, 4] > 0))[0]
    for k in idx:
        d = np.hypot(X[Wi, 0] - Xd[k, 0], X[Wi, 1] - Xd[k, 1]) - (0.5 * T[Wi, 2] + 5)
        for j in np.argsort(d):
            if d[j] > 0:
                break
            if Wi[j] not in used:
                used.add(Wi[j]); tp += 1; break
    nf = len(idx)
    pr, rc = tp / max(nf, 1), tp / Wn
    return nf, tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)
best = []
for dep_c in (30, 45, 60, 87):
    for rho_c in (0.0, 0.34, 0.37, 0.4, 0.43):
        for asp_c in (1.15, 1.25, 1.35, 1.5, 1.76):
            for sol_c in (0.0, 0.9, 0.93):
                m = (F[:, 4] >= dep_c) & (F[:, 5] >= rho_c) & (F[:, 3] <= asp_c) & (F[:, 6] >= sol_c)
                r = score(m)
                best.append((r[4], dep_c, rho_c, asp_c, sol_c, r[:4]))
best.sort(key=lambda t: -t[0])
for b in best[:15]:
    print("f1 %.3f dep>=%d rho>=%.2f asp<=%.2f sol>=%.2f  (n %d tp %d prec %.2f rec %.2f)" % (b[0], b[1], b[2], b[3], b[4], *b[5]))
print("baseline-like dep>=87, asp<=1.76:", score((F[:, 4] >= 87) & (F[:, 3] <= 1.76)))
