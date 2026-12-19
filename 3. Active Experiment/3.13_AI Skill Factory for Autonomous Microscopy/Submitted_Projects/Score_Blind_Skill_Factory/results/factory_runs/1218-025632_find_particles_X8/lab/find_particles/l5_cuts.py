"""F1 landscape of the cut family on the saved window blobs of one seed (truth used for scoring only)."""
import pickle, sys, math, itertools
import numpy as np

BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
LAB = BASE + "lab/find_particles/"
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l5_%d.pkl" % seed, "rb"))
a, px, inf, res, truth, wanted = D["a"], D["px"], D["inf"], D["res"], D["truth"], D["wanted"]
P = np.array(res["axes_matrix_P"]); Xc = np.array(res.get("mag_offset_nm", [0, 0]))
n = a.shape[0]
ox, oy = truth["offset_nm"]; start = np.array(truth["centre_nm"])
feat = np.array(inf["_feat"])
bxy = []
for f in feat:
    q0 = np.array([f[0] - (n - 1) / 2.0, f[1] - (n - 1) / 2.0])
    bxy.append(start + (-px * (P.T @ q0) - Xc))
bxy = np.array(bxy)
inreg = (np.abs(bxy[:, 0] - start[0]) <= 3000) & (np.abs(bxy[:, 1] - start[1]) <= 3000)
wxy = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in wanted]); wd = np.array([p["equivalent_diameter_nm"] for p in wanted])
# greedy match (blob order = feat order) as the grader does, for a given subset
def f1_of(sel):
    used, tp = set(), 0
    idx = np.where(sel & inreg)[0]
    for i in idx:
        for j in range(len(wxy)):
            if j not in used and math.hypot(wxy[j, 0] - bxy[i, 0], wxy[j, 1] - bxy[i, 1]) <= 0.5 * wd[j] + 5:
                used.add(j); tp += 1; break
    nf = len(idx); pr = tp / nf if nf else 0; rc = tp / len(wxy)
    return (2 * pr * rc / (pr + rc) if pr + rc else 0), pr, rc, nf
dep, rho, asp, d = feat[:, 4], feat[:, 5], feat[:, 3], feat[:, 2]
print("current:", inf.get("depth_cut"), inf.get("shape_cut"), inf.get("depth_low"))
cut = inf["depth_cut"]; rc0, ac0 = inf["shape_cut"]; low0 = inf["depth_low"]
base = (dep >= low0) & (rho >= rc0) & (asp <= ac0)
print("baseline", f1_of(base))
print("rho x, asp cut, low -> F1 pr rc n")
rows = []
for rmul, acut, lowm in itertools.product((0.6, 0.75, 0.9, 1.0, 1.15), (1.15, 1.25, 1.35, 1.5, 1.7), (0.7, 1.0, 1.5, 2.0)):
    rcut = rc0 / 0.86 * rmul
    sel = (dep >= low0 * lowm) & (rho >= rcut) & (asp <= acut) & (d >= 0.9 * D["params"]["size_nm"][0]) & (d <= 1.1 * D["params"]["size_nm"][1])
    rows.append((f1_of(sel), rmul, acut, lowm))
rows.sort(key=lambda r: -r[0][0])
for r in rows[:12]:
    print("rmul %.2f asp %.2f lowm %.1f -> F1 %.3f pr %.2f rc %.2f n %d" % (r[1], r[2], r[3], *r[0]))
# only depth: ranking by depth
for lowm in (0.5, 1, 1.5, 2, 3):
    print("depth only >=%.1f" % (low0 * lowm), f1_of(dep >= low0 * lowm))
# per-cut loss on matched blobs
tolw = 0.5 * wd + 5
hit = np.array([np.any(np.hypot(wxy[:, 0] - b[0], wxy[:, 1] - b[1]) <= tolw) for b in bxy]) & inreg
print("matched blobs in region", hit.sum(), " removed by: depth", (hit & (dep < low0)).sum(), " rho", (hit & (rho < rc0)).sum(),
      " aspect", (hit & (asp > ac0)).sum(), " any", (hit & ~base).sum())
print("unmatched blobs in region", (~hit & inreg).sum(), " removed by: depth", (~hit & inreg & (dep < low0)).sum(),
      " rho", (~hit & inreg & (rho < rc0)).sum(), " aspect", (~hit & inreg & (asp > ac0)).sum())
