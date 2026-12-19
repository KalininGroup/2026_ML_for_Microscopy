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

cut = inf["depth_cut"]; rc0, ac0 = inf["shape_cut"]; low0 = inf["depth_low"]
win = (d >= 0.9 * D["params"]["size_nm"][0]) & (d <= 1.1 * D["params"]["size_nm"][1])
for rm, da in ((0.86, 0.05), (0.8, 0.07), (0.75, 0.07), (0.75, 0.10), (0.7, 0.10)):
    rcut = rc0 / 0.86 * rm; acut = ac0 - 0.05 + da
    sel = (dep >= low0) & (rho >= rcut) & (asp <= acut) & win
    print("seed", seed, "rho mult", rm, "asp +", da, "-> F1 %.3f pr %.2f rc %.2f n %d" % f1_of(sel))
