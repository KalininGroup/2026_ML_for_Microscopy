import importlib.util, json, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("s10", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
meta = json.load(open(LAB + "t5meta_%d.json" % seed))
P = np.array(meta["P"]); Xc = np.array(meta["Xc"]); px = meta["px"]; n = meta["n"]
prm = meta["params"]
dmin, dmax = prm["size_nm"]
rods = prm["aspect"][0] >= 2
asp_sel = 0.85 * prm["aspect"][0] if rods else max(1.7, 1.1 * prm["aspect"][1])
a = np.load(LAB + "t5run_%d.npy" % seed).astype(float)
T = np.load(LAB + "t5truth_%d.npy" % seed)
X = T[:, 7:9]
mod.threshold_otsu = lambda x: 1 / 0
objs, nall, mad, inf = mod._detect(a, px, dmin, dmax, rods, asp_sel)
F = np.array(inf["_feat"])
np.save(LAB + "a10_feat_%d.npy" % seed, F)
q0 = F[:, :2] - (n - 1) / 2.0
Xd = np.array([-px * (P.T @ q) - Xc for q in q0])
cls = np.zeros(len(F), int)
for k, x in enumerate(Xd):
    dd = np.hypot(X[:, 0] - x[0], X[:, 1] - x[1]) - (0.5 * T[:, 2] + 5)
    j = np.argmin(dd)
    if dd[j] <= 0:
        cls[k] = 2 if T[j, 4] > 0 else 1
reg = (np.abs(Xd[:, 0]) <= 3000) & (np.abs(Xd[:, 1]) <= 3000)
print("objects in region", reg.sum(), "classes none/other/wanted", [(reg & (cls == c)).sum() for c in (0, 1, 2)])
names = ["dep", "rho", "sol", "d", "asp"]
cols = [4, 5, 6, 2, 3]
for nm, c in zip(names, cols):
    print(nm, "pct(10,25,50,75,90):")
    for c_, cn in ((0, "none"), (1, "other"), (2, "WANTED")):
        v = F[reg & (cls == c_), c]
        if len(v):
            print("   %-7s %s" % (cn, np.round(np.percentile(v, [10, 25, 50, 75, 90]), 2)))
# 2-D: precision/recall for simple cuts
Wn = int(((np.abs(X[:, 0]) <= 3000) & (np.abs(X[:, 1]) <= 3000) & (T[:, 4] > 0)).sum())
print("wanted in region", Wn)
for dep_c in (20, 30, 45, 60, 87):
    for rho_c in (0.0, 0.3, 0.4, 0.5, 0.6):
        s = reg & (F[:, 4] >= dep_c) & (F[:, 5] >= rho_c)
        tp = (s & (cls == 2)).sum(); nf = s.sum()
        pr, rc = tp / max(nf, 1), tp / Wn
        print("dep>=%3d rho>=%.1f: n %4d tp %3d prec %.2f rec %.2f f1 %.3f" % (dep_c, rho_c, nf, tp, pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)))
