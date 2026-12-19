import importlib.util, json, sys
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
SK = sys.argv[2] if len(sys.argv) > 2 else "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("s9", SK)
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
W = (T[:, 4] > 0) & (np.abs(X[:, 0]) <= 3000) & (np.abs(X[:, 1]) <= 3000)
print("wanted in region", W.sum())
import warnings
warnings.simplefilter("ignore")
if len(sys.argv) > 3 and sys.argv[3] == "nocut":
    mod.threshold_otsu = lambda x: 1 / 0
elif len(sys.argv) > 3:
    _orig = mod.threshold_otsu
    _f = float(sys.argv[3])
    mod.threshold_otsu = lambda x: _orig(x) + np.log10(_f)
    print("depth cut factor", _f)
objs, nall, mad, inf = mod._detect(a, px, dmin, dmax, rods, asp_sel)
print("objs", len(objs), "nall", nall, {k: v for k, v in inf.items() if k != "null_table"})
O = np.array(objs).reshape(-1, 4)
# detections -> X (skill frame, relative to the view centre)
q0 = O[:, :2] - (n - 1) / 2.0
Xd = np.array([-px * (P.T @ q) - Xc for q in q0])
Xd_in = (np.abs(Xd[:, 0]) <= 3000) & (np.abs(Xd[:, 1]) <= 3000)
Wi = np.where(W)[0]
tp = 0; used = set()
for x in Xd[Xd_in]:
    for i in Wi:
        if i not in used and np.hypot(X[i, 0] - x[0], X[i, 1] - x[1]) <= 0.5 * T[i, 2] + 5:
            used.add(i); tp += 1; break
nf = Xd_in.sum()
prec, rec = tp / max(nf, 1), tp / W.sum()
print("found %d tp %d prec %.2f rec %.2f f1 %.3f" % (nf, tp, prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
# are matches with other (non-wanted) particles ?
alltp = 0
for x in Xd[Xd_in]:
    if np.min(np.hypot(X[:, 0] - x[0], X[:, 1] - x[1]) - (0.5 * T[:, 2] + 5)) <= 0:
        alltp += 1
print("detections that hit some true particle of any class: %d of %d" % (alltp, nf))
np.save(LAB + "a9_det_%d.npy" % seed, np.c_[O, Xd])
# which wanted are missed -> size
miss = [i for i in Wi if i not in used]
print("missed wanted", len(miss), "d pct", np.round(np.percentile(T[miss, 2], [10, 50, 90]), 1) if miss else None,
      "found wanted d pct", np.round(np.percentile(T[list(used), 2], [10, 50, 90]), 1) if used else None)
