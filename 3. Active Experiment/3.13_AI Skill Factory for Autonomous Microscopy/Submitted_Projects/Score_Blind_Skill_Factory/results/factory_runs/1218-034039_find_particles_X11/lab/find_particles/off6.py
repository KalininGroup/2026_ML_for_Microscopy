import importlib.util, json, sys, math
import numpy as np
from scipy.spatial import cKDTree
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try2/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
seed = int(sys.argv[1]); key = sys.argv[2]
z = np.load(LAB + "e3_seed%d.npz" % seed, allow_pickle=True)
params = json.loads(str(z["params"]))
mt = json.loads(str(z["mt_" + key]))
a = z[key].astype(float); H = a.shape[0]
px = 3006.49877956964 / H
mir, th, dr, dc = np.load(LAB + "rot_seed%d.npy" % seed)
t = math.radians(th)
Rm = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) @ np.diag([1, mir])
Rinv = np.linalg.inv(Rm)
cen = np.array(mt["centre_nm"]); parts = mt["objects"]["particles"]
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts]); D = np.array([p["equivalent_diameter_nm"] for p in parts])
SH = np.array([p["shape"] for p in parts])
A = np.array([(p["size_nm"]["L"] / p["size_nm"]["d"]) if "L" in p["size_nm"] else 1.0 for p in parts])
lo, hi = params["size_nm"]
dets, info = sk._detect(a, px, lo, hi)
print("info", info, "dets", len(dets))
c0 = (H - 1) / 2
rows = []
for dd in dets:
    if dd["cut"]:
        continue
    d_eq, asp, kind = sk._measure(dd, px)
    q = np.array([(dd["col"] - dc - c0) * px, (dd["row"] - dr - c0) * px])  # undo the local offset found in off3
    X = cen + Rinv @ q
    rows.append((X[0], X[1], d_eq, asp, dd["z"], kind, dd["area"], dd["sigma"]))
print("kept dets", len(rows))
tree = cKDTree(P)
# match: nearest truth within 0.5*d+5 (grader rule) using detection's est d
nn = []
for x, y, d, asp, zz, kind, area, s in rows:
    dist, j = tree.query([x, y])
    nn.append((dist, j))
nn = np.array(nn)
print("NN distance median %.1f nm; frac <15nm %.2f; chance level %.2f" % (np.median(nn[:, 0]), np.mean(nn[:, 0] < 15), len(P) * math.pi * 15 ** 2 / (3006.5 ** 2)))
# how well do sizes agree for matched ones (dist < 12 nm)
good = [(rows[i], int(nn[i, 1])) for i in range(len(rows)) if nn[i, 0] < 12]
print("matched", len(good), "of", len(rows))
for sh in ("sphere", "cube", "rod"):
    sel = [(r, j) for r, j in good if SH[j] == sh]
    if sel:
        dd_ = np.array([[r[2], D[j], r[3], A[j]] for r, j in sel])
        print(sh, "n", len(sel), "d_est/d_true median %.2f (p10 %.2f p90 %.2f)" % (np.median(dd_[:, 0] / dd_[:, 1]), np.percentile(dd_[:, 0] / dd_[:, 1], 10), np.percentile(dd_[:, 0] / dd_[:, 1], 90)), "asp_est median %.2f p10 %.2f p90 %.2f; asp_true median %.2f" % (np.median(dd_[:, 2]), np.percentile(dd_[:, 2], 10), np.percentile(dd_[:, 2], 90), np.median(dd_[:, 3])))
# wanted truth in view: recall of detection by class
wanted = (D >= lo) & (D <= hi) & ((A >= params["aspect"][0]) & (A <= params["aspect"][1]))
inside = np.array([(5 < (Rm @ (p - cen) / px + c0)[0] < H - 5) and (5 < (Rm @ (p - cen) / px + c0)[1] < H - 5) for p in P])
print("wanted truth in view", int((wanted & inside).sum()), "by shape", {s: int((wanted & inside & (SH == s)).sum()) for s in ("sphere", "cube", "rod")})
det_xy = np.array([[r[0], r[1]] for r in rows])
dtree = cKDTree(det_xy)
for s in ("sphere", "cube", "rod"):
    idx = np.where(wanted & inside & (SH == s))[0]
    if len(idx):
        dist, _ = dtree.query(P[idx])
        print("recall (any detection within 0.5 d + 5):", s, np.mean(dist <= 0.5 * D[idx] + 5))
# precision of the selected set
sel = [r for r in rows if lo <= r[2] <= hi and ((params["aspect"][1] < 2 and r[3] <= 2.0 and r[5] == "round") or (params["aspect"][0] >= 2 and r[3] >= 2.2 and r[5] == "rod"))]
Pw = P[wanted & inside]; DW = D[wanted & inside]
wt = cKDTree(Pw)
tp = 0
for r in sel:
    dist, j = wt.query([r[0], r[1]])
    if dist <= 0.5 * DW[j] + 5:
        tp += 1
print("selected", len(sel), "true positive", tp, "-> precision %.2f recall %.2f" % (tp / max(len(sel), 1), tp / max(len(Pw), 1)))
