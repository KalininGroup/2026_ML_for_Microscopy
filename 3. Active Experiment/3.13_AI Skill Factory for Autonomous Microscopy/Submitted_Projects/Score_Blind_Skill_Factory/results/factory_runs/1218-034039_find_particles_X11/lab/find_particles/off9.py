import importlib.util, json, sys, math
import numpy as np
from scipy.spatial import cKDTree
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
LAB = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try2/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
seed = int(sys.argv[1]); key = "n1024_t2.0"
fracs = [float(v) for v in sys.argv[2:]]
z = np.load(LAB + "e3_seed%d.npz" % seed, allow_pickle=True)
params = json.loads(str(z["params"])); mt = json.loads(str(z["mt_" + key]))
a = z[key].astype(float); H = a.shape[0]; px = 3006.49877956964 / H; c0 = (H - 1) / 2
th = math.radians(83.75)
Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([1, -1])
Rinv = np.linalg.inv(Rm)
cen = np.array(mt["centre_nm"]); parts = mt["objects"]["particles"]
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts]); D = np.array([p["equivalent_diameter_nm"] for p in parts])
SH = np.array([p["shape"] for p in parts])
A = np.array([(p["size_nm"]["L"] / p["size_nm"]["d"]) if "L" in p["size_nm"] else 1.0 for p in parts])
lo, hi = params["size_nm"]
tree = cKDTree(P)
for f in fracs:
    sk._EDGE_FRAC[0] = f; sk._TABLES.clear()
    dets, info = sk._detect(a, px, lo, hi)
    rows = []
    for dd in dets:
        if dd["cut"]:
            continue
        d_eq, asp, kind = sk._measure(dd, px)
        q = np.array([(dd["col"] - c0) * px, (dd["row"] - c0) * px])
        X = cen + Rinv @ q
        rows.append((X[0], X[1], d_eq, asp, dd["z"], kind))
    out = []
    for sh in ("sphere", "cube", "rod"):
        rr = []
        for x, y, d, asp, zz, kind in rows:
            dist, j = tree.query([x, y])
            if dist < 10 and SH[j] == sh:
                rr.append((d / D[j], asp, A[j]))
        rr = np.array(rr)
        if len(rr):
            out.append("%s n%d d_est/d_true med %.2f [p10 %.2f p90 %.2f] asp med %.2f" % (sh, len(rr), np.median(rr[:, 0]), np.percentile(rr[:, 0], 10), np.percentile(rr[:, 0], 90), np.median(rr[:, 1])))
    wanted = (D >= lo) & (D <= hi) & (A >= params["aspect"][0]) & (A <= params["aspect"][1])
    inside = np.array([all(5 < (Rm @ (p - cen) / px + c0)[k] < H - 5 for k in (0, 1)) for p in P])
    Pw, DW = P[wanted & inside], D[wanted & inside]
    wt = cKDTree(Pw)
    for LOF, HIF in ((0.9, 1.1), (0.7, 1.2), (0.55, 1.3)):
        sel = [r for r in rows if lo * LOF <= r[2] <= hi * HIF and ((params["aspect"][1] < 2 and r[3] <= 2.0 and r[5] == "round") or (params["aspect"][0] >= 2 and r[3] >= 2.2 and r[5] == "rod"))]
        tp = 0
        used = set()
        for r in sel:
            dist, j = wt.query([r[0], r[1]])
            if dist <= 0.5 * DW[j] + 5 and j not in used:
                tp += 1; used.add(j)
        prec, rec = tp / max(len(sel), 1), tp / max(len(Pw), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print("LOF", LOF, "HIF", HIF, "seed", seed, "frac", f, "|| sel", len(sel), "wanted", len(Pw), "tp", tp, "prec %.2f rec %.2f F1 %.2f" % (prec, rec, f1))
