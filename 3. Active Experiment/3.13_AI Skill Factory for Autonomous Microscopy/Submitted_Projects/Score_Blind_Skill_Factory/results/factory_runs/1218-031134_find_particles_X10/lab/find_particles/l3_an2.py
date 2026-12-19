import pickle, sys, math
import numpy as np
from scipy.spatial import cKDTree

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l3_det%d.pkl" % seed, "rb"))
rows, T, E, A, want, pix = D["rows"], D["T"], D["E"], D["A"], D["want"], D["pix"]
tree = cKDTree(T)
P = np.array([r["pos"] for r in rows])
lab = []
for r, p in zip(rows, P):
    idx = tree.query_ball_point(p, 80.0)
    best = None
    for i in idx:
        dist = math.hypot(*(T[i] - p))
        if dist <= 0.5 * E[i] + 5:
            if best is None or (want[i], -dist) > (want[best], -math.hypot(*(T[best] - p))):
                best = i
    lab.append("F" if best is None else ("W" if want[best] else "U"))
lab = np.array(lab)
print("detections", len(rows), {k: int((lab == k).sum()) for k in "WUF"})
# recall ceiling: wanted with any detection
wi = np.where(want)[0]
hit = np.zeros(len(T), bool)
for r, p in zip(rows, P):
    for i in tree.query_ball_point(p, 80.0):
        if want[i] and math.hypot(*(T[i] - p)) <= 0.5 * E[i] + 5:
            hit[i] = True
print("wanted", int(want.sum()), "with any detection", int(hit[wi].sum()))
# feature table
def feat(r):
    if "major1" in r:
        L1, w1 = r["major1"] / 1.1547 * pix, r["minor1"] / 1.1547 * pix
    else:
        L1, w1 = r["major"] / 1.1547 * pix, r["minor"] / 1.1547 * pix
    return [r["depth"], r["area"] * pix * pix, r["major"] * pix, r["minor"] * pix, L1, w1, r["edge"], r["s_px"]]
F = np.array([feat(r) for r in rows])
names = ["depth", "area_nm2", "major_nm", "minor_nm", "L1", "w1", "edge", "s_px"]
for k in "WUF":
    m = lab == k
    if m.sum() == 0:
        continue
    print("class", k, m.sum())
    for j, nme in enumerate(names[:6]):
        q = np.percentile(F[m, j], [5, 25, 50, 75, 95])
        print("   %-9s" % nme, " ".join("%8.1f" % v for v in q))
# true particle stats of wanted
print("wanted eqd pct", np.percentile(E[want], [5, 50, 95]), "asp", np.percentile(A[want], [5, 50, 95]))
# depth threshold sweep: unique TP
for thr in [4.5, 5.5, 6.5, 8, 10, 12, 15, 20]:
    m = F[:, 0] >= thr
    tp = len(set())  # placeholder
    n = int(m.sum())
    nW, nF, nU = int(((lab == "W") & m).sum()), int(((lab == "F") & m).sum()), int(((lab == "U") & m).sum())
    print("depth>=%.1f: n=%d W=%d U=%d F=%d" % (thr, n, nW, nU, nF))
pickle.dump(dict(lab=lab, F=F, P=P), open(LAB + "l3_lab%d.pkl" % seed, "wb"))
