import pickle, sys
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
d = pickle.load(open(LAB + "outC_282.pkl", "rb"))
C = np.array([[v[0], v[1], v[2], v[3]] for v in d["out"]["candidates"]], dtype=float)
A = d["all_truth"]
tree = cKDTree(A[:, :2])
print("truth D percentiles all:", np.percentile(A[:, 2], [0, 5, 25, 50, 75, 95, 100]).round(0))
print("round D pct:", np.percentile(A[A[:, 3] < 1.5, 2], [0, 5, 25, 50, 75, 95, 100]).round(0))
print("rod D pct:", np.percentile(A[A[:, 3] > 1.5, 2], [0, 5, 25, 50, 75, 95, 100]).round(0), "rod asp unique", np.unique(A[A[:, 3] > 1.5, 3].round(2))[:10])
m = []
for c in C:
    dist, j = tree.query(c[:2])
    m.append(j if dist <= 0.5 * A[j, 2] + 5 else -1)
m = np.array(m)
for name, (lo, hi), (alo, ahi) in [("rod 40-120", (40, 120), (3, 50)), ("round 40-120", (40, 120), (1, 1.6)), ("round 20-60", (20, 60), (1, 1.6)),
                                    ("rod 20-60", (20, 60), (3, 50))]:
    wanted = [i for i in range(len(A)) if lo <= A[i, 2] <= hi and alo <= A[i, 3] <= ahi]
    W = set(wanted)
    print(name, "n wanted", len(W), "(these particles are inside the ROI in all truth)")
    for tA in ([1.8, 2.0, 2.2, 2.5, 2.8, 3.2] if alo > 2 else [1.4, 1.6, 1.8, 2.0, 2.2, 2.5]):
        for df in (1.0, 1.15, 1.3):
            sel = []
            for k, c in enumerate(C):
                okA = (c[3] >= tA) if alo > 2 else (c[3] <= tA)
                okD = (lo / df <= c[2] <= hi * df)
                if okA and okD:
                    sel.append(k)
            tp = len(set(m[sel]) & W)
            prec = tp / max(len(sel), 1); rec = tp / max(len(W), 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            print("   asp thr %.1f D-tol %.2f  found %d tp %d  P %.2f R %.2f F1 %.2f" % (tA, df, len(sel), tp, prec, rec, f1))
