import pickle
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
for seed in (248, 282, 126):
    d = pickle.load(open(LAB + "outF_%d.pkl" % seed, "rb"))
    C = np.array([[v[0], v[1], v[2], v[3]] for v in d["out"]["candidates"]], dtype=float)
    A = d["all_truth"]
    (lo, hi), (alo, ahi) = d["params"]["size_nm"], d["params"]["aspect"]
    W = set(i for i in range(len(A)) if lo <= A[i, 2] <= hi and alo <= A[i, 3] <= ahi)
    tree = cKDTree(A[:, :2])
    mt = np.array([(tree.query(c[:2])[1] if tree.query(c[:2])[0] <= 0.5 * A[tree.query(c[:2])[1], 2] + 5 else -1) for c in C])
    # estimation quality for candidates matched to wanted-class particles
    isw = np.array([j in W for j in mt])
    print("seed", seed, "wanted", len(W), "cands", len(C), "cands on wanted particles", int(isw.sum()), "distinct wanted hit", len(set(mt[isw])))
    if isw.sum():
        r = C[isw, 2] / np.array([A[j, 2] for j in mt[isw]])
        ra = C[isw, 3] / np.array([A[j, 3] for j in mt[isw]])
        print("   on wanted: estD/trueD median %.2f p10-p90 %.2f-%.2f ; estAsp/trueAsp median %.2f p10-p90 %.2f-%.2f" % (
            np.median(r), *np.percentile(r, [10, 90]), np.median(ra), *np.percentile(ra, [10, 90])))
    for tA in (1.6, 1.9, 2.2, 2.6, 3.0):
        row = []
        for df in (1.0, 1.1, 1.2, 1.3):
            sel = [k for k, c in enumerate(C) if ((c[3] >= tA) if alo > 2 else (c[3] <= tA)) and lo / df <= c[2] <= hi * df]
            tp = len(set(mt[sel]) & W)
            p = tp / max(len(sel), 1); rc = tp / max(len(W), 1)
            row.append("%d/%d F1 %.2f" % (tp, len(sel), 2 * p * rc / max(p + rc, 1e-9)))
        print("   asp %s %.1f :" % (">=" if alo > 2 else "<=", tA), " | ".join("D x%.1f: %s" % (df, r) for df, r in zip((1.0, 1.1, 1.2, 1.3), row)))
