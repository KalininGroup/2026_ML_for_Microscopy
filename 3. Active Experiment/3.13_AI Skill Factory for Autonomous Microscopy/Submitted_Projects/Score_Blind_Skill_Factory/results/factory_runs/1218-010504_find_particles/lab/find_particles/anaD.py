import pickle, sys
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "outC_%d.pkl" % seed, "rb"))
    C = np.array([[v[0], v[1], v[2], v[3], v[4]] for v in d["out"]["candidates"]], dtype=float)
    A = d["all_truth"]            # x, y, D, asp
    tree = cKDTree(A[:, :2])
    print("seed", seed, d["params"], "n cand", len(C), "n all truth", len(A))
    rows = []
    for c in C:
        dist, j = tree.query(c[:2])
        if dist <= 0.5 * A[j, 2] + 5:
            rows.append((A[j, 2], c[2], A[j, 3], c[3], c[4]))
    R = np.array(rows)
    print(" candidates matched to some true particle:", len(R), "of", len(C))
    if len(R):
        asp_bins = [(1, 1.01), (1.01, 1.6), (1.6, 3), (3, 6), (6, 15), (15, 60)]
        for lo, hi in asp_bins:
            s = (R[:, 2] >= lo) & (R[:, 2] < hi)
            if s.sum() == 0:
                continue
            print("  true asp [%g,%g): n=%d  estD/trueD median %.2f (iqr %.2f-%.2f)  estAsp/trueAsp median %.2f (iqr %.2f-%.2f)" % (
                lo, hi, s.sum(), np.median(R[s, 1] / R[s, 0]), *np.percentile(R[s, 1] / R[s, 0], [25, 75]),
                np.median(R[s, 3] / R[s, 2]), *np.percentile(R[s, 3] / R[s, 2], [25, 75])))
    # unmatched candidates
    um = [c for c in C if tree.query(c[:2])[0] > 0.5 * A[tree.query(c[:2])[1], 2] + 5]
    print(" unmatched candidates:", len(um), "D/asp of first 10:", [(round(c[2]), round(c[3], 1)) for c in um[:10]])
    # wanted-class truth missing among candidates by asp
    T = d["truth_wanted"]; TD = d["truth_D"]; TA = d["truth_asp"]
    ct = cKDTree(C[:, :2])
    for i in range(min(len(T), 8)):
        dist, j = ct.query(T[i])
        print("  truth rod D %.0f asp %.1f -> nearest cand dist %.0f est D %.0f asp %.1f" % (TD[i], TA[i], dist, C[j, 2], C[j, 3]))
    # distribution of true asp for all truth
    print(" truth asp hist:", np.histogram(A[:, 3], bins=[0.99, 1.01, 1.6, 3, 6, 15, 60])[0])
