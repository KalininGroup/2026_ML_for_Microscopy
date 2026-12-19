import pickle, sys
import numpy as np
from scipy.spatial import cKDTree
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "outC_%d.pkl" % seed, "rb"))
    c = np.array([[v[0], v[1]] for v in d["out"]["candidates"]]); cd = np.array([[v[2], v[3]] for v in d["out"]["candidates"]])
    A = d["all_truth"]
    big = A[A[:, 2] >= 30]
    tree = cKDTree(c)
    print("seed", seed, "candidates", len(c), "truth D>=30:", len(big))
    # hits by 3x3 region of the ROI (specimen frame)
    for yi, (y0, y1) in enumerate([(-3000, -1000), (-1000, 1000), (1000, 3000)]):
        row = []
        for xi, (x0, x1) in enumerate([(-3000, -1000), (-1000, 1000), (1000, 3000)]):
            sel = (big[:, 0] >= x0) & (big[:, 0] < x1) & (big[:, 1] >= y0) & (big[:, 1] < y1)
            b = big[sel]
            h = sum(1 for p in b if tree.query(p[:2])[0] <= 0.5 * p[2] + 5)
            nc = int(((c[:, 0] >= x0) & (c[:, 0] < x1) & (c[:, 1] >= y0) & (c[:, 1] < y1)).sum())
            row.append("%d/%d (cand %d)" % (h, len(b), nc))
        print("  y[%d,%d):" % (y0, y1), "  ".join(row))
    # wanted rods: shape of nearest candidate
    T = d["truth_wanted"]; TD = d["truth_D"]; TA = d["truth_asp"]
    miss = [(round(T[i, 0]), round(T[i, 1]), round(TD[i]), round(tree.query(T[i])[0])) for i in range(len(T)) if tree.query(T[i])[0] > 0.5 * TD[i] + 5]
    print("  missed wanted (x,y,D,nearest cand dist) first 12:", miss[:12], "n", len(miss), "of", len(T))
