import csv, pickle, numpy as np
from evaluate import decide
from cascade_hunters.io import pseudo_ids
R = pickle.load(open("results/m_test.pkl", "rb")); D = pickle.load(open("results/m_dev.pkl", "rb")); T = {s["id"]: s for s in pickle.load(open("results/test.pkl", "rb"))}
ids = pseudo_ids("test"); assert sorted(R) == ids and len(ids) == 240
K = ["theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
with open("submissions/test_predictions.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id"]+K)
    for i in ids:
        d, p = decide(R[i][0], .01, "near"); w.writerow([i]+[f"{d[k]:.4g}" for k in K])
for n, X in (("dev", D), ("test", R)):
    L = np.array([np.sort(X[i][0])[:2] for i in X]); print(n, len(L), "best loss min/median/max", np.round([L[:, 0].min(), np.median(L[:, 0]), L[:, 0].max()], 2), "gap to second min/median", np.round([(L[:, 1]-L[:, 0]).min(), np.median(L[:, 1]-L[:, 0])], 3))
for lv in ("easy", "medium", "hard"):
    L = np.array([np.sort(R[i][0])[:2] for i in R if T[i]["level"] == lv]); print(lv, len(L), "max loss", L[:, 0].max().round(2), "min gap", (L[:, 1]-L[:, 0]).min().round(3))
