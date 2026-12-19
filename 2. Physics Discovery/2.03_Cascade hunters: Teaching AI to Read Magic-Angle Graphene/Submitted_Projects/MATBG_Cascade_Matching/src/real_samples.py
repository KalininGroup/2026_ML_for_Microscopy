"""Best map per real panel from results/task3.json (energy window |E| <= 75 meV), with the spread of the five best maps and the misfit alarm."""
import json, csv, numpy as np
from matcher import IDX, TH, EP, WW
T = json.load(open("results/task3.json")); thr = json.load(open("results/stress.json"))["threshold_q995"]
P = {"wong | all": ("wong2020", "fig1c_low_res"), "wong high-res | all": ("wong2020", "fig1c_high_res"), "oh | all": ("oh2021", "fig1c")}
rows = []
for k, (ds, pn) in P.items():
    L = np.array(T[k]["L"]); o = np.argsort(L)[:5]; b = o[0]
    rows.append(dict(dataset=ds, panel=pn, theta=TH[b], eps=EP[b], w0w1=WW[b],
        theta_sigma=round(float(np.ptp(TH[o]))/2, 3), eps_sigma=round(float(np.ptp(EP[o]))/2, 2), w0w1_sigma=round(float(np.ptp(WW[o]))/2, 2),
        best_loss=round(float(L[b]), 3), top5_loss_spread=round(float(L[o[-1]]-L[b]), 3), misfit_alarm=bool(L[b] > thr)))
    print(rows[-1], [IDX[i]["name"] for i in o])
with open("submissions/real_samples.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
