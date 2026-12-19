"""(a) remove the true template: does the matcher fall back to a near neighbour? (b) loss alarm: planted vs real vs QMC. Output results/stress.json"""
import pickle, json, numpy as np
from evaluate import NEAR
from matcher import IDX, TH, EP, WW
S = {s["id"]: s for s in pickle.load(open("results/synth_val.pkl", "rb"))}; R = pickle.load(open("results/m_val.pkl", "rb")); N = [r["name"] for r in IDX]
best, loo, gap, kind = [], [], [], {"theta": 0, "eps": 0, "w0w1": 0}; nn = 0
for i, (L, P) in R.items():
    t = N.index(S[i]["cascade"]); best.append(L.min()); o = np.sort(L); gap.append(o[1]-o[0]); M = L.copy(); M[t] = np.inf; k = int(M.argmin()); loo.append(M[k])
    if NEAR[t].sum() > 1:
        nn += 1; kind["theta"] += abs(TH[k]-TH[t]) <= .021; kind["eps"] += abs(EP[k]-EP[t]) <= 1.001; kind["w0w1"] += abs(WW[k]-WW[t]) < 1e-6
best, loo, gap = map(np.array, (best, loo, gap)); thr = float(np.quantile(best, .995)); T3 = json.load(open("results/task3.json"))
out = dict(n=len(best), loss_planted_median=float(np.median(best)), loss_planted_max=float(best.max()), threshold_q995=thr, min_gap=float(gap.min()), median_gap=float(np.median(gap)),
    loo_loss_median=float(np.median(loo)), loo_alarm_rate=float((loo > thr).mean()), loo_n_with_neighbour=nn, loo_within={k: v/nn for k, v in kind.items()},
    real={k: min(v["L"]) for k, v in T3.items() if "all" in k}, real_gap={k: float(np.sort(v["L"])[1]-np.sort(v["L"])[0]) for k, v in T3.items() if "all" in k})
json.dump(out, open("results/stress.json", "w"), indent=1); print(json.dumps(out, indent=1))
