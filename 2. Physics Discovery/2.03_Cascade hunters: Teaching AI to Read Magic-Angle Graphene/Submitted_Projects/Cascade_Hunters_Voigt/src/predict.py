"""Predict dev/test with the CNN posterior(s), Bayes decision for the near-hit metric, posterior sigmas; score."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, glob, json, csv, numpy as np, torch
import cascade_hunters as ch
from cascade_hunters import score as S
from nn import Net, predict_logp, to_input
from prep import prep_map
OUT = common.SOL; dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.14)
idx = ch.theory_index(); TH = np.array([r["theta"] for r in idx]); EP = np.array([r["eps"] for r in idx]); WW = np.array([r["w0w1"] for r in idx])
NEAR = (np.abs(TH[:, None] - TH[None]) <= 0.021) & (np.abs(EP[:, None] - EP[None]) <= 1.0001) & (np.abs(WW[:, None] - WW[None]) < 1e-6)

def load_models():
    ms = []
    for f in sorted(glob.glob(f"{OUT}/cache/cnn_seed*.pt") or glob.glob(f"{OUT}/weights/cnn_seed*.pt")):
        m = Net().to(dev); m(torch.zeros(1, 2, *prep_map.shape, device=dev)); m.load_state_dict(torch.load(f, map_location=dev, weights_only=True)); ms.append(m)
    return ms

def posterior(ms, X):
    lp = np.stack([predict_logp(m, X, dev) for m in ms])
    return np.exp(lp).mean(0)

def decide(p, rule="near"):
    """rule near: argmax_c sum_{c' near c} p(c') (maximises expected near hits); map: argmax p."""
    k = (p @ NEAR.T.astype(float)).argmax(1) if rule == "near" else p.argmax(1)
    mt = p @ TH; me = p @ EP
    st = np.sqrt(np.maximum(p @ TH ** 2 - mt ** 2, 0)); se = np.sqrt(np.maximum(p @ EP ** 2 - me ** 2, 0)); sw = np.sqrt(np.maximum(p @ WW ** 2 - (p @ WW) ** 2, 0))
    # sigma: posterior std about the chosen point (includes the offset to the posterior mean), with small floors
    st = np.maximum(np.sqrt(st ** 2 + (TH[k] - mt) ** 2), 0.004); se = np.maximum(np.sqrt(se ** 2 + (EP[k] - me) ** 2), 0.15)
    return [dict(theta=TH[j], eps=EP[j], w0w1=WW[j], theta_sigma=round(float(a), 4), eps_sigma=round(float(b), 3),
                 w0w1_sigma=round(float(max(c, 0.01)), 3), p_best=float(p[i, j]), p_near=float(p[i] @ NEAR[j]))
            for i, (j, a, b, c) in enumerate(zip(k, st, se, sw))]

def write(rows, ids, path, sig=True):
    f = ["id", "theta", "eps", "w0w1"] + (["theta_sigma", "eps_sigma", "w0w1_sigma"] if sig else [])
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(f)
        for pid, r in zip(ids, rows):
            w.writerow([pid] + [r[k] for k in f[1:]])

def load_split(split):
    ids = ch.pseudo_ids(split); X = []
    for pid in ids:
        pe = ch.load_pseudo(pid, split); X.append(prep_map(pe["didv"], pe["bias"], pe["gate"]))
    return ids, np.stack(X)

if __name__ == "__main__":
    ms = load_models(); print(len(ms), "models")
    res = {}
    # 1) official dev split
    ids, X = load_split("dev"); p = posterior(ms, X); np.save(f"{OUT}/predictions/cnn_dev_posterior.npy", p)
    for rule in ("near", "map"):
        rows = decide(p, rule); path = f"{OUT}/predictions/cnn_{rule}_dev.csv"; write(rows, ids, path)
        if rule == "map":
            write(rows, ids, f"{OUT}/predictions/submission_dev.csv")
        r = S.score(S._read(path), ch.dev_answers()); print("dev", rule); print(S.report(r)); res[f"dev_{rule}"] = r
    # 2) synthetic held-out set (same generator, independent seed): 6000 items, 2000 per level
    V = np.load(f"{OUT}/cache/sim/val.npz"); pv = posterior(ms, V["X"]); lv = np.array(["easy", "medium", "hard"])[V["level"]]
    prof = np.array(["noisy-tip", "warm-broad", "miscalibrated", "mixed"])[V["profile"]]
    ans = {f"v{i}": dict(level=lv[i], theta=TH[y], eps=EP[y], w0w1=WW[y]) for i, y in enumerate(V["y"])}
    for rule in ("near", "map"):
        rows = decide(pv, rule); sub = {f"v{i}": {k: str(v) for k, v in r.items()} for i, r in enumerate(rows)}
        r = S.score(sub, ans); print("synthetic val", rule); print(S.report(r)); res[f"synval_{rule}"] = r
        if rule == "near":
            per_prof = {}
            for pr in np.unique(prof):
                s = prof == pr; per_prof[pr] = S.score({k: v for (k, v), m in zip(sub.items(), s) if m}, {k: v for (k, v), m in zip(ans.items(), s) if m})
            res["synval_near_by_profile"] = per_prof
    # 3) test submission
    ids_t, Xt = load_split("test"); pt = posterior(ms, Xt); np.save(f"{OUT}/predictions/cnn_test_posterior.npy", pt)
    write(decide(pt, "map"), ids_t, f"{OUT}/predictions/submission_test.csv")
    write(decide(pt, "map"), ids_t, f"{OUT}/predictions/submission_test_nosigma.csv", sig=False)
    json.dump(res, open(f"{OUT}/predictions/cnn_scores.json", "w"), indent=1, default=float)
    print("test rows", len(ids_t))
