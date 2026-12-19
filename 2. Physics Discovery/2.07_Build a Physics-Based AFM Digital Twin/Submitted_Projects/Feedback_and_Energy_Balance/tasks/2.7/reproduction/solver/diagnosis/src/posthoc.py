"""POST-HOC descriptive analysis of the finished unseen run (nothing here changes the rule or the verdict). SIMULATED."""
import sys, os, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, devlib, diag, cases, evaluate
ev = json.load(open(os.path.join(devlib.R, "unseen_eval.json")))
T = evaluate.TUNED
dev = evaluate.load_full(T["dev_dir"], T["dev_seeds"]); te = evaluate.load_full("unseen", [900000, 900020])
yd, yt = devlib.labels(dev), devlib.labels(te)
out = {}
# 1. ours with the TRUE cause (upper bound for the diagnosis step; menu actions fixed by dev)
for tag, rows in (("dev", dev), ("unseen", te)):
    y = devlib.labels(rows); acts = [T["actions"][c] for c in y]
    e = np.array([r["outcomes"][a]["err_h"] for r, a in zip(rows, acts)]); e0 = np.array([r["outcomes"]["none"]["err_h"] for r in rows])
    fp = np.array([r["outcomes"][a]["fpk_rel"] for r, a in zip(rows, acts)]); ce = np.array([2*r["ref"]["fpk_rel"] for r in rows])
    hb = np.array([r["outcomes"][T["hand_rule"]]["err_h"] for r in rows])
    out["true_cause_advice_" + tag] = dict(mean_ln_vs_do_nothing=float(np.mean(np.log(e/e0))), mean_ln_vs_hand=float(np.mean(np.log(e/hb))), violation=float(np.mean(fp > ce)),
        per_cause_ln_vs_do_nothing={c: float(np.mean(np.log(e/e0)[y == c])) for c in cases.CAUSES})
# 2. feature shift of the 'none' class dev -> unseen (median, robust set)
cols = diag.FEATURE_SETS[T["feature_set"]]; Xd = devlib.matrix(dev, cols); Xt = devlib.matrix(te, cols)
sh = {}
for j, f in enumerate(cols):
    a = Xd[yd == "none", j]; b = Xt[yt == "none", j]; s = np.std(a)+1e-9
    sh[f] = dict(dev_median=float(np.median(a)), unseen_median=float(np.median(b)), shift_in_dev_sd=float((np.median(b)-np.median(a))/s))
out["none_feature_shift"] = dict(sorted(sh.items(), key=lambda kv: -abs(kv[1]["shift_in_dev_sd"])))
# 3. accuracy by unseen family
fam = np.array([cases.draw_case(r["seed"], "unseen", r["cause"])["family"] for r in te])
m = evaluate.MODELS[T["classifier"]]().fit(Xd, yd); pred = m.predict(Xt)
out["acc_by_family"] = {f: float(np.mean(pred[fam == f] == yt[fam == f])) for f in np.unique(fam)}
out["none_recall_by_family"] = {f: float(np.mean(pred[(fam == f) & (yt == "none")] == "none")) for f in np.unique(fam)}
# 4. dev out-of-sample reminder
out["dev_report_chosen"] = T["classifier_report"][T["feature_set"] + "/" + T["classifier"]]
# 5. misdiagnosed cases: how often the wrong advice is harmful (>20% worse than do nothing) or violates the ceiling
acts = [T["actions"][p] for p in pred]
e = np.array([r["outcomes"][a]["err_h"] for r, a in zip(te, acts)]); e0 = np.array([r["outcomes"]["none"]["err_h"] for r in te])
fp = np.array([r["outcomes"][a]["fpk_rel"] for r, a in zip(te, acts)]); ce = np.array([2*r["ref"]["fpk_rel"] for r in te])
wrong = pred != yt
out["misdiagnosed"] = dict(n=int(wrong.sum()), harmful_height_gt20pct_worse=int(np.sum(wrong & (e > 1.2*e0))), force_violations=int(np.sum(wrong & (fp > ce))),
    helpful_anyway_gt20pct_better=int(np.sum(wrong & (e < e0/1.2))))
# 6. scan time: cases advised to slow down
out["time"] = dict(frac_advised_slow=float(np.mean([a == "speed_x0.5" for a in acts])))
json.dump(out, open(os.path.join(devlib.R, "posthoc.json"), "w"), indent=1)
print(json.dumps(out, indent=1)[:6000])
