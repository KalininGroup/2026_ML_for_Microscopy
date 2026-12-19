"""3.19 decision trace through the kit's Replay API (labels are never given to the policy).
Sequential policy per held-out ROI, models trained on the 2 training specimens only:
  1. request bse_low  (always charged)            2. request se_low (cheap complementary view)
  3. estimate = mean(bse_low,se_low x logreg,gbm); risk = std over those 4 predictions
  4. if risk <= tau: ACCEPT.  else request bse_high + se_high, re-estimate with all views;
     if risk (cheap views) is still > tau -> flag UNRELIABLE (abstain), else accept.
tau = median risk of the INNER folds of that outer fold (train on one training specimen, predict the other): never the held-out specimen.
Evaluation afterwards: error pp, wrong stop = accepted with error > 5 pp."""
import numpy as np, json, sys, csv
sys.path.insert(0, "c3p19")
import seg
from reliable_sem.core import Dataset, Replay

TOL = 5.0
def trace(verbose=True):
    D = Dataset(seg.DATA); P = json.load(open("c3p19/perview.json")); rows = []
    specs = sorted({r["specimen"] for r in D.regions})
    for held, train, test in D.folds():
        models = {}
        for v in ("bse_low", "se_low", "bse_high", "se_high"):
            X, y = seg.sample(train, D, (v,))
            models[v] = {k: seg.make_model(k).fit(X, y) for k in ("logreg", "gbm")}
        inner = P["inner"][held]
        tau = float(np.median([np.std([inner[f"{v}|{k}"][r] for v in ("bse_low", "se_low") for k in ("logreg", "gbm")])
                               for r in inner["bse_low|logreg"]]))
        for region in test:
            rp = Replay(region, D.image); steps = []
            def pred(view):
                obs = rp.request(view)
                return {k: float(seg.predict_frac(models[view][k], {view: obs.image}, (view,))[0]) for k in ("logreg", "gbm")}, obs.accumulated_cost
            pb, c1 = pred("bse_low"); steps.append(("bse_low", c1, float(np.mean(list(pb.values())))))
            ps, c2 = pred("se_low"); cheap = [pb["logreg"], pb["gbm"], ps["logreg"], ps["gbm"]]
            est = float(np.mean(cheap)); risk = float(np.std(cheap)); steps.append(("se_low", c2, est))
            decision = "ACCEPT"
            if risk > tau:
                ph, _ = pred("bse_high"); pS, c4 = pred("se_high")
                est = float(np.mean(cheap + list(ph.values()) + list(pS.values()))); steps.append(("bse_high+se_high", c4, est))
                decision = "UNRELIABLE"   # risk is judged on the cheap views, which do not change after the upgrade, so it stays > tau
            truth = float(D.label(region["roi"]).mean()); err = abs(est - truth) * 100
            rows.append(dict(specimen=held, roi=region["roi"], requested=" > ".join(rp.requested), cost=rp.cost, tau=round(tau, 4),
                             risk=round(risk, 4), estimate=round(est, 4), decision=decision, truth=round(truth, 4), err_pp=round(err, 2),
                             wrong_stop=int(decision == "ACCEPT" and err > TOL),
                             upgraded_helped=(round(abs(steps[-2][2] - truth) * 100 - err, 2) if len(steps) == 3 else None)))
    return rows

def summarize(rows):
    acc = [r for r in rows if r["decision"] == "ACCEPT"]; sp = sorted({r["specimen"] for r in rows})
    macro = lambda sel: float(np.mean([np.mean([r["err_pp"] for r in sel if r["specimen"] == s]) for s in sp if any(r["specimen"] == s for r in sel)])) if sel else None
    return dict(n=len(rows), coverage=len(acc) / len(rows), mae_all=macro(rows), mae_accepted=macro(acc), wrong_stops=int(sum(r["wrong_stop"] for r in rows)),
                wrong_stop_rate_of_accepted=(sum(r["wrong_stop"] for r in acc) / len(acc)) if acc else None,
                mean_cost=float(np.mean([r["cost"] for r in rows])), n_upgraded=sum("high" in r["requested"] for r in rows))

if __name__ == "__main__":
    rows = trace()
    with open("c3p19/decision_trace.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)
    print(json.dumps(summarize(rows), indent=1))
