"""Post-hoc stop rules on the saved v2 tables (no retraining, no new model outputs).

Both rules decide from label-free quantities of the held-out region (its bound) and from
training-only calibration rows of the same outer fold. Held-out labels are used only to
score the decisions afterwards. Written after the v2 results were seen: post-hoc.

1. early_abstain@tol: accept when bound <= tol. Otherwise predict the bound that each
   remaining step of the learned view order would reach, as the current bound times the
   median ratio of those two bounds in the fold's training rows. If no remaining step is
   predicted to reach tol, abstain now instead of paying for views that will not help.
2. one_se: always report a number. Use the cheapest view set whose training
   cross-specimen error is within one standard error of the best set (Breiman's 1-SE
   rule), chosen per fold before looking at the held-out specimen.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent / "results_v2"
START = "bse_low"


def key(views):
    order = ["bse_low", "bse_high", "se_low", "se_high"]
    return "+".join(v for v in order if v in views)


def main():
    held = pd.read_csv(RES / "heldout_viewset_table.csv")
    train = pd.read_csv(RES / "crossfit_training.csv")
    train["abs_pp"] = train.err.abs() * (100 if train.err.abs().max() <= 1 else 1)
    summ = json.loads((RES / "summary.json").read_text())
    tol0 = summ["tolerance_pp"]
    orders = summ["diagnostics"]["folds"] if "folds" in summ["diagnostics"] else None
    if orders is None:  # the learned order was the same in every fold
        orders = {s: ["se_low", "se_high", "bse_high"] for s in held.specimen.unique()}
    else:
        orders = {f["held_out"]: f["order"] for f in orders}

    out = {}
    # ---- rule 1: early abstention -------------------------------------------------
    for tol in [5, 7.5, 10, 15, 20, 30]:
        rows = []
        for roi, g in held.groupby("roi"):
            spec = g.specimen.iloc[0]
            tr = train[train.outer_fold == spec].pivot_table(
                index="roi", columns="views", values="bound_pp")
            path = [(START,)]
            for v in orders[spec]:
                path.append((*path[-1], v))
            path = [key(p) for p in path]
            tab = g.set_index("views")
            cost, decided = 0.0, None
            for i, s in enumerate(path):
                r = tab.loc[s]
                cost = r.cost
                if r.bound_pp <= tol:
                    decided = (s, True)
                    break
                later = path[i + 1:]
                pred = [r.bound_pp * np.median(tr[t] / tr[s]) for t in later]
                if not later or min(pred) > tol:
                    decided = (s, False)
                    break
            s, acc = decided
            r = tab.loc[s]
            rows.append(dict(roi=roi, views=s, accepted=acc, err=r.error_pp, cost=cost))
        d = pd.DataFrame(rows)
        a = d[d.accepted]
        out[f"early_abstain@{tol}"] = dict(
            coverage=len(a) / len(d), mae_pp=float(a.err.mean()) if len(a) else None,
            wrong_accepts=int((a.err > tol0).sum()), cost_proxy=float(d.cost.mean()))

    # ---- rule 2: one-standard-error view set (forced estimate) -----------------------
    rows, chosen = [], {}
    for spec, g in held.groupby("specimen"):
        tr = train[(train.outer_fold == spec) & (train.kind == "cross_specimen")]
        stats = tr.groupby("views").abs_pp.agg(["mean", "sem"])
        cost = g.groupby("views").cost.mean()
        best = stats["mean"].idxmin()
        ok = stats.index[stats["mean"] <= stats.loc[best, "mean"] + stats.loc[best, "sem"]]
        pick = min(ok, key=lambda s: cost[s])
        chosen[spec] = pick
        rows.append(g[g.views == pick])
    d = pd.concat(rows)
    out["one_se"] = dict(chosen=chosen, coverage=1.0, mae_pp=float(d.error_pp.mean()),
                         wrong_accepts=int((d.error_pp > tol0).sum()),
                         cost_proxy=float(d.cost.mean()))

    (RES / "stop_rules_posthoc.json").write_text(json.dumps(out, indent=2))
    for k, v in out.items():
        print(f"{k:22s}", {a: (round(b, 3) if isinstance(b, float) else b)
                            for a, b in v.items()})


if __name__ == "__main__":
    main()
