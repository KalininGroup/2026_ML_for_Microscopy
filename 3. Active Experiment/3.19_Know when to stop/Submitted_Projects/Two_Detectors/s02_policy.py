# Sequential "know when to stop" policy, evaluated specimen-held-out with the starter's cost rule.
# Step 1: low-dwell BSE is always acquired. Step 2: low-dwell SE is requested next (it costs the same
# as low BSE, 1/20-1/33 of a high-dwell frame). If the two single-detector estimates agree within
# TAU, the joint BSE+SE estimate is accepted. If they disagree, the policy either
#   "abstain": stops and flags the region, or
#   "upgrade": requests high-dwell BSE, accepts if the new estimate agrees with step 2 within TAU,
#              and otherwise abstains.
# The branch and TAU are chosen on the training specimens only (inner cross-fit), with a rule fixed
# in advance: lowest inner accepted-region MAE among settings that accept at least MIN_COVERAGE.
import json
import numpy as np

# --- settings ---
PRED = "results/predictions.json"
INDEX = "data/processed/index.json"
OUT = "results/policy_results.json"
TOL = 0.05                    # 5 percentage points, the starter's error tolerance
TAU_GRID = list(np.round(np.arange(0.01, 0.301, 0.01), 3))
RANDOM_SEEDS = list(range(20))
MIN_COVERAGE = 0.5            # operating-point rule (see header)
BRANCHES = ["abstain", "upgrade"]
UPGRADE_FRACTION = 0.5        # starter's default budget for the random/quality-gate controls

pred = json.load(open(PRED))
regions = json.load(open(INDEX))["regions"]
spec_of = {r["roi"]: r["specimen"] for r in regions}
specimens = sorted(set(spec_of.values()))
npix = {r["roi"]: r["crop_yxhw"][2] * r["crop_yxhw"][3] for r in regions}
dwell = {r["roi"]: {v: float(d["dwell_s"]) for v, d in r["views"].items()} for r in regions}
truth = {r["roi"]: float(np.load("data/processed/labels/" + r["roi"] + ".npy").mean())
         for r in regions}

# --- run the policy for one TAU on a list of (fold key, roi) and return per-roi outcomes ---
# (written as a loop over all requested evaluations so that no function is needed)
evals = []   # each: (purpose, outer, inner, tau)
for outer in specimens:
    for inner in specimens:
        if inner != outer:
            for tau in TAU_GRID:
                for br in BRANCHES:
                    evals.append(("inner", outer, inner, tau, br))
    for tau in TAU_GRID:
        for br in BRANCHES:
            evals.append(("outer", outer, "-", tau, br))

outcome = {}
for (purpose, outer, inner, tau, br) in evals:
    test_spec = inner if purpose == "inner" else outer
    rows = []
    for roi in [r for r in spec_of if spec_of[r] == test_spec]:
        key = "%s|%s|%%s|%s" % (outer, inner, roi)
        f_bl = pred[key % "bse_low"]["fraction"]
        f_sl = pred[key % "se_low"]["fraction"]
        f_b = pred[key % "bse_low+se_low"]["fraction"]
        f_c = pred[key % "bse_low+se_low+bse_high"]["fraction"]
        views = ["bse_low", "se_low"]
        if abs(f_bl - f_sl) <= tau:
            est, decision = f_b, "accept@2"
        elif br == "abstain":
            est, decision = f_b, "abstain"
        else:
            views.append("bse_high")
            if abs(f_c - f_b) <= tau:
                est, decision = f_c, "accept@3"
            else:
                est, decision = f_c, "abstain"
        cost = sum(dwell[roi][v] * 1e6 * npix[roi] for v in views)
        rows.append({"roi": roi, "estimate": est, "truth": truth[roi],
                     "error": abs(est - truth[roi]), "decision": decision,
                     "views": views, "cost": cost})
    outcome[(purpose, outer, inner, tau, br)] = rows

# --- choose branch and TAU per outer fold from the inner folds only ---
chosen = {}
for outer in specimens:
    best = None
    for br in BRANCHES:
        for tau in TAU_GRID:
            rows = []
            for inner in specimens:
                if inner != outer:
                    rows += outcome[("inner", outer, inner, tau, br)]
            acc = [r for r in rows if r["decision"] != "abstain"]
            cov = len(acc) / len(rows)
            if cov < MIN_COVERAGE:
                continue
            mae = float(np.mean([r["error"] for r in acc]))
            if best is None or mae < best[2] - 1e-12:
                best = (br, float(tau), mae)
    chosen[outer] = best[:2]
print("chosen tau per held-out specimen:", chosen)

# --- evaluate our policy and controls on the held-out specimens ---
methods = {}
for outer in specimens:
    br, tau = chosen[outer]
    test = [r for r in spec_of if spec_of[r] == outer]
    rows = outcome[("outer", outer, "-", tau, br)]
    methods.setdefault("ours: agree-or-upgrade (abstain)", {})[outer] = rows
    forced = []
    for r in rows:
        r2 = dict(r)
        r2["decision"] = "accept" if r["decision"] != "abstain" else "flagged"
        forced.append(r2)
    methods.setdefault("ours: agree-or-upgrade (forced)", {})[outer] = forced
    # post-hoc variant (added after seeing the held-out AsCast failure, so reported separately):
    # also abstain when the estimate is physically implausible for this alloy, i.e. outside
    # [0.5 x smallest, 1.5 x largest] carbide fraction of the training regions
    tr_f = [truth[r] for r in spec_of if spec_of[r] != outer]
    lo_f, hi_f = 0.5 * min(tr_f), 1.5 * max(tr_f)
    gated = []
    for r in rows:
        r2 = dict(r)
        if r2["decision"] != "abstain" and not (lo_f <= r2["estimate"] <= hi_f):
            r2["decision"] = "abstain"
        gated.append(r2)
    methods.setdefault("post-hoc: + plausibility gate (abstain)", {})[outer] = gated
    # fixed acquisitions with the same predictor
    fixed = {"ours model: BSE-low only": ["bse_low"],
             "ours model: BSE-low + SE-low": ["bse_low", "se_low"],
             "ours model: BSE-low + SE-low + BSE-high": ["bse_low", "se_low", "bse_high"],
             "ours model: all four views": ["bse_low", "se_low", "bse_high", "se_high"]}
    combo_name = {1: "bse_low", 2: "bse_low+se_low", 3: "bse_low+se_low+bse_high", 4: "all"}
    for name, views in fixed.items():
        rr = []
        for roi in test:
            est = pred["%s|-|%s|%s" % (outer, combo_name[len(views)], roi)]["fraction"]
            cost = sum(dwell[roi][v] * 1e6 * npix[roi] for v in views)
            rr.append({"roi": roi, "estimate": est, "truth": truth[roi],
                       "error": abs(est - truth[roi]), "decision": "accept",
                       "views": views, "cost": cost})
        methods.setdefault(name, {})[outer] = rr
    # training-mean control (no image information)
    tm = float(np.mean([truth[r] for r in spec_of if spec_of[r] != outer]))
    rr = []
    for roi in test:
        cost = dwell[roi]["bse_low"] * 1e6 * npix[roi]
        rr.append({"roi": roi, "estimate": tm, "truth": truth[roi], "error": abs(tm - truth[roi]),
                   "decision": "accept", "views": ["bse_low"], "cost": cost})
    methods.setdefault("training mean", {})[outer] = rr
    # random upgrades from BSE-low to BSE-low+BSE-high, equal budget, 20 seeds
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        n_up = int(round(UPGRADE_FRACTION * len(test)))
        up = set(rng.choice(test, n_up, replace=False))
        rr = []
        for roi in test:
            views = ["bse_low", "bse_high"] if roi in up else ["bse_low"]
            cname = "bse_low+bse_high" if roi in up else "bse_low"
            est = pred["%s|-|%s|%s" % (outer, cname, roi)]["fraction"]
            cost = sum(dwell[roi][v] * 1e6 * npix[roi] for v in views)
            rr.append({"roi": roi, "estimate": est, "truth": truth[roi],
                       "error": abs(est - truth[roi]), "decision": "accept",
                       "views": views, "cost": cost})
        methods.setdefault("ours model: random BSE-high upgrade, seed %d" % seed, {})[outer] = rr

# --- metrics: average ROIs inside a specimen, then macro-average over specimens ---
table = {}
for name, folds in methods.items():
    mae_all, mae_acc, cov, cost, wrong_acc, wrong_all = [], [], [], [], [], []
    for outer in specimens:
        rows = folds[outer]
        acc = [r for r in rows if r["decision"] in ("accept", "accept@2", "accept@3", "flagged")]
        mae_all.append(100 * np.mean([r["error"] for r in rows]))
        cov.append(len(acc) / len(rows))
        cost.append(np.mean([r["cost"] for r in rows]))
        acc = [r for r in acc if r["decision"] != "flagged"]
        if acc:
            mae_acc.append(100 * np.mean([r["error"] for r in acc]))
            wrong_acc.append(np.mean([r["error"] > TOL for r in acc]))
        wrong_all.append(np.sum([r["error"] > TOL for r in acc]) / len(rows))
    table[name] = {
        "mae_all_pp": float(np.mean(mae_all)),
        "coverage": float(np.mean(cov)),
        "mae_accepted_pp": float(np.mean(mae_acc)) if mae_acc else None,
        "wrong_stop_of_accepted": float(np.mean(wrong_acc)) if wrong_acc else None,
        "wrong_stop_of_all": float(np.mean(wrong_all)),
        "mean_cost": float(np.mean(cost)),
        "per_specimen_mae_pp": dict(zip(specimens, [float(x) for x in mae_all])),
        "per_specimen_coverage": dict(zip(specimens, [float(x) for x in cov])),
    }

rand = [v for k, v in table.items() if k.startswith("ours model: random")]
table["ours model: random BSE-high upgrade (20 seeds)"] = {
    "mae_all_pp": float(np.mean([r["mae_all_pp"] for r in rand])),
    "mae_all_pp_sd": float(np.std([r["mae_all_pp"] for r in rand])),
    "coverage": 1.0, "mean_cost": float(np.mean([r["mean_cost"] for r in rand])),
    "wrong_stop_of_all": float(np.mean([r["wrong_stop_of_all"] for r in rand])),
}
for k in [k for k in table if k.startswith("ours model: random BSE-high upgrade, seed")]:
    del table[k]

# --- the whole TAU sweep on the held-out specimens (for the trade-off plot, not for choosing) ---
sweep = []
for tau in TAU_GRID:
  for br in BRANCHES:
    covs, maes, costs, wr = [], [], [], []
    for outer in specimens:
        rows = outcome[("outer", outer, "-", tau, br)]
        acc = [r for r in rows if r["decision"] != "abstain"]
        covs.append(len(acc) / len(rows))
        maes.append(100 * np.mean([r["error"] for r in acc]) if acc else np.nan)
        costs.append(np.mean([r["cost"] for r in rows]))
        wr.append(np.sum([r["error"] > TOL for r in acc]) / len(rows))
    sweep.append({"tau": tau, "branch": br, "coverage": float(np.mean(covs)),
                  "mae_accepted_pp": float(np.nanmean(maes)) if not np.all(np.isnan(maes)) else None,
                  "mean_cost": float(np.mean(costs)), "wrong_stop_of_all": float(np.mean(wr))})

json.dump({"chosen_tau": chosen, "table": table, "sweep": sweep,
           "decisions": {o: outcome[("outer", o, "-", chosen[o][1], chosen[o][0])]
                         for o in specimens}},
          open(OUT, "w"), indent=1)
for name, m in table.items():
    print("%-48s MAE %5.2f pp  coverage %.2f  acc-MAE %s  wrong/all %.2f  cost %.2e"
          % (name, m["mae_all_pp"], m["coverage"],
             "%.2f" % m["mae_accepted_pp"] if m.get("mae_accepted_pp") is not None else "  -  ",
             m["wrong_stop_of_all"], m["mean_cost"]))
