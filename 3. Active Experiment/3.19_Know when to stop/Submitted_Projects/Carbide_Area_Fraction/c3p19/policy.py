"""3.19 policies on cached per-view LOSO predictions (c3p19/perview.json).  python c3p19/policy.py
Protocol (docs/evaluation.md): macro-average over 3 held-out specimens, cost = sum(dwell_us)*1048576 over distinct acquired views,
random comparator = same number of upgrades, seeds 0-19.  Estimator choice uses INNER folds only (train on 1 specimen, test the other training one)."""
import numpy as np, json, sys
sys.path.insert(0, "c3p19")
from reliable_sem.core import Dataset
import seg

P = json.load(open("c3p19/perview.json")); D = Dataset(seg.DATA)
TRUTH, SPEC = P["truth"], P["spec"]; ROIS = list(TRUTH); SPECS = sorted(set(SPEC.values()))
DW = {r["roi"]: {v: r["views"][v]["dwell_s"] * 1e6 for v in r["views"]} for r in D.regions}
PIX = 1024 * 1024
def cost(roi, views): return sum(DW[roi][v] for v in views) * PIX

# estimators: (views, kinds) -> mean of per-(view,kind) soft fractions
EST = {
    "bse_low/lr": (["bse_low"], ["logreg"]), "bse_low/gbm": (["bse_low"], ["gbm"]),
    "se_low/lr": (["se_low"], ["logreg"]), "se_low/gbm": (["se_low"], ["gbm"]),
    "low2/lr": (["bse_low", "se_low"], ["logreg"]), "low2/gbm": (["bse_low", "se_low"], ["gbm"]), "low2/both": (["bse_low", "se_low"], ["logreg", "gbm"]),
    "bse_high/gbm": (["bse_high"], ["gbm"]), "all4/lr": (["bse_low", "se_low", "bse_high", "se_high"], ["logreg"]),
    "all4/both": (["bse_low", "se_low", "bse_high", "se_high"], ["logreg", "gbm"]),
}
def est(name, roi, src):
    vs, ks = EST[name]; return float(np.mean([src[f"{v}|{k}"][roi] for v in vs for k in ks]))
def disagree(roi, src, kinds=("logreg", "gbm")):  # spread among cheap views and models
    return float(np.std([src[f"{v}|{k}"][roi] for v in ("bse_low", "se_low") for k in kinds]))

def macro(errs_by_spec): return float(np.mean([np.mean(v) for v in errs_by_spec.values()]))
def train_mean(held): return float(np.mean([TRUTH[r] for r in ROIS if SPEC[r] != held]))

def outer_src(): return P["outer"]
def inner_mae(held, name):
    src = P["inner"][held]; return float(np.mean([abs(est(name, r, src) - TRUTH[r]) for r in src["bse_low|logreg"]]))

print("== fixed estimators (macro MAE pp over 3 held-out specimens; cost = mean proxy per ROI)")
res = {}
for name, (vs, ks) in EST.items():
    es = {s: [abs(est(name, r, outer_src()) - TRUTH[r]) * 100 for r in ROIS if SPEC[r] == s] for s in SPECS}
    c = np.mean([cost(r, vs) for r in ROIS]); res[name] = macro(es)
    print(f"{name:14s} MAE {res[name]:6.2f}  per-spec {[round(np.mean(es[s]),1) for s in SPECS]}  cost {c:,.0f}")
tm = {s: [abs(train_mean(s) - TRUTH[r]) * 100 for r in ROIS if SPEC[r] == s] for s in SPECS}
print("training_mean  MAE %.2f per-spec %s" % (macro(tm), [round(np.mean(tm[s]), 1) for s in SPECS]))

print("\n== nested selection: per outer specimen choose the estimator with lowest INNER MAE")
sel = {}; es = {}
for held in SPECS:
    best = min(EST, key=lambda n: inner_mae(held, n)); sel[held] = best
    es[held] = [abs(est(best, r, outer_src()) - TRUTH[r]) * 100 for r in ROIS if SPEC[r] == held]
print("selected", sel, "-> outer macro MAE %.2f" % macro(es), [round(np.mean(es[s]), 1) for s in SPECS])

# --- policies: base estimator vs upgraded estimator, ranking by disagreement (risk), vs random with equal #upgrades
BASE, UP = "low2/both", "all4/both"
print(f"\n== upgrade policy: base={BASE} (cost low+se_low), upgrade={UP} (adds both high views); risk = std over cheap views x models")
def run_policy(order_fn, k_frac, seed=None):
    errs = {}; costs = []
    for s in SPECS:
        rois = [r for r in ROIS if SPEC[r] == s]; k = int(round(k_frac * len(rois)))
        if order_fn == "random": order = list(np.random.default_rng(1000 * seed + SPECS.index(s)).permutation(rois))
        else: order = sorted(rois, key=lambda r: -disagree(r, outer_src()))
        up = set(order[:k]); e = []
        for r in rois:
            n = UP if r in up else BASE; e.append(abs(est(n, r, outer_src()) - TRUTH[r]) * 100)
            costs.append(cost(r, EST[n][0]))
        errs[s] = e
    return macro(errs), float(np.mean(costs))
for kf in (0, .25, .5, .75, 1.0):
    g = run_policy("gate", kf); rs = [run_policy("random", kf, sd) for sd in range(20)]
    print(f"upgrade {kf:4.2f}: gate MAE {g[0]:6.2f} cost {g[1]:>11,.0f} | random MAE mean {np.mean([x[0] for x in rs]):6.2f} (min {min(x[0] for x in rs):.2f} max {max(x[0] for x in rs):.2f})")

print("\n== abstention on the cheap-view estimator (accept lowest-risk fraction), conditional MAE vs coverage")
for cov in (1.0, .75, .5, .25):
    gate_e, rnd_e = [], []
    for s in SPECS:
        rois = sorted([r for r in ROIS if SPEC[r] == s], key=lambda r: disagree(r, outer_src())); k = max(1, int(round(cov * len(rois))))
        gate_e.append(np.mean([abs(est(BASE, r, outer_src()) - TRUTH[r]) * 100 for r in rois[:k]]))
        rnd_e.append(np.mean([abs(est(BASE, r, outer_src()) - TRUTH[r]) * 100 for r in rois]))
    print(f"coverage {cov:4.2f}: gate-accepted MAE {np.mean(gate_e):6.2f}  accept-all MAE {np.mean(rnd_e):6.2f}")
rho = np.corrcoef([disagree(r, outer_src()) for r in ROIS], [abs(est(BASE, r, outer_src()) - TRUTH[r]) for r in ROIS])[0, 1]
print("corr(risk, |error|) over 12 ROIs: %.2f" % rho)
