"""v4 decision layer on a seed ensemble (V4_PLAN.md, defaults fixed before any v4 run).

Post-hoc. Inputs are per-seed run folders from evaluate_v3.py; only the training
cross-fit rows of each outer fold are used to fit anything. Held-out labels only score.

1. Specimen-aware error model. For an ensemble measurement with seed SD u (pp):
       e = b_specimen + s * u * eps,   b ~ N(0, tau^2),  eps ~ N(0, 1)
   fitted on the fold's cross-specimen rows (a model trained on one training specimen
   measuring the other), on a grid over (tau, s) with tau ~ HalfNormal(S_TAU) and a
   log-uniform prior on s. Rows of the same target specimen share b, so the likelihood
   is exact Gaussian with covariance tau^2 11' + diag(s^2 u^2). (The plan named a
   Student-t eps; the Gaussian keeps the marginal exact and is what is run.)
   For a region of the new specimen: p_good = P(|e| <= tol), mixed over the posterior.
   Accept when p_good >= 1 - A/W.
2. Exact dynamic program over the 8 view subsets (BSE low always held). Terminal loss
   min(W (1 - p_good), A); buying view v costs LAMBDA * c_v (c in units of the region's
   BSE-low cost). The u after buying a view is uncertain: the expected loss averages
   over the training regions' ratios u(S + v) / u(S), so a view keeps its option value;
   once bought, the measured u is used.
3. Specimen-level conformal bound: R_g = max_i |e_i| / u_i over target specimen g's rows,
   bound = u * max_g R_g, valid at level K/(K+1) = 2/3 for all regions of a new specimen
   if specimens are exchangeable (Dunn, Wasserman & Ramdas 2023 construction).
   Conformal selection (Jin & Candes 2023): BH at Q on conformal p-values for
   "|e| > tol", calibrated on the cross-specimen rows of the same view set.

  python decision_v4.py RUN_DIR [RUN_DIR ...] --out OUT_DIR [--tag NAME]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

# Defaults from V4_PLAN.md (fixed before any v4 result).
S_TAU = 4.0            # pp, HalfNormal scale of the specimen bias SD
A_OVER_W = 0.2         # abstain cost / wrong-stop cost  -> accept if p_good >= 0.8
Q_BH = 0.2
TOLS = (5.0, 7.5, 10.0)
LAMBDAS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1)
U_MIN = 0.5            # pp, floor on the seed SD (5 seeds can agree by chance)
TAU_GRID = np.linspace(0.0, 25.0, 101)
S_GRID = np.exp(np.linspace(np.log(0.25), np.log(20.0), 80))
BL = "bse_low"
EXTRA = ("se_low", "bse_high", "se_high")
ALL4 = "bse_low+bse_high+se_low+se_high"


def canon(views):
    order = ("bse_low", "bse_high", "se_low", "se_high")
    return "+".join(v for v in order if v in views)


SUBSETS = [canon((BL, *c)) for k in range(4) for c in combinations(EXTRA, k)]


# ------------------------------------------------------------------ data ----


def load(run_dirs):
    """Ensemble tables. test[fold][roi][vs] = dict(f, u, ref, cost); train[fold][kind]
    = list of dict(roi, target, vs, f, u, truth), f/u/ref in pp."""
    test = defaultdict(lambda: defaultdict(dict))
    tr = defaultdict(list)
    T = defaultdict(list)
    for d in run_dirs:
        for r in csv.DictReader(open(Path(d) / "heldout_viewset_table.csv")):
            T[(r["specimen"], r["roi"], r["views"])].append(
                (100 * float(r["fraction"]), 100 * float(r["ref"]), float(r["cost"])))
        for r in csv.DictReader(open(Path(d) / "crossfit_training.csv")):
            tr[(r["outer_fold"], r["kind"], r["roi"], r["views"])].append(
                (100 * float(r["fraction"]), 100 * float(r["truth"])))
    for (spec, roi, vs), x in T.items():
        f = np.array([a for a, _, _ in x])
        test[spec][roi][vs] = dict(f=f.mean(), u=max(f.std(), U_MIN), ref=x[0][1],
                                   cost=x[0][2], n=len(f))
    train = defaultdict(lambda: defaultdict(list))
    for (fold, kind, roi, vs), x in tr.items():
        f = np.array([a for a, _ in x])
        train[fold][kind].append(dict(roi=roi, target=roi.rsplit("_", 2)[0], vs=vs,
                                      f=f.mean(), u=max(f.std(), U_MIN), truth=x[0][1]))
    return test, train


# ------------------------------------------------------- 1. error model ----


class ErrorModel:
    def __init__(self, rows, s_tau=S_TAU, bias_scale=1.0):
        self.bias_scale = bias_scale  # v9 (V9_PLAN.md): scales the bias SD in p_good only
        groups = defaultdict(list)
        for r in rows:
            groups[r["target"]].append((r["f"] - r["truth"], r["u"]))
        logp = np.zeros((len(TAU_GRID), len(S_GRID)))
        for i, tau in enumerate(TAU_GRID):
            for j, s in enumerate(S_GRID):
                ll = 0.0
                for g in groups.values():
                    e = np.array([a for a, _ in g])
                    d = (s * np.array([b for _, b in g])) ** 2  # diagonal variances
                    # N(0, D + tau^2 11'): Sherman-Morrison inverse and determinant
                    dinv = 1 / d
                    c = 1 + tau ** 2 * dinv.sum()
                    quad = (e ** 2 * dinv).sum() - tau ** 2 * (e * dinv).sum() ** 2 / c
                    logdet = np.log(d).sum() + np.log(c)
                    ll += -0.5 * (quad + logdet + len(e) * np.log(2 * np.pi))
                logp[i, j] = ll - 0.5 * (tau / s_tau) ** 2  # HalfNormal; s log-uniform
        w = np.exp(logp - logp.max())
        self.w = w / w.sum()
        self.groups = {k: len(v) for k, v in groups.items()}
        self.tau_mean = float((self.w.sum(1) * TAU_GRID).sum())
        self.s_mean = float((self.w.sum(0) * S_GRID).sum())

    @lru_cache(maxsize=None)
    def p_good(self, u, tol):
        sd = np.sqrt((self.bias_scale * TAU_GRID[:, None]) ** 2 + (S_GRID[None, :] * u) ** 2)
        return float((self.w * (2 * norm.cdf(tol / sd) - 1)).sum())


# ---------------------------------------------------------------- 2. DP ----


def u_ratios(rows):
    """Training regions' ratios u(S + v) / u(S) for every one-view step."""
    by = defaultdict(dict)
    for r in rows:
        by[r["roi"]][r["vs"]] = r["u"]
    out = {}
    for a in SUBSETS:
        for v in EXTRA:
            if v not in a.split("+"):
                b = canon((*a.split("+"), v))
                out[(a, b)] = np.array([d[b] / d[a] for d in by.values() if a in d and b in d])
    return out


def dp_policy(table, model, ratios, tol, lam, a_over_w=A_OVER_W):
    """Walk one region: returns (final view set, accepted, cost, trace)."""
    S, trace = BL, []
    base = table[BL]["cost"]
    while True:
        u_now = table[S]["u"]

        memo = {}

        def V(vs, u):
            key = (vs, round(u, 2))
            if key in memo:
                return memo[key]
            best = (min(1 - model.p_good(round(u, 2), tol), a_over_w), None)
            for v in EXTRA:
                if v in vs.split("+"):
                    continue
                nxt = canon((*vs.split("+"), v))
                c = (table[nxt]["cost"] - table[vs]["cost"]) / base
                val = lam * c + np.mean([V(nxt, u * r)[0] for r in ratios[(vs, nxt)]])
                if val < best[0] - 1e-12:
                    best = (val, nxt)
            memo[key] = best
            return best

        val, nxt = V(S, u_now)
        p = model.p_good(u_now, tol)
        trace.append(dict(views=S, estimate_pp=round(table[S]["f"], 2), u_pp=round(u_now, 2),
                          p_good=round(p, 3), cost_x=round(table[S]["cost"] / base, 1),
                          action="buy " + "+".join(sorted(set(nxt.split("+")) - set(S.split("+"))))
                          if nxt else ("accept" if 1 - p <= a_over_w else "abstain")))
        if nxt is None:
            return S, 1 - p <= a_over_w, table[S]["cost"], trace
        S = nxt


# --------------------------------------------------------- 3. conformal ----


def group_conformal(rows):
    R = defaultdict(float)
    for r in rows:
        R[r["target"]] = max(R[r["target"]], abs(r["f"] - r["truth"]) / r["u"])
    return max(R.values()), dict(R)


def bh_select(cal_rows, test_items, tol, q=Q_BH):
    """Conformal selection of 'good' (|e| <= tol) test items; score = tol / u."""
    cal = [(tol / r["u"], abs(r["f"] - r["truth"]) > tol) for r in cal_rows]
    n = len(cal)
    pv = []
    for roi, d in test_items:
        g = tol / d["u"]
        pv.append(((1 + sum(1 for gi, bad in cal if bad and gi >= g)) / (n + 1), roi))
    pv.sort()
    m, k = len(pv), 0
    for i, (p, _) in enumerate(pv, 1):
        if p <= q * i / m:
            k = i
    return {roi for _, roi in pv[:k]}, {roi: p for p, roi in pv}


# ------------------------------------------------------------------ main ----


def macro(vals_by_spec):
    v = [np.mean(x) for x in vals_by_spec.values() if len(x)]
    return float(np.mean(v)) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="ensemble")
    a = ap.parse_args()
    test, train = load(a.runs)
    res = dict(runs=[str(p) for p in a.runs], defaults=dict(
        S_TAU=S_TAU, A_OVER_W=A_OVER_W, Q_BH=Q_BH, U_MIN=U_MIN, LAMBDAS=LAMBDAS), folds={})
    policy_rows, trace_rows, fixed_rows, risk_rows = [], [], [], []
    for spec in sorted(test):
        cs = train[spec]["cross_specimen"]
        assert cs and all(r["target"] != spec for r in cs), spec
        model = ErrorModel(cs)
        sens = {st: ErrorModel(cs, st).tau_mean for st in (2.0, 8.0)}
        ratios = u_ratios(cs)
        Rmax, R = group_conformal(cs)
        res["folds"][spec] = dict(tau_post_mean_pp=model.tau_mean, s_post_mean=model.s_mean,
                                  tau_post_mean_sensitivity=sens, rows_per_target=model.groups,
                                  conformal_R=R)
        for roi, tab in sorted(test[spec].items()):
            for vs in SUBSETS:
                d = tab[vs]
                err = abs(d["f"] - d["ref"])
                fixed_rows.append(dict(specimen=spec, roi=roi, views=vs, error_pp=err,
                                       u_pp=d["u"], cost=d["cost"],
                                       group_bound_pp=d["u"] * Rmax,
                                       **{f"p_good@{t}": model.p_good(d["u"], t) for t in TOLS}))
            for tol in TOLS:
                for lam in LAMBDAS:
                    vs, acc, cost, trace = dp_policy(tab, model, ratios, tol, lam)
                    policy_rows.append(dict(specimen=spec, roi=roi, tol=tol, lam=lam,
                                            views=vs, accepted=acc, cost=cost,
                                            error_pp=abs(tab[vs]["f"] - tab[vs]["ref"])))
                    if lam == 0.01:
                        trace_rows += [dict(roi=roi, tol=tol, step=i, **t)
                                       for i, t in enumerate(trace)]
        for tol in TOLS:
            for vs in ("bse_low+se_low", ALL4):
                cal = [r for r in cs if r["vs"] == vs]
                sel, pv = bh_select(cal, [(roi, test[spec][roi][vs])
                                          for roi in test[spec]], tol)
                for roi in test[spec]:
                    d = test[spec][roi][vs]
                    risk_rows.append(dict(specimen=spec, roi=roi, tol=tol, views=vs,
                                          bh_selected=roi in sel, p_value=pv[roi],
                                          error_pp=abs(d["f"] - d["ref"])))

    # ---- summaries
    def summarize_policy(rows):
        acc = defaultdict(list)
        wrong, cost, cov = defaultdict(list), defaultdict(list), defaultdict(list)
        for r in rows:
            s = r["specimen"]
            cov[s].append(r["accepted"])
            cost[s].append(r["cost"])
            if r["accepted"]:
                acc[s].append(r["error_pp"])
                wrong[s].append(r["error_pp"] > r["tol"])
        n_acc = sum(len(v) for v in acc.values())
        return dict(accepted=n_acc, coverage=n_acc / len(rows),
                    wrong_stops=int(sum(sum(v) for v in wrong.values())),
                    mae_accepted_macro=macro(acc),
                    accepted_per_specimen={s: len(acc[s]) for s in cov},
                    cost_mean=float(np.mean([r["cost"] for r in rows])))

    summ = {}
    for tol in TOLS:
        for lam in LAMBDAS:
            rows = [r for r in policy_rows if r["tol"] == tol and r["lam"] == lam]
            summ[f"dp tol={tol} lambda={lam}"] = summarize_policy(rows)
    fixed = defaultdict(list)
    for r in fixed_rows:
        fixed[r["views"]].append(r)
    calib = {}
    for vs, rows in fixed.items():
        e = np.array([r["error_pp"] for r in rows])
        calib[vs] = dict(
            mae=float(e.mean()),
            group_bound_coverage=float(np.mean(e <= [r["group_bound_pp"] for r in rows])),
            **{f"accept@{t}": dict(
                n=int(sum(r[f"p_good@{t}"] >= 1 - A_OVER_W for r in rows)),
                wrong=int(sum(r[f"p_good@{t}"] >= 1 - A_OVER_W and r["error_pp"] > t
                              for r in rows))) for t in TOLS})
    allfix = fixed_rows
    pg = np.array([r["p_good@5.0"] for r in allfix])
    good = np.array([r["error_pp"] <= 5.0 for r in allfix])
    res["calibration"] = dict(
        n=len(allfix), mean_p_good_at_5=float(pg.mean()), frac_good_at_5=float(good.mean()),
        spearman_u_vs_error=float(spearmanr([r["u_pp"] for r in allfix],
                                            [r["error_pp"] for r in allfix])[0]),
        group_bound_coverage_all=float(np.mean([r["error_pp"] <= r["group_bound_pp"]
                                                for r in allfix])))
    bh = {}
    for tol in TOLS:
        for vs in ("bse_low+se_low", ALL4):
            rows = [r for r in risk_rows if r["tol"] == tol and r["views"] == vs]
            s = [r for r in rows if r["bh_selected"]]
            bh[f"tol={tol} views={vs}"] = dict(selected=len(s),
                                               wrong=sum(r["error_pp"] > tol for r in s))
    res.update(policies=summ, fixed_view_sets=calib, conformal_selection=bh)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"decision_{a.tag}.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    for name, rows in (("dp_policy_rows", policy_rows), ("decision_trace", trace_rows),
                       ("fixed_viewset_rows", fixed_rows), ("conformal_selection_rows", risk_rows)):
        with open(a.out / f"{name}_{a.tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(json.dumps({k: res["folds"][k]["tau_post_mean_pp"] for k in res["folds"]}))
    print(json.dumps(res["calibration"]))
    for k, v in summ.items():
        if "lambda=0.01" in k or "lambda=0.0 " in k:
            print(k, v)
    for vs in ("bse_low+se_low", ALL4):
        print(vs, calib[vs])
    print(bh)


if __name__ == "__main__":
    main()
