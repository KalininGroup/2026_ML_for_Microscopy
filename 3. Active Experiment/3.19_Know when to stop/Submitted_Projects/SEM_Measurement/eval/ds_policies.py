"""Domain-shift scenario policies (512 tiles). Pre-registered in eval/PREREG_domain_shift.md.

Rules without an LLM, recalibrated per fold ONLY with cross-fit predictions (model trained on 1 training specimen →
episodes of the other training specimen, all instrument conditions):
  calibrated_rule@λ  logistic P(|err|≤5 pp | view signals) → accept if P*≥2/3 (break-even
                     point of the +1/−2 utility); request view v if max(V0, 3·p_v−2) − λ·c_v/C > V0,
                     with p_v = cross-fit success rate of v in that (SEM, kV) (Laplace; if n<8, from global v).
  rule_policy@λ      eval/rule_policy.py family, generalized (order learned in cross-fit).
Controls: always_low, always_high, random_up@0.5 (seeds 0-19), random_matched@λ (same extra cost
as calibrated_rule@λ in the stratum and fold, seeds 0-19), training_mean, oracle_view (bound, not feasible).

Usage: python eval/ds_policies.py --config subset_v1
Output: results/domain_shift/<cfg>/{episode_results.csv, summary.json, calibration.json, traces.jsonl}
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.env import TableSession, view_cost  # noqa: E402
from eval.ds_common import DS, TILE_COST_UNIT, load_episodes, make_loader, pair_for, session, tile_label  # noqa: E402
from eval.rule_policy import OBJECTIVE, TOL_PP, run_rule  # noqa: E402
from reliable_sem.benchmark import summarize  # noqa: E402
from seg.common import SPECIMENS, Ensemble  # noqa: E402

LAMBDAS = OBJECTIVE["lambdas"]
P_ACCEPT = 2 / 3
SEEDS = list(range(20))
SEMS = ("Helios NanoLab", "Helios G4 PFIB CXe", "VEGA3 XMH", "Zeiss Gemini")
FEATURES = ["log_std", "unc_px", "frac", "agree_first", "is_first", "det_bse", "det_se", "det_inlens", "high",
            "kv5", "kv10", "kv20"] + [f"sem{i}" for i in range(len(SEMS))]
GRID = {
    "order_mode": ["acc", "low_first"],
    "max_views": [1, 2, 3, 4],
    "t_std": [0.5, 1.0, 2.0, 3.0, 5.0, 1e9],
    "t_agree": [-1.0, 2.0, 3.0, 5.0, 8.0],
    "fallback": ["abstain", "accept"],
    "combine": ["min_std", "mean"],
}


# ---------------------------------------------------------------- signals
def features(view, seg, ep, f_first):
    det, cat = view.split("_")
    return [np.log10(100 * seg["fraction_std"] + 0.01), seg["uncertain_px"], seg["fraction"],
            0.0 if view == "bse_low" else 100 * abs(seg["fraction"] - f_first), float(view == "bse_low"),
            float(det == "bse"), float(det == "se"), float(det == "inlens"), float(cat == "high"),
            float(ep["kv"] == 5000), float(ep["kv"] == 10000), float(ep["kv"] == 20000)] + \
           [float(ep["sem"] == s) for s in SEMS]


def crossfit_data(cfg, held_out, by_roi):
    """Valid cross-fit rows for the fold: neither the model nor the episode belong to the held-out."""
    cf = pd.read_csv(DS / cfg / "seg_crossfit.csv")
    cf = cf[(cf.specimen != held_out) & (cf.model_train_set != held_out)]
    assert held_out not in set(cf.specimen) | set(cf.model_train_set)
    tables = []
    for (model, roi), g in cf.groupby(["model_train_set", "roi"]):
        ep = by_roi[roi]
        ref = float(tile_label(ep).mean())   # labels from TRAINING specimens
        rows = {r["view"]: r for r in g.to_dict("records")}
        tables.append((ep, rows, ref))
    return tables


# ---------------------------------------------------------------- calibrated_rule
def fit_calibrated(tables):
    X, y, stats = [], [], defaultdict(lambda: [0, 0])
    for ep, rows, ref in tables:
        f0 = rows["bse_low"]["fraction"]
        for v, r in rows.items():
            ok = abs(r["fraction"] - ref) * 100 <= TOL_PP
            X.append(features(v, r, ep, f0)); y.append(ok)
            for key in ((ep["sem"], ep["kv"], v), ("*", "*", v)):
                stats[key][0] += ok; stats[key][1] += 1
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(np.array(X), np.array(y))
    priors = {k: (s[0] + 1) / (s[1] + 2) for k, s in stats.items()}
    counts = {k: s[1] for k, s in stats.items()}
    return {"clf": clf, "priors": priors, "counts": counts, "n_rows": len(y), "base_rate": float(np.mean(y))}


def prior(cal, ep, v):
    k = (ep["sem"], ep["kv"], v)
    return cal["priors"][k] if cal["counts"].get(k, 0) >= 8 else cal["priors"].get(("*", "*", v), 0.5)


def run_calibrated(s, ep, cal, lam):
    s.request_view("bse_low")
    seen = {"bse_low": s.segment("bse_low")}
    while True:
        f0 = seen["bse_low"]["fraction"]
        ps = {v: float(cal["clf"].predict_proba(np.array([features(v, r, ep, f0)]))[0, 1]) for v, r in seen.items()}
        best = max(ps, key=ps.get)
        v0 = max(0.0, 3 * ps[best] - 2)
        cand = []
        for v in s.available_views:
            c = s.available_views[v]
            if v in seen or s.cost + c > s.budget + 1e-8:
                continue
            cand.append((max(v0, 3 * prior(cal, ep, v) - 2) - lam * c / TILE_COST_UNIT, v))
        if cand and max(cand)[0] > v0 + 1e-9:
            v = max(cand)[1]
            s.request_view(v)
            seen[v] = s.segment(v)
            continue
        break
    if ps[best] >= P_ACCEPT:
        return s.decide("accept", seen[best]["fraction"], ps[best], f"P(ok|{best})={ps[best]:.2f}≥2/3")
    return s.decide("abstain", None, ps[best], f"max P(ok)={ps[best]:.2f}<2/3 ({best})")


# ---------------------------------------------------------------- generalized rule_policy
def view_order(tables, mode):
    acc = defaultdict(list)
    for _, rows, ref in tables:
        for v, r in rows.items():
            if v != "bse_low":
                acc[v].append(abs(r["fraction"] - ref) * 100 <= TOL_PP)
    rate = {v: np.mean(a) for v, a in acc.items()}
    order = sorted(rate, key=lambda v: -rate[v])
    if mode == "low_first":
        order = [v for v in order if v.endswith("low")] + [v for v in order if v.endswith("high")]
    return order


def run_grid_rule(s, p):
    q = {**p, "order": [v for v in p["order"] if v in s.available_views]}
    return run_rule(s, q)


def utility(dec, ref, lam):
    u = 0.0
    if dec["action"] == "accept":
        u = OBJECTIVE["ok_accept"] if abs(dec["fraction"] - ref) * 100 <= TOL_PP else OBJECTIVE["wrong_stop"]
    return u - lam * dec["cost"] / TILE_COST_UNIT


def fit_grid(tables):
    orders = {m: view_order(tables, m) for m in GRID["order_mode"]}
    keys = list(GRID)
    best = {lam: None for lam in LAMBDAS}
    for combo in itertools.product(*[GRID[k] for k in keys]):
        p = dict(zip(keys, combo))
        if p["max_views"] == 1 and (p["order_mode"] != "acc" or p["t_agree"] != -1.0 or p["combine"] != "min_std"):
            continue
        p["order"] = orders[p["order_mode"]]
        decs = [(run_grid_rule(TableSession(ep, rows), p), ref) for ep, rows, ref in tables]
        cost = float(np.mean([d["cost"] for d, _ in decs]))
        for lam in LAMBDAS:
            u = float(np.sum([utility(d, r, lam) for d, r in decs]))
            key = (u, -cost, -p["max_views"])
            if best[lam] is None or key > best[lam][0]:
                best[lam] = (key, dict(p))
    return {lam: b[1] for lam, b in best.items()}, {lam: b[0][0] for lam, b in best.items()}


# ---------------------------------------------------------------- test execution
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="subset_v1")
    a = ap.parse_args()
    eps = load_episodes()
    by_roi = {e["roi"]: e for e in eps}
    loader = make_loader(eps)
    out = DS / a.config
    decisions, traces, calib_log = [], [], {}

    def add(policy, e, s, d, seed=None, lam=None):
        decisions.append({"policy": policy, "seed": seed, "lam": lam, "ep": e, "decision": d, "cost": s.cost,
                          "requested": ";".join(s.requested)})

    for held in SPECIMENS:
        pair = pair_for(held)
        ens = Ensemble(a.config, pair); ens.batched = True
        tables = crossfit_data(a.config, held, by_roi)
        cal = fit_calibrated(tables)
        grid_params, grid_u = fit_grid(tables)
        calib_log[held] = {
            "n_crossfit_episodes": len(tables), "n_crossfit_views": cal["n_rows"], "crossfit_ok_rate": cal["base_rate"],
            "logreg_coef": dict(zip(FEATURES, np.round(cal["clf"][-1].coef_[0], 3).tolist())),
            "grid_params": {str(k): {kk: vv for kk, vv in v.items()} for k, v in grid_params.items()},
            "grid_train_utility": {str(k): v for k, v in grid_u.items()},
        }
        test = [e for e in eps if e["specimen"] == held]
        mk = lambda e: session(e, loader, a.config, pair, ensemble=ens)  # noqa: E731
        for e in test:
            s = mk(e); s.request_view("bse_low"); add("always_low", e, s, s.decide("accept", s.segment("bse_low")["fraction"]))
            s = mk(e); s.request_view("bse_low"); s.segment("bse_low")
            v = "bse_high" if "bse_high" in e["views"] else "bse_low"
            s.request_view(v); add("always_high", e, s, s.decide("accept", s.segment(v)["fraction"]))
            for lam in LAMBDAS:
                s = mk(e); d = run_calibrated(s, e, cal, lam); add(f"calibrated_rule@{lam}", e, s, d, lam=lam)
                if lam in (0.0, 0.1):
                    traces.append({"policy": f"calibrated_rule@{lam}", "roi": e["roi"], "trace": s.trace})
                s = mk(e); d = run_grid_rule(s, grid_params[lam]); add(f"rule_policy@{lam}", e, s, d, lam=lam)
            # oracle (infeasible upper bound): best view in hindsight
            ref = float(tile_label(e).mean())
            s = mk(e)
            segs = {}
            for v in e["views"]:
                s.request_view(v); segs[v] = s.segment(v)
            bv = min(segs, key=lambda v: abs(segs[v]["fraction"] - ref))
            s2 = mk(e); s2.request_view("bse_low"); s2.segment("bse_low")
            if bv != "bse_low":
                s2.request_view(bv); s2.segment(bv)
            add("oracle_view", e, s2, s2.decide("accept", segs[bv]["fraction"]))
        tm = float(np.mean([tile_label(e).mean() for e in eps if e["specimen"] in pair and e["stratum"] == "in_domain"]))
        for e in test:
            s = mk(e); s.request_view("bse_low"); add("training_mean", e, s, s.decide("accept", tm))
        # Random policies, by stratum
        for stratum in ("in_domain", "shifted", "starter_tiles"):
            st = [e for e in test if e["stratum"] == stratum]
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                up = set(rng.choice(len(st), len(st) // 2, replace=False))
                for i, e in enumerate(st):
                    s = mk(e); s.request_view("bse_low"); f = s.segment("bse_low")["fraction"]
                    if i in up and "bse_high" in e["views"]:
                        s.request_view("bse_high"); f = s.segment("bse_high")["fraction"]
                    add("random_up@0.5", e, s, s.decide("accept", f), seed=seed)
            for lam in LAMBDAS:
                rois = {e["roi"] for e in st}
                extra = sum(d["cost"] - view_cost(d["ep"], "bse_low") for d in decisions
                            if d["policy"] == f"calibrated_rule@{lam}" and d["ep"]["roi"] in rois)
                for seed in SEEDS:
                    rng = np.random.default_rng(seed)
                    cands = [(i, v) for i, e in enumerate(st) for v in e["views"] if v != "bse_low"]
                    rng.shuffle(cands)
                    chosen, spent = defaultdict(list), 0.0
                    for i, v in cands:
                        c = view_cost(st[i], v)
                        if spent + c <= extra + 1e-6:
                            chosen[i].append(v); spent += c
                    for i, e in enumerate(st):
                        s = mk(e); s.request_view("bse_low"); seen = {"bse_low": s.segment("bse_low")}
                        for v in chosen[i]:
                            s.request_view(v); seen[v] = s.segment(v)
                        f = min(seen.values(), key=lambda r: r["fraction_std"])["fraction"]
                        add(f"random_matched@{lam}", e, s, s.decide("accept", f), seed=seed, lam=lam)
        print(f"fold {held} done", flush=True)

    # ------------------------------------------------------------ scoring (held-out labels only here)
    rows = []
    for d in decisions:
        e, dec = d["ep"], d["decision"]
        ref = float(tile_label(e).mean())
        acc = dec["action"] == "accept"
        rows.append({"policy": d["policy"], "seed": d["seed"], "lam": d["lam"], "roi": e["roi"],
                     "specimen": e["specimen"], "stratum": e["stratum"], "llm_subset": e["llm_subset"],
                     "sem": e["sem"], "kv": e["kv"], "prediction_fraction": dec["fraction"],
                     "reference_fraction": ref, "error_pp": abs(dec["fraction"] - ref) * 100 if acc else None,
                     "iou": None, "accepted": acc, "cost_proxy": d["cost"], "requested": d["requested"],
                     "confidence": dec.get("confidence"), "rationale": dec.get("rationale", ""),
                     **{f"utility@{lam}": utility(dec, ref, lam) for lam in LAMBDAS}})
    df = pd.DataFrame(rows)
    df.to_csv(out / "episode_results.csv", index=False)
    summary = {"config": a.config, "tolerance_pp": TOL_PP, "cost_unit": TILE_COST_UNIT, "objective": OBJECTIVE,
               "sets": {}}
    sets = {"starter_tiles": df.stratum == "starter_tiles", "in_domain": df.stratum == "in_domain",
            "shifted": df.stratum == "shifted", "llm_subset": df.llm_subset}
    for name, mask in sets.items():
        res = {}
        for pol, g in df[mask].groupby("policy"):
            groups = [gs for _, gs in g.groupby("seed")] if g.seed.notna().any() else [g]
            per = []
            for gs in groups:
                m = summarize(gs.to_dict("records"), TOL_PP)[pol]
                m.pop("per_specimen") if len(groups) > 1 else None
                ut = {f"utility@{lam}": float(gs.groupby("specimen")[f"utility@{lam}"].mean().mean()) for lam in LAMBDAS}
                per.append({**m, **ut})
            if len(per) == 1:
                res[pol] = per[0]
            else:
                res[pol] = {k: {"mean": float(np.mean([p[k] for p in per if p[k] is not None])),
                                "min": float(np.min([p[k] for p in per if p[k] is not None])),
                                "max": float(np.max([p[k] for p in per if p[k] is not None]))}
                            for k in per[0] if isinstance(per[0][k], float)} | {"n_seeds": len(per)}
        summary["sets"][name] = res
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    (out / "calibration.json").write_text(json.dumps(calib_log, indent=1, default=float) + "\n")
    with (out / "traces.jsonl").open("w") as fh:
        for t in traces:
            fh.write(json.dumps(t, default=float) + "\n")
    show = ["always_low", "always_high", "training_mean", "oracle_view", "random_up@0.5"] + \
           [f"{p}@{lam}" for lam in LAMBDAS for p in ("calibrated_rule", "rule_policy", "random_matched")]
    for name, res in summary["sets"].items():
        print(f"\n== {name}")
        for pol in show:
            r = res.get(pol)
            if r is None:
                continue
            g = (lambda k: r[k]["mean"] if isinstance(r.get(k), dict) else r.get(k))
            mae = g("mae_pp")
            print(f"{pol:24s} MAE={'—' if mae is None else f'{mae:5.2f}'} cov={g('coverage'):.2f} "
                  f"ws_all={g('wrong_stop_fraction_of_all'):.2f} cost/u={g('cost_proxy') / TILE_COST_UNIT:5.2f} "
                  f"U@0={g('utility@0.0'):+.2f} U@0.1={g('utility@0.1'):+.2f}")


if __name__ == "__main__":
    main()
