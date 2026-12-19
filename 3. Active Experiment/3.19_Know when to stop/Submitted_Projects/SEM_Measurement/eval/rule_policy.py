"""rule_policy: the best rule WITHOUT an LLM using the same numerical signals that the agent will have.

Rule family (sequential, per region):
  1. bse_low → segment.
  2. If the std of the fraction across members ≤ t_std (pp) → accept.
  3. Otherwise, request the next view in `order` (up to max_views in total, and within budget),
     segment; accept if that view's std ≤ t_std or if |f_new − f_previous| ≤ t_agree (pp).
  4. When views are exhausted: `fallback` = abstain | accept.
  Accepted estimate: `combine` = min_std (view with lowest std) | mean (mean of the views seen).

Per-fold fitting ONLY with cross-fit predictions from the two training specimens
(model from one specimen → ROIs of the other). Declared objective (OBJECTIVE) and grid (GRID) fixed
on 2026-12-15 ~19:20, before seeing any segmenter test results or any policy results.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL_PP = 5.0
OBJECTIVE = {
    "ok_accept": 1.0,         # accepted and |error| ≤ 5 pp
    "wrong_stop": -2.0,       # accepted and |error| > 5 pp
    "abstain": 0.0,
    "cost_unit": "cost of one 10 µs view on the 1024² crop (10 485 760)",
    "lambdas": [0.0, 0.05, 0.1, 0.25, 0.5],  # penalty per cost unit → error-cost-coverage curve
    "tie_break": "higher utility, then lower mean cost, then fewer max views",
}
COST_UNIT = 10e-6 * 1e6 * 1024 * 1024
OTHER = ("bse_high", "se_low", "se_high")
GRID = {
    "order": [list(p) for p in itertools.permutations(OTHER)],
    "max_views": [1, 2, 3, 4],
    "t_std": [0.5, 1.0, 2.0, 3.0, 5.0, 1e9],
    "t_agree": [-1.0, 2.0, 3.0, 5.0, 8.0],   # -1 = disabled
    "fallback": ["abstain", "accept"],
    "combine": ["min_std", "mean"],
}


def run_rule(session, p):
    views = (["bse_low"] + list(p["order"]))[: p["max_views"]]
    seen = []
    for v in views:
        if session.cost + (0 if v in session.requested else session.available_views[v]) > session.budget + 1e-8:
            continue  # view over budget: try the next one (e.g. se_low is cheap)
        session.request_view(v)
        s = session.segment(v)
        seen.append((v, s))
        est = _combine(seen, p["combine"])
        if s["fraction_std"] * 100 <= p["t_std"]:
            return session.decide("accept", est, rationale=f"std {100 * s['fraction_std']:.2f} pp ≤ {p['t_std']}")
        if len(seen) >= 2 and p["t_agree"] >= 0 and abs(seen[-1][1]["fraction"] - seen[-2][1]["fraction"]) * 100 <= p["t_agree"]:
            return session.decide("accept", est, rationale=f"acuerdo {seen[-2][0]}/{v} ≤ {p['t_agree']} pp")
    if p["fallback"] == "accept" and seen:
        return session.decide("accept", _combine(seen, p["combine"]), rationale="fallback accept")
    return session.decide("abstain", rationale="sin confianza suficiente")


def _combine(seen, how):
    if how == "mean":
        return float(np.mean([s["fraction"] for _, s in seen]))
    return float(min(seen, key=lambda vs: vs[1]["fraction_std"])[1]["fraction"])


def utility(decisions, lam):
    u = 0.0
    for d, ref in decisions:
        if d["action"] == "accept":
            u += OBJECTIVE["ok_accept"] if abs(d["fraction"] - ref) * 100 <= TOL_PP else OBJECTIVE["wrong_stop"]
        u -= lam * d["cost"] / COST_UNIT
    return u


def crossfit_tables(pred_csv, held_out):
    """Valid cross-fit rows for the fold: neither the model nor the ROI belong to the held-out."""
    df = pd.read_csv(pred_csv)
    cf = df[(df.role == "crossfit") & (df.specimen != held_out) & (df.model_train_set != held_out)]
    assert held_out not in set(cf.specimen) and held_out not in set(cf.model_train_set)
    tables = []
    for (model, roi), g in cf.groupby(["model_train_set", "roi"]):
        tables.append((roi, {r.view: r._asdict() for r in g.itertuples()}, float(g.ref_fraction.iloc[0])))
    return tables


def fit_rule(tables, regions_by_roi, lam, budget=float("inf")):
    from agent.env import TableSession
    best = None
    keys = list(GRID)
    for combo in itertools.product(*[GRID[k] for k in keys]):
        p = dict(zip(keys, combo))
        if p["max_views"] == 1 and (p["order"] != GRID["order"][0] or p["t_agree"] != -1.0 or p["combine"] != "min_std"):
            continue  # equivalent combinations
        decs = []
        for roi, rows, ref in tables:
            s = TableSession(regions_by_roi[roi], rows, budget)
            decs.append((run_rule(s, p), ref))
        u = utility(decs, lam)
        mean_cost = float(np.mean([d["cost"] for d, _ in decs]))
        key = (u, -mean_cost, -p["max_views"])
        if best is None or key > best[0]:
            best = (key, p, decs)
    (u, neg_cost, _), p, decs = best
    acc = [(d, r) for d, r in decs if d["action"] == "accept"]
    stats = {"train_utility": u, "train_mean_cost": -neg_cost, "train_n": len(decs),
             "train_coverage": len(acc) / len(decs),
             "train_mae_accepted_pp": float(np.mean([abs(d["fraction"] - r) * 100 for d, r in acc])) if acc else None}
    return p, stats


if __name__ == "__main__":
    print(json.dumps({"objective": OBJECTIVE, "grid": GRID}, indent=1))
