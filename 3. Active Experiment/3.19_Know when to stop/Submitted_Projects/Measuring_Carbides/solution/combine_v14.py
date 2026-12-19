"""v14: 4 measurement sets x 4 stop rules (DP, RL, MIX, HYB) (V14_PLAN.md). CPU, saved runs.

Post-hoc. DP = v5's model-based dynamic program; RL = v13's fitted Q-iteration (RL2);
MIX = DP on 1/2 model-based p_good + 1/2 model-free critic (RL1); HYB = model-based critic
with fitted Q-iteration continuation. Selection by combine_v6's training-row loss.

  python combine_v14.py --out results_v14
  python combine_v14.py --out results_v14/replication --seeds 5-9 --replication
"""
from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

import combine_v13 as C13  # patches combine_v6.fit / run_single; extended below
import combine_v6 as C6
import combine_v12 as C12
import decision_v4 as D

SETS = ("v4 B", "pool", "pool+Bshift", "pool+BN16")
RULES = ("DP", "RL", "MIX", "HYB")
NAMES = [m if r == "DP" else f"{m} | {r}" for m in SETS for r in RULES]


class MixModel:
    """p_good = 1/2 model-based (error model with tau) + 1/2 model-free critic (RL1)."""

    def __init__(self, rows):
        self.em = D.ErrorModel(rows)
        self.rl = C13.RLPolicy(rows, 1)
        self.cache = {}

    def p_good(self, u, tol):
        key = (u, tol)
        if key not in self.cache:
            d = {D.BL: dict(f=0.0, u=u), "s": dict(f=0.0, u=u)}
            self.cache[key] = 0.5 * self.em.p_good(u, tol) + 0.5 * self.rl.p_within(d, "s", tol)
        return self.cache[key]


class HybPolicy(C13.RLPolicy):
    """Fitted Q-iteration whose accept critic is the model-based p_good."""

    def __init__(self, rows):
        self.em = D.ErrorModel(rows)
        super().__init__(rows, 2)

    def p_within(self, d, vs, tol):
        return self.em.p_good(round(d[vs]["u"], 2), tol)


def fit(rows):
    tag = rows[0].get("_rule") if rows else None
    if tag == "RL":
        return C13.RLPolicy(rows, 2)
    if tag == "MIX":
        return MixModel(rows), D.u_ratios(rows)
    if tag == "HYB":
        return HybPolicy(rows)
    return C13._fit(rows)


C6.fit = fit  # run_single: C13's (RLPolicy and HybPolicy run themselves; MIX runs the DP)


def build(seeds, tmp):
    S0, groups, used = C12.build(seeds, tmp)
    S = {k: S0[k] for k in ("v4 B", "O", "pool", "pool+Bshift", "pool+BN16")}
    for rois in S["pool"]["test"].values():
        for roi, tab in rois.items():
            C13.COST[roi] = {vs: t["cost"] for vs, t in tab.items()}
    for m in SETS:
        for r in RULES[1:]:
            S[f"{m} | {r}"] = dict(S[m], cs={f: [dict(x, _rule=r) for x in rows]
                                             for f, rows in S[m]["cs"].items()})
    return S, groups, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=C6.seeds_arg, default=range(5))
    ap.add_argument("--replication", action="store_true", help="no selection (V14_PLAN.md)")
    a = ap.parse_args()
    names = list(NAMES)
    with tempfile.TemporaryDirectory() as tmp:
        S, groups, used = build(a.seeds, tmp)
        res = dict(runs=used, lam=C6.LAM)
        if not a.replication:
            cv = C6.training_cv(S, names)
            best = min(names, key=lambda n: (cv[n]["loss"], names.index(n)))
            if best != "pool" and cv[best]["loss"] >= cv["pool"]["loss"] - C6.A_OVER_W:
                best = "pool"
            res.update(training_cv=cv, selected=best)
        rows = C6.heldout(S, names)
        res["heldout"] = C6.summarize_heldout(rows, names)
        res["fixed_mae"] = C6.fixed(S, list(SETS))
        res["instrument_test"] = C6.instruments(S, groups, names)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "combine_v14.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(a.out / "heldout_rows_v14.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| Rule | Training loss | 12 regions, 5 / 7.5 / 10 pp: accepted / wrong | Cost at 10 pp | "
             "Other microscopes, 10 / 7.5 / 5 pp |", "|---|---:|---|---:|---|"]
    for n in names:
        h, it = res["heldout"][n], res["instrument_test"][n]
        cvl = res.get("training_cv", {}).get(n, {}).get("loss", "–")
        lines.append(f"| {n} | {cvl} | " + ", ".join(f"{h[t]['accepted']} / {h[t]['wrong']}" for t in ("5", "7.5", "10"))
                     + f" | {h['10']['mean_cost_x']}× | "
                     + ", ".join(f"{it[t]['accepted']} / {it[t]['wrong_stops']}" for t in ("10", "7.5", "5")) + " |")
    (a.out / "candidates_v14.md").write_text("\n".join(lines) + "\n")
    with open(a.out / "instrument_wrong_stops_v14.csv", "w", newline="") as f:
        cols = ["rule", "tol", "sem", "voltage", "group", "decided_by", "views", "estimate", "ref",
                "error_pp", "f_B", "f_O", "f_P", "u_P"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(C6.WRONG)
    print("\n".join(lines))
    if not a.replication:
        print("selected:", res["selected"])


if __name__ == "__main__":
    main()
