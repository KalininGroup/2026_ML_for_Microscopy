"""POST HOC ANALYSIS — rule DESIGNED AFTER SEEING TEST (2026-12-16). Does not replace anything pre-registered.

Motivation (seen on test): under domain shift always_high beats the pre-registered rules, but it
collapses on VEGA3 (almost pure-noise image), where calibrated_rule is right to abstain.
Rule `high_gate@t`: acquire bse_low and bse_high (like always_high); accept the bse_high fraction if
P(ok|bse_high) from the fold's pre-registered logistic (cross-fit, no held-out) ≥ t; otherwise abstain.
t ∈ {0, 0.1, ..., 2/3} is swept and the whole curve is reported (t is not chosen with test: any
"optimal" t here would be tuned on test).

Usage: python eval/posthoc/posthoc_rule.py --config subset_v1
Output: results/domain_shift/<cfg>/posthoc/{summary.json, episode_results.csv}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.env import view_cost  # noqa: E402
from eval.ds_common import DS, TILE_COST_UNIT, load_episodes, tile_label  # noqa: E402
from eval.ds_policies import LAMBDAS, crossfit_data, features, fit_calibrated  # noqa: E402
from eval.rule_policy import TOL_PP  # noqa: E402
from seg.common import SPECIMENS  # noqa: E402

THRESH = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 2 / 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="subset_v1")
    a = ap.parse_args()
    eps = load_episodes()
    by_roi = {e["roi"]: e for e in eps}
    seg = pd.read_csv(DS / a.config / "seg_test.csv")
    segd = {(r["roi"], r["view"]): r for r in seg.to_dict("records")}
    rows = []
    for held in SPECIMENS:
        cal = fit_calibrated(crossfit_data(a.config, held, by_roi))
        for e in (e for e in eps if e["specimen"] == held):
            base = e["roi"].removesuffix("__s4")
            v = "bse_high" if "bse_high" in e["views"] else "bse_low"
            r0, rv = segd[(base, "bse_low")], segd[(base, v)]
            p = float(cal["clf"].predict_proba(np.array([features(v, rv, e, r0["fraction"])]))[0, 1])
            ref = float(tile_label(e).mean())
            cost = view_cost(e, "bse_low") + (view_cost(e, v) if v != "bse_low" else 0)
            err = abs(rv["fraction"] - ref) * 100
            for t in THRESH:
                acc = p >= t
                u0 = (1.0 if err <= TOL_PP else -2.0) if acc else 0.0
                rows.append({"policy": f"high_gate@{t:.2f}", "roi": e["roi"], "specimen": held,
                             "stratum": e["stratum"], "llm_subset": e["llm_subset"], "sem": e["sem"], "kv": e["kv"],
                             "p_ok": p, "accepted": acc, "error_pp": err if acc else None, "cost_proxy": cost,
                             **{f"utility@{lam}": u0 - lam * cost / TILE_COST_UNIT for lam in LAMBDAS}})
    df = pd.DataFrame(rows)
    out = DS / a.config / "posthoc"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "episode_results.csv", index=False)
    summ = {"label": "POST HOC: designed after seeing test", "config": a.config, "sets": {}}
    sets = {"starter_tiles": df.stratum == "starter_tiles", "shifted": df.stratum == "shifted", "llm_subset": df.llm_subset}
    for name, m in sets.items():
        res = {}
        for pol, g in df[m].groupby("policy"):
            per = g.groupby("specimen")
            acc = g[g.accepted]
            res[pol] = {"coverage": float(per.accepted.mean().mean()),
                        "mae_pp": float(acc.groupby("specimen").error_pp.mean().mean()) if len(acc) else None,
                        "wrong_stop_fraction_of_all": float(per.apply(lambda x: (x.error_pp > TOL_PP).mean()).mean()),
                        "cost_proxy": float(per.cost_proxy.mean().mean()),
                        **{f"utility@{lam}": float(per[f"utility@{lam}"].mean().mean()) for lam in LAMBDAS}}
        summ["sets"][name] = res
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    for name, res in summ["sets"].items():
        print(f"== {name} [POST HOC]")
        for pol, r in res.items():
            print(f"  {pol:16s} cov={r['coverage']:.2f} ws={r['wrong_stop_fraction_of_all']:.2f} "
                  f"U@0.1={r['utility@0.1']:+.2f}")


if __name__ == "__main__":
    main()
