"""Seed mean ± SD (5 seeds, SD with ddof=1) per arm, plus the ensemble decision layer.

  python table_v4.py   ->  results_v4/table_v4.md
"""
import csv
import glob
import json

import numpy as np

ARMS = {"v2 (scratch U-Net)": ("results_v3/runs/v2_s[0-4]", "v2"),
        "v4 A (MicroNet)": ("results_v4/runs/v4A_s[0-4]", "v4A"),
        "v4 B (ImageNet→MicroNet)": ("results_v4/runs/v4B_s[0-4]", "v4B"),
        "v4 C (MicroNet + shift pack), selected": ("results_v4/runs/v4C_s[0-4]", "v4C")}
FIXED = [("BSE low", "fixed:bse_low"), ("BSE low + SE low", "fixed:bse_low+se_low"),
         ("All four views", "fixed:bse_low+bse_high+se_low+se_high")]


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():.1f} ± {v.std(ddof=1):.1f}"


def cross_mae(runs):
    return np.mean([100 * abs(float(r["fraction"]) - float(r["truth"])) for d in runs
                    for r in csv.DictReader(open(f"{d}/crossfit_training.csv"))
                    if r["kind"] == "cross_specimen"])


def stops(runs, tol):
    acc = wrong = 0
    for d in runs:
        for r in csv.DictReader(open(f"{d}/roi_results.csv")):
            if r["policy"] == f"stop_abstain@{tol}" and r["accepted"] == "True":
                acc += 1
                wrong += float(r["error_pp"]) > float(tol)
    return f"{acc}/{12 * len(runs)} ({wrong} wrong)"


lines = ["## Per seed (mean ± SD over 5 seeds; held-out MAE in pp)", "",
         "| Arm | Selection score (training only) | " + " | ".join(n for n, _ in FIXED)
         + " | v2 stop rule @5 | v2 stop rule @10 | Spearman bound vs error |",
         "|---|---:|" + "---:|" * len(FIXED) + "---:|---:|---:|"]
for name, (g, _) in ARMS.items():
    runs = sorted(glob.glob(g))
    S = [json.load(open(f"{d}/summary.json")) for d in runs]
    lines.append(f"| {name} | {cross_mae(runs):.2f} | "
                 + " | ".join(ms([s["policies"][k]["mae_pp"] for s in S]) for _, k in FIXED)
                 + f" | {stops(runs, '5')} | {stops(runs, '10')} | "
                 + ms([s["diagnostics"]["spearman_bound_vs_error"] for s in S]) + " |")
lines += ["", "## 5-seed ensemble with the v4 decision layer (exact DP, lambda = 0.01; held-out)", "",
          "| Arm | BSE low + SE low | All four | tau (pp) per fold | Spearman seed SD vs error "
          "| Accepted @5 | Accepted @7.5 | Accepted @10 (wrong, MAE of accepted, cost) |",
          "|---|---:|---:|---|---:|---:|---:|---|"]
for name, (_, tag) in ARMS.items():
    d = json.load(open(f"results_v4/decision_{tag}_ensemble/decision_{tag}.json"))
    fx = d["fixed_view_sets"]
    P = lambda t: d["policies"][f"dp tol={t} lambda=0.01"]
    p10 = P(10.0)
    mae = "–" if p10["mae_accepted_macro"] is None else f"{p10['mae_accepted_macro']:.1f} pp"
    lines.append(f"| {name} | {fx['bse_low+se_low']['mae']:.1f} | {fx['bse_low+bse_high+se_low+se_high']['mae']:.1f} | "
                 + ", ".join(f"{v['tau_post_mean_pp']:.1f}" for v in d["folds"].values())
                 + f" | {d['calibration']['spearman_u_vs_error']:.2f} | {P(5.0)['accepted']}/12 ({P(5.0)['wrong_stops']}) | "
                 f"{P(7.5)['accepted']}/12 ({P(7.5)['wrong_stops']}) | {p10['accepted']}/12 ({p10['wrong_stops']}, {mae}, "
                 f"{p10['cost_mean'] / 419430.4:.1f}×) |")
open("results_v4/table_v4.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
