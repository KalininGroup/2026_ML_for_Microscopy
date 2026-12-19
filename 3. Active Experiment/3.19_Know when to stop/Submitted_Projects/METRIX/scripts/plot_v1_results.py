"""Create METRIX error-cost-coverage and decision-trace figures from frozen results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(".")
    out = root / "results" / "v1_outer"
    policies = {
        r["policy"]: r
        for r in csv.DictReader((out / "policies_summary.csv").open(encoding="utf-8"))
    }
    sweep = list(csv.DictReader((out / "budget_sweep.csv").open(encoding="utf-8")))
    rows = list(csv.DictReader((out / "rows.csv").open(encoding="utf-8")))
    starter = json.load((root / "results" / "public_otsu" / "summary.json").open(encoding="utf-8"))["policies"]

    def val(policy, key):
        x = policies[policy][key]
        return float(x) if x not in ("", "None") else None

    fig, ax = plt.subplots(figsize=(10.5, 6.6))

    # Random budget sweep (k per fold, mean over seeds)
    rb = {}
    for r in sweep:
        if r["kind"] == "random_budget":
            rb.setdefault(int(r["setting"]), []).append(r)
    xs, ys = [], []
    for k in sorted(rb):
        xs.append(np.mean([float(r["total_cost_proxy_all_rois"]) for r in rb[k]]))
        ys.append(np.mean([float(r["macro_mae_pp"]) for r in rb[k]]))
    ax.plot(xs, ys, "--o", color="#2a9d8f", lw=1.5, ms=5, label="random escalation k/fold (20 seeds)")
    for k, x, y in zip(sorted(rb), xs, ys):
        ax.annotate(f"k={k}", (x, y), textcoords="offset points", xytext=(4, -11), fontsize=9, color="#2a9d8f")

    # Adaptive threshold sensitivity curve
    at = {}
    for r in sweep:
        if r["kind"] == "adaptive_threshold":
            at[float(r["setting"])] = r
    txs = [float(at[t]["total_cost_proxy_all_rois"]) for t in sorted(at)]
    tys = [float(at[t]["macro_mae_pp"]) for t in sorted(at)]
    ax.plot(txs, tys, "-", color="#d62828", lw=1.4, alpha=0.7, label="METRIX adaptive, T sweep 0.50-0.95")
    ax.scatter(txs, tys, color="#d62828", s=18, zorder=4)
    for t in (0.50, 0.55, 0.60, 0.65, 0.70, 0.95):
        r = at[t]
        ax.annotate(f"T={t:.2f}\ncov={float(r['coverage']):.2f}", (float(r["total_cost_proxy_all_rois"]), float(r["macro_mae_pp"])),
                    textcoords="offset points", xytext=(4, 5), fontsize=9, color="#9b1c1c")

    # Main policies
    points = [
        ("training_mean", "training mean", "#7f7f7f", "s"),
        ("METRIX_fixed_low", "fixed low BSE", "#7f7f7f", "o"),
        ("METRIX_fixed_high", "fixed high BSE", "#7f7f7f", "D"),
        ("METRIX_se_calibrated", "SE calibrated only", "#457b9d", "v"),
        ("METRIX_pair", "METRIX pair (low+SE fused)", "#1d3557", "P"),
        ("METRIX_high_pair", "METRIX high pair", "#6a4c93", "X"),
        ("METRIX_adaptive", "METRIX adaptive (T=0.70)", "#d62828", "*"),
    ]
    for key, label, color, marker in points:
        x = float(policies[key]["total_cost_proxy_all_rois"])
        y = float(policies[key]["mae_pp"])
        size = 230 if marker == "*" else 75
        ax.scatter([x], [y], marker=marker, s=size, color=color, zorder=5, edgecolor="white", linewidth=0.6)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 5), fontsize=9.5, color=color, fontweight="bold" if key == "METRIX_adaptive" else "normal")

    # Starter controls
    for key, label in [("quality_gate", "starter quality gate"), ("quality_gate_abstain", "starter QG + abstain")]:
        s = starter[key]
        x = s["cost_proxy"] * 12
        y = s["mae_pp"]
        ax.scatter([x], [y], marker="^", s=70, color="#e76f51", zorder=5, edgecolor="white", linewidth=0.5)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(5, -12), fontsize=9, color="#b45309")

    # Equal-cost random summary point
    s = json.load((out / "summary.json").open(encoding="utf-8"))["random_equal_cost_seed_summary"]
    ax.scatter([s["total_cost_proxy_all_rois"]["mean"]], [s["mae_pp"]["mean"]], marker="o", s=95,
               facecolors="none", edgecolors="#2a9d8f", linewidths=2, zorder=5)
    ax.annotate("equal-cost random\n(seeds 0-19, cov=1.00)", (s["total_cost_proxy_all_rois"]["mean"], s["mae_pp"]["mean"]),
                textcoords="offset points", xytext=(8, -24), fontsize=9, color="#2a9d8f")

    ax.set_xscale("log")
    ax.set_xlabel("Total cumulative cost proxy over 12 ROIs (log scale; dwell-based, not time or dose)")
    ax.set_ylabel("Accepted fraction MAE (percentage points, macro over specimens)")
    ax.set_title("METRIX v1 outer evaluation: error-cost-coverage trade-off\n(3 specimen-held-out folds; lower is better)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.tick_params(labelsize=10)
    ax.xaxis.label.set_size(11.5)
    ax.yaxis.label.set_size(11.5)
    ax.title.set_size(12.5)
    fig.tight_layout()
    fig.savefig(out / "error_cost_coverage.png", dpi=180)
    plt.close(fig)

    # Decision trace figure
    adaptive = [r for r in rows if r["policy"] == "METRIX_adaptive"]
    labels = [f"{r['specimen'].replace('Q980_0h_WC','0h').replace('Q980_9h_AC','9h')}\n{r['roi'].split('_', 1)[1].replace('Overview','Ov').replace('Detail','Det').replace('_','/')}" for r in adaptive]
    errors = [float(r["error_pp"]) for r in adaptive]
    dlow = [float(r["mask_risk_low_se"]) for r in adaptive]
    colors = []
    for r, e in zip(adaptive, errors):
        if r["accepted"] == "False":
            colors.append("#457b9d")
        elif e > 5:
            colors.append("#d62828")
        else:
            colors.append("#2a9d8f")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 6.4), gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(len(adaptive))
    ax1.bar(x, errors, color=colors)
    ax1.axhline(5, color="black", ls="--", lw=1, label="5 pp tolerance")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=55, ha="right", fontsize=9.5)
    ax1.set_ylabel("Error of reported fraction (pp)")
    ax1.set_title("METRIX adaptive per-ROI outcome (T=0.70)")
    from matplotlib.patches import Patch
    ax1.legend(handles=[plt.Line2D([0], [0], color="black", ls="--", label="5 pp tolerance"),
                        Patch(facecolor="#2a9d8f", label="accepted, <=5 pp"),
                        Patch(facecolor="#d62828", label="accepted, wrong stop >5 pp"),
                        Patch(facecolor="#457b9d", label="abstained")], fontsize=7.5, loc="upper left")
    for i_pt, (r, e, c) in enumerate(zip(adaptive, errors, colors)):
        ax2.scatter([float(r["mask_risk_low_se"])], [e], s=70, color=c, edgecolor="black", linewidth=0.4, zorder=3)
        offs = [(-92, 0), (6, -10), (-90, 6), (6, 4), (6, 4), (6, -10), (6, 4), (6, -11), (6, 4), (6, -4), (6, 3), (6, 5)][i_pt % 12]
        ax2.annotate(r["roi"].split("_", 1)[1][:12], (float(r["mask_risk_low_se"]), e), textcoords="offset points", xytext=offs, fontsize=7.5)
    ax2.axvline(0.70, color="black", ls="--", lw=1)
    ax2.axhline(5, color="black", ls=":", lw=1)
    ax2.set_xlim(0.46, 0.985)
    ax2.set_xlabel("D_low = 1 - IoU(BSE-low mask, SE mask)")
    ax2.set_ylabel("Error of reported fraction (pp)")
    ax2.set_title("Disagreement vs error (weak gate)", fontsize=11)
    ax2.grid(True, ls=":", alpha=0.35)
    ax1.tick_params(labelsize=10)
    ax2.tick_params(labelsize=10)
    ax1.xaxis.label.set_size(11.5); ax1.yaxis.label.set_size(11.5); ax2.xaxis.label.set_size(11.5); ax2.yaxis.label.set_size(11.5)
    ax1.title.set_size(12.5); ax2.title.set_size(12.5)
    fig.tight_layout()
    fig.savefig(out / "decision_trace.png", dpi=180)
    plt.close(fig)
    print("wrote", out / "error_cost_coverage.png", out / "decision_trace.png")


if __name__ == "__main__":
    main()
