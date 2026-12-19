"""Generate fig1_seed3_trajectory.png and fig2_batch_scores.png from L1 results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "L1_seeds_1_10_summary.jsonl"


def load_rows():
    rows = []
    if SUMMARY.is_file():
        for line in SUMMARY.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fig1_seed3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)

    stages = ["Naive\nleast_squares", "Public Nominal\nBaseline", "Two-Stage GN\n+ Calibrated σ"]
    acc_scores = [0.150, 0.366, 0.380]
    int_scores = [0.280, 0.481, 0.467]
    tot_scores = [0.203, 0.412, 0.415]

    x = np.arange(len(stages))
    w = 0.25
    ax1.bar(x - w, acc_scores, w, label="Accuracy", color="#4C78A8")
    ax1.bar(x, int_scores, w, label="Interval", color="#72B7B2")
    ax1.bar(x + w, tot_scores, w, label="Total Score", color="#F58518")
    ax1.axhline(0.412, color="gray", linestyle="--", linewidth=1, label="Nominal Floor")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylim(0, 0.65)
    ax1.set_ylabel("Score")
    ax1.set_title("Seed 3: Overcoming Caustic Barrier & Overconfidence")
    ax1.legend(frameon=False, fontsize=8)

    iters = ["Nominal\nInit", "Stage 1\n(Rot-only)", "Stage 2\n(Joint GN)"]
    costs = [36000, 55.0, 35.7]
    ax2.plot(iters, costs, marker="o", linewidth=2.5, color="#E45756")
    ax2.set_yscale("log")
    ax2.set_ylabel("Residual Cost (log scale)")
    ax2.set_title("Two-Stage Damped Gauss–Newton Convergence")
    for i, v in enumerate(costs):
        ax2.annotate(f"{v:g}", (iters[i], v), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9)

    plt.tight_layout()
    out = ROOT / "fig1_seed3_trajectory.png"
    plt.savefig(out)
    plt.close()
    print("wrote", out)


def fig2_batch(rows):
    if len(rows) < 10:
        print("fig2 skipped: only %d/10 seeds in summary" % len(rows))
        return

    seeds = [r["seed"] for r in rows]
    totals = [r["total"] if r.get("total") is not None else np.nan for r in rows]
    accs = [r["accuracy"] if r.get("accuracy") is not None else np.nan for r in rows]
    ints = [r["interval"] if r.get("interval") is not None else np.nan for r in rows]
    accepted = [not bool(r.get("fallback")) for r in rows]

    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=200)
    x = np.arange(len(seeds))
    w = 0.25
    ax.bar(x - w, accs, w, label="Accuracy", color="#4C78A8")
    ax.bar(x, ints, w, label="Interval", color="#72B7B2")
    ax.bar(x + w, totals, w, label="Total", color="#F58518")
    ax.axhline(0.412, color="gray", linestyle="--", linewidth=1, label="Nominal floor")
    mean_t = float(np.nanmean(totals))
    ax.axhline(mean_t, color="#E45756", linestyle=":", linewidth=1.5,
               label=f"Batch mean {mean_t:.3f}")
    for i, ok in enumerate(accepted):
        ax.text(x[i], max(totals[i], accs[i], ints[i]) + 0.02,
                "A" if ok else "F", ha="center", fontsize=8,
                color="#54A24B" if ok else "#B279A2")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("Seed")
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(0.75, float(np.nanmax(totals + accs + ints)) + 0.08))
    n_acc = sum(accepted)
    ax.set_title(f"L1 Seeds 1–10  |  accepted {n_acc}/10  |  mean total {mean_t:.3f}")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    plt.tight_layout()
    out = ROOT / "fig2_batch_scores.png"
    plt.savefig(out)
    plt.close()
    print("wrote", out)


def main():
    fig1_seed3()
    fig2_batch(load_rows())


if __name__ == "__main__":
    main()
