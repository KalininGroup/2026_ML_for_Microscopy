"""Figure 1 (headline): held-out carbide-fraction error and beam cost.

Reads results/e1_seeds012 (outer models, seeds 0-2, single views; already evaluated,
nothing new is looked at). Starter rows come from the baselines stored in the same
summary.json. Our bars: mean over the three training seeds of the macro MAE, with the
min-max range over seeds as a thin bar. Writes results/figures/fig1_headline.{png,svg}.
Fusion (E2) is added once results/e2 exists.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / "results" / "e1_seeds012"
OUT = ROOT / "results" / "figures"

TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
STARTER, OURS = "#9c9c9c", "#257de0"  # neutral for context, categorical slot 1 for ours


def macro(df):
    return df.groupby("specimen").error_pp.mean().mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((E1 / "summary.json").read_text())
    base = {b["method"]: b["controls"] for b in summary["baselines"]}
    rows = pd.read_csv(E1 / "roi_results.csv")
    low_cost = base["fitted"]["training_mean"]["cost_proxy"]

    bars = [
        ("Starter:\ntraining mean\n(ignores the image)", base["fitted"]["training_mean"]["macro_mae_pp"], None,
         base["fitted"]["training_mean"]["cost_proxy"], STARTER),
        ("Starter:\nOtsu threshold,\nfast BSE", base["otsu"]["always_low"]["macro_mae_pp"], None,
         base["otsu"]["always_low"]["cost_proxy"], STARTER),
        ("Starter:\nOtsu threshold,\nslow BSE", base["otsu"]["always_high"]["macro_mae_pp"], None,
         base["otsu"]["always_high"]["cost_proxy"], STARTER),
    ]
    for view, name in (("bse_low", "Ours:\nU-Net,\nfast BSE"), ("bse_high", "Ours:\nU-Net,\nslow BSE")):
        per_seed = [macro(g) for _, g in rows[rows.view == view].groupby("seed")]
        cost = rows[rows.view == view].cost_with_bse_low.mean()
        bars.append((name, sum(per_seed) / len(per_seed), (min(per_seed), max(per_seed)), cost, OURS))

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    x = range(len(bars))
    for i, (label, mae, rng, cost, colour) in enumerate(bars):
        ax.bar(i, mae, width=0.62, color=colour, zorder=2)
        if rng:
            ax.plot([i, i], rng, color=TEXT, lw=1.2, zorder=3)
            ax.plot([i - 0.08, i + 0.08], [rng[0]] * 2, color=TEXT, lw=1.2, zorder=3)
            ax.plot([i - 0.08, i + 0.08], [rng[1]] * 2, color=TEXT, lw=1.2, zorder=3)
            txt = f"{mae:.1f} pp\n({rng[0]:.1f}–{rng[1]:.1f})"
            top = rng[1]
        else:
            txt, top = f"{mae:.1f} pp", mae
        ax.text(i, top + 0.35, txt, ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.text(i, -3.6, f"{cost / low_cost:.0f}× beam", ha="center", va="top", fontsize=9, color=TEXT2)
    ax.axhline(5, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(len(bars) - 0.55, 5.25, "5 pp tolerance", ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    ax.set_xticks(list(x), [b[0] for b in bars], fontsize=8.5, color=TEXT)
    ax.set_ylabel("Carbide-fraction error, pp (mean absolute, 12 regions)", fontsize=9, color=TEXT)
    ax.set_ylim(0, max(b[1] for b in bars) * 1.22)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", colors=TEXT2, labelsize=8.5, length=0)
    ax.tick_params(axis="x", length=0, pad=6)
    fig.suptitle("Held-out error on specimens the model never saw", x=0.08, ha="left", fontsize=12,
                 color=TEXT, fontweight="bold")
    fig.text(0.08, 0.875, "Leave one specimen out, 3 specimens × 4 regions. Ours: mean of 3 training runs, "
             "black line = range over runs.\nBeam cost relative to one fast image (dwell × pixels, the "
             "challenge's cost proxy).", fontsize=8.5, color=TEXT2, linespacing=1.4)
    fig.subplots_adjust(top=0.82, bottom=0.22, left=0.08, right=0.98)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fig1_headline.{ext}")
    print({b[0].replace("\n", " "): round(b[1], 2) for b in bars})


if __name__ == "__main__":
    main()
