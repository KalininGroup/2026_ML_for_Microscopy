"""Plots the one-page summary per GPT agent: prototypes, compact formula and accuracy.

Run: python -m src.visualization.figures.summary_figure → results/final/summary_figure.png"""

import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.feature_table import load_table
from src.data.loading import GPT_TRACES, PATCH, RESULTS, SHORT, agent_image
from src.data.window_grid import load_window_grid, spread_out
from src.models.standardize import Standardizer
from src.visualization.style import AVOIDS, GRID, INK, INK_SECONDARY, NEUTRAL, PREFERS, SERIES, save, style

TAGLINES = {
    "gpt_decision_trace_0": "one clean domain wall, few walls, no regular stripes",
    "gpt_decision_trace_1": "calm, medium-grey domain interiors",
    "gpt_decision_trace_2": "even, periodic (vertical) stripe domains",
}
N_PROTO = 6


def main() -> None:
    results = pickle.loads((RESULTS / "final" / "_results.pkl").read_bytes())
    acc = pd.read_csv(RESULTS / "final" / "accuracy.csv")
    ens = pd.read_csv(RESULTS / "experiments" / "ensemble.csv")
    terms = pd.read_csv(RESULTS / "final" / "formulas.csv")
    table, grid, image = load_table(), load_window_grid(), agent_image()
    Zg = Standardizer(table).transform(grid).to_numpy()
    corners = grid[["row", "col"]].to_numpy()

    fig = plt.figure(figsize=(17, 11))
    rows = fig.subfigures(len(GPT_TRACES), 1, hspace=0.08)
    for sub, trace in zip(rows, GPT_TRACES):
        label = SHORT[trace]
        protos, card, bars = sub.subfigures(1, 3, width_ratios=[1.25, 1.1, 0.9])
        axes = protos.subplots(2, N_PROTO // 2)
        subset, w = results[trace]["formula"]
        best = spread_out(np.argsort(-(Zg[:, subset] @ w)), corners, N_PROTO)
        for ax, i in zip(axes.ravel(), best):
            r, c = corners[i]
            ax.imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        protos.suptitle(f"{label}: {TAGLINES[trace]}", fontsize=12, weight="bold", color=INK, x=0.02, ha="left")

        ax = card.subplots()
        d = terms[terms["trace"] == label].sort_values("importance_nats", ascending=False).head(6).iloc[::-1]
        colors = [PREFERS if v == "prefers" else AVOIDS if v == "avoids" else NEUTRAL for v in d["verdict"]]
        ax.barh(np.arange(len(d)), d["weight"], color=colors, height=0.6, zorder=2)
        ax.set_yticks(np.arange(len(d)), d["term"], fontsize=9)
        ax.axvline(0, color="#c2c2c2", lw=1)
        ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_title("reward formula (top terms; blue prefers, red avoids)", fontsize=9, color=INK_SECONDARY)
        style(ax)

        ax = bars.subplots()
        a = acc[acc["trace"] == label].set_index("method")["top1"]
        blend = ens[(ens["trace"] == label) & (ens["model"] == "blend 50/50")]["top1"].iloc[0]
        values = {"random": 0.05, "compact\nformula": a["compact formula"], "full\nmodel": a["full model (21 terms)"],
                  "CNN": a["cnn: pixels"], "blend": blend}
        colors = ["#c2c2c2", SERIES[1], SERIES[0], SERIES[5], SERIES[6]]
        b = ax.bar(range(len(values)), np.array(list(values.values())) * 100, color=colors, width=0.65, zorder=2)
        ax.bar_label(b, labels=[f"{v:.0%}" for v in values.values()], fontsize=8, padding=2)
        ax.set_xticks(range(len(values)), list(values), fontsize=8)
        ax.set_ylim(0, 60)
        ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.set_title("top-1 on unseen decisions (%)", fontsize=9, color=INK_SECONDARY)
        style(ax)
    fig.suptitle("What each GPT agent values — prototypes it would pick, its reward formula, and prediction accuracy",
                 fontsize=14, color=INK, y=1.045)
    save(fig, "summary_figure.png", root=RESULTS / "final")


if __name__ == "__main__":
    main()
