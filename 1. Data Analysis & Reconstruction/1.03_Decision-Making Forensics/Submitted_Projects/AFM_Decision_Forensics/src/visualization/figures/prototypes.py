"""Plots the highest- and lowest-reward windows of the whole scan for each GPT formula.

Run: python -m src.visualization.figures.prototypes → results/final/prototypes_gpt.png"""

import pickle

import matplotlib.pyplot as plt
import numpy as np

from src.data.feature_table import load_table
from src.data.loading import GPT_TRACES, PATCH, RESULTS, SHORT, agent_image
from src.data.window_grid import load_window_grid, spread_out
from src.models.standardize import Standardizer
from src.visualization.style import INK, save

TOP, BOTTOM = 12, 6


def main() -> None:
    results = pickle.loads((RESULTS / "final" / "_results.pkl").read_bytes())
    table = load_table()
    grid = load_window_grid()
    Zg = Standardizer(table).transform(grid).to_numpy()
    corners = grid[["row", "col"]].to_numpy()
    image = agent_image()
    fig, axes = plt.subplots(len(GPT_TRACES), TOP + BOTTOM + 1, figsize=(TOP + BOTTOM + 2, 1.25 * len(GPT_TRACES) + 0.6),
                             gridspec_kw={"width_ratios": [1] * TOP + [0.4] + [1] * BOTTOM})
    for row, trace in enumerate(GPT_TRACES):
        subset, w = results[trace]["formula"]
        score = Zg[:, subset] @ w
        best = spread_out(np.argsort(-score), corners, TOP)
        worst = spread_out(np.argsort(score), corners, BOTTOM)
        for col, i in enumerate(best + [None] + worst):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if i is None:
                ax.axis("off")
                continue
            r, c = corners[i]
            ax.imshow(image[r : r + PATCH, c : c + PATCH], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_ylabel(SHORT[trace], rotation=0, ha="right", va="center", fontsize=11, color=INK)
    axes[0, TOP // 2].set_title("highest reward (what the agent wants)", fontsize=10, color=INK, loc="left")
    axes[0, TOP + 1 + BOTTOM // 2].set_title("lowest reward", fontsize=10, color=INK)
    fig.suptitle("Prototypes: windows of the whole scan that each agent's compact formula scores highest / lowest",
                 color=INK, y=1.02)
    save(fig, "prototypes_gpt.png", root=RESULTS / "final")


if __name__ == "__main__":
    main()
