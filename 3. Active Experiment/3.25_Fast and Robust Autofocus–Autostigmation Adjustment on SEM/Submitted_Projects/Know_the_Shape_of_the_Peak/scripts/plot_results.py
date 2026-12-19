"""Figure for the report: exact success against the step budget.

The numbers are the fold means of the result table in README.md.
Run: python scripts/plot_results.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = [5, 10, 25, 50]
SERIES = [  # label, colour, values per budget (None: not run), label offset in points
    ("My method, sharpness + blur direction", "#257de0", [0.345, 0.743, 0.878, 0.902], 6),
    ("My method, sharpness only", "#f47230", [0.070, 0.545, 0.858, 0.898], -9),
    ("My method, acquisition date held out", "#00b894", [0.239, 0.572, 0.826, 0.835], -24),
    ("Best kit baseline per budget", "#666666", [None, None, 0.155, 0.788], -39),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    x = range(len(BUDGETS))
    for label, colour, values, offset in SERIES:
        pts = [(i, v) for i, v in zip(x, values, strict=True) if v is not None]
        ax.plot(*zip(*pts, strict=True), color=colour, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.annotate(label, (pts[-1][0], 0.9), xytext=(10, offset), textcoords="offset points",
                    color="#191919", fontsize=8, va="center")
        ax.plot([pts[-1][0] + 0.07], [0.9], alpha=0)  # keep room for the labels
        ax.annotate("●", (pts[-1][0], 0.9), xytext=(3, offset), textcoords="offset points",
                    color=colour, fontsize=8, va="center")
    ax.set_xticks(list(x), [str(b) for b in BUDGETS])
    ax.set_xlim(-0.2, 4.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Step budget (images per episode, including the first)", color="#191919", fontsize=9)
    ax.set_ylabel("Exact success", color="#191919", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666", labelsize=8, length=0)
    fig.tight_layout()
    out = Path(__file__).resolve().parents[1] / "docs/figures/success_by_budget.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
