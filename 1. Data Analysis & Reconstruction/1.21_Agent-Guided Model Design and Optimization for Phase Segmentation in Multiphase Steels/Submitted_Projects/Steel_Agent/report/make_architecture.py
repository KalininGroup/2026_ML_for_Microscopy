"""Architecture figure (static PNG): frozen harness, loop per try, who does which step.

python report/make_architecture.py  -> report/figures/architecture.png
The numbers 1-3 in the figure match the numbered concepts in the summary and the README."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"
TEXT, TEXT2, LINE = "#191919", "#666666", "#c2c2c2"
B1, B2, B3, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"  # same colours as make_report.py
MODEL = {"Fable 5.2": "#6a4ce2", "Opus 5.5": "#f47230", "Haiku 5.5": "#00b894"}

STEPS = ["Summarise\npast tries", "Search\npapers", "Plan\none change", "Write code\nconfig + model.py",
         "Train in sandbox\nmax 15 min", "Keep or\ndiscard"]
ROWS = [
    ("B1 researcher-led", B1, [None] * 6),
    ("B2 single-LLM agent", B2, ["Fable 5.2"] * 4 + [None, "automatic"]),
    ("B3 task-dependent\nLLM selection", B3, ["Haiku 5.5", "Haiku 5.5", "Fable 5.2", "Opus 5.5", None, "automatic"]),
]
X0, W, GAP = 2.3, 1.75, 0.22  # first step column, column width, gap


def box(ax, x, y, w, h, text, face="white", edge=LINE, color=TEXT, size=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size, fontweight=weight)


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=TEXT2, linewidth=1.2, **kw))


def main():
    fig, ax = plt.subplots(figsize=(13.5, 6.6))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 7.0); ax.axis("off")
    col = lambda i: X0 + i * (W + GAP)
    right = col(5) + W

    # 1: frozen harness
    ax.text(0.15, 6.75, "①  Frozen harness and common baseline B0 (tag v-freeze): identical for B0, B1, B2, B3",
            fontsize=11, fontweight="bold", color=TEXT, va="center")
    box(ax, 0.15, 5.75, right - 0.15, 0.75,
        "171 SEM image-mask pairs (144 train / 20 val / 7 test, sealed with SHA-256)   ·   same data loader, "
        "training loop, metrics and logs\nB0 baseline = U-Net + ResNet34, never tuned (val mIoU 0.859)   ·   "
        "each variant edits only its own config.yaml + model.py",
        face="#f3f3f3", size=9)

    # 2: loop per try
    ax.text(0.15, 5.3, "②  Loop per try: 8 tries per variant, one change per try, the next try starts from the best kept state",
            fontsize=11, fontweight="bold", color=TEXT, va="center")
    ys = 4.15
    for i, s in enumerate(STEPS):
        box(ax, col(i), ys, W, 0.8, s, face="#eaf2fc", edge=B1, size=8.5, weight="bold")
        if i:
            arrow(ax, (col(i) - GAP, ys + 0.4), (col(i), ys + 0.4))
    # 3: who does which step
    ax.text(0.15, 3.65, "③  Who does each step (the only difference between the variants)",
            fontsize=11, fontweight="bold", color=TEXT, va="center")
    for r, (name, c, cells) in enumerate(ROWS):
        y = 2.85 - r * 0.72
        ax.text(0.15, y + 0.27, name, fontsize=9.5, fontweight="bold", color=c, va="center")
        for i, cell in enumerate(cells):
            if cell is None:
                continue
            if cell in MODEL:
                box(ax, col(i) + 0.15, y, W - 0.3, 0.55, cell, face=MODEL[cell], edge=MODEL[cell], color="white", weight="bold")
            else:
                box(ax, col(i) + 0.15, y, W - 0.3, 0.55, cell, face="white", edge=c, size=8.5)
    box(ax, col(0) + 0.15, 2.85, col(3) + W - 0.3 - col(0), 0.55,
        "three team members: every change must be backed by a published paper", face="white", edge=B1, size=8.5)
    box(ax, col(5) + 0.15, 2.85, W - 0.3, 0.55, "team", face="white", edge=B1, size=8.5)
    # shared cells: training and keep rule
    box(ax, col(4) + 0.15, 2.85 - 2 * 0.72, W - 0.3, 0.55 + 2 * 0.72, "same frozen\nharness,\nColab T4 GPU",
        face="#f3f3f3", size=8.5)
    ax.text(col(5) + W / 2, 1.05, "rule for all: keep only if\nval mIoU beats the best so far",
            fontsize=8, color=TEXT2, ha="center", va="center")

    # final evaluation
    y = 0.15
    labels = ["Best configuration\nof each variant", "Retrain with\nseeds 0, 1, 2", "Score on the 7 sealed\ntest images",
              "Report: accuracy, fraction error,\neffort, execution time, LLM use"]
    w = (right - 0.15 - 3 * 0.4) / 4
    for i, t in enumerate(labels):
        x = 0.15 + i * (w + 0.4)
        box(ax, x, y, w, 0.6, t, face="#f3f3f3", size=8.5)
        if i:
            arrow(ax, (x - 0.4, y + 0.3), (x, y + 0.3))
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
