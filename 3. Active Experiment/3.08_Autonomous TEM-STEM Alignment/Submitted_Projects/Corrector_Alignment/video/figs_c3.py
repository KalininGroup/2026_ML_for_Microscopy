# figure for the c3 video: assets/fig_twinfork.png, mean twin score per tuner vs source size on the forked
# TEM-view (align/results/twinfork.txt, corrector-ronch seeds 1-10)
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = Path(__file__).resolve().parent / "assets"
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#dddddd"
plt.rcParams.update({"font.size": 15, "font.family": "Calibri", "axes.edgecolor": "#999999",
                     "axes.spines.top": False, "axes.spines.right": False})

import re
R = Path(__file__).resolve().parents[1] / "align" / "results"


def means(path):
    """{(source sd, arm): (mean score, aligned string)} from the summary lines of a twin-fork run."""
    out = {}
    for m in re.finditer(r"^src ([\d.]+) (\w+): mean score ([\d.]+), aligned (\d+/10)", path.read_text(), re.M):
        out[(float(m[1]), m[2])] = (float(m[3]), m[4])
    return out


# earlier run (60-image entry, scan at 1 and 2 A), overridden by the final run where it has the cell
M = means(R / "twinfork.txt") | means(R / "twinfork_final.txt") | means(R / "twinfork_scan0.txt")
SRC = [0.05, 1.0, 2.0, 3.0, 5.0]
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for i, s in enumerate(SRC):
    for arm, dx, col, lab in (("ring", -0.2, ORANGE, "Ronchigram tuner (our entry)"), ("scan", 0.2, BLUE, "4D scan tuner")):
        if (s, arm) not in M:
            continue
        v, ok = M[(s, arm)]
        ax.bar(i + dx, max(v, 0.6), 0.38, color=col, label=lab if (s == 1.0) else None)
        ax.text(i + dx, v - 8 if v > 12 else v + 2, ok, ha="center", fontsize=12, color="white" if v > 12 else INK)
ax.set_xticks(range(len(SRC))); ax.set_xticklabels(["~0", "1", "2", "3", "5"]); ax.set_xlabel("source size, sd (Å)")
ax.set_ylabel("twin score, mean of 10 seeds"); ax.set_ylim(0, 100)  # the twin score tops out at 100
ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=12)
ax.set_title("Official TEM-view twin, source blur added", fontsize=15, color=INK)
fig.savefig(A.parent.parent / "packaging" / "fig_summary.png", dpi=200, bbox_inches="tight")
fig.savefig(A / "fig_twinfork.png", dpi=150, bbox_inches="tight"); plt.close(fig)
