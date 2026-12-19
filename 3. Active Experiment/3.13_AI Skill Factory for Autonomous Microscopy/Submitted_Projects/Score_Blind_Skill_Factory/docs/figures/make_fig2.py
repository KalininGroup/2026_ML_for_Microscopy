"""Figure 2: score per try of the C2 aperture line (run 1218-022033_center_c2_aperture_A), read from its log.csv.

    usage: python docs/figures/make_fig2.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/factory_runs/1218-022033_center_c2_aperture_A"
OUT = Path(__file__).resolve().parent / "fig2_c2_progress"
BLUE, ORANGE, INK, MUTED, GRID = "#0072B2", "#D55E00", "#222222", "#666666", "#DDDDDD"

rows = list(csv.DictReader(open(RUN / "log.csv")))
verdict = {int(r["loop"]): r["audit"] for r in rows if r["step"] == "review"}
points = [(int(r["loop"]), r["step"], float(r["score"])) for r in rows if r["step"] == "start" or r["step"].startswith("try")]
last_try = {loop: max(i for i, p in enumerate(points) if p[0] == loop) for loop in verdict}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(6.3, 3.7), dpi=300)
loops = sorted({p[0] for p in points})
for loop in loops:
    idx = [i for i, p in enumerate(points) if p[0] == loop]
    ax.plot(idx, [points[i][2] for i in idx], color=BLUE, lw=2, zorder=2)
    ax.text((idx[0] + idx[-1]) / 2, 1.50, f"Loop {loop}", ha="center", va="center", color=INK, fontsize=10.5, fontweight="bold")
    if loop != loops[0]:
        ax.axvline(idx[0] - 0.5, color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
for i, (loop, step, score) in enumerate(points):
    start = step == "start"
    ax.plot(i, score, "o", ms=8, mfc="white" if start else BLUE, mec=BLUE, mew=2, zorder=3)
    reviewed = verdict.get(loop) and i == last_try.get(loop)
    if reviewed and verdict[loop] == "fail":
        ax.plot(i, score, "x", ms=13, mec=ORANGE, mew=3.2, zorder=4)
    if reviewed and verdict[loop] == "pass":
        ax.plot(i, score, "o", ms=15, mfc="none", mec=ORANGE, mew=2.2, zorder=4)

notes = {1: "scores 0.981 on the twin,\nbut the reviewer rejects it", 2: "fixed in one try,\npasses the review", 3: "passes on\nnew seeds"}
for loop in loops:                                    # what happened in each Loop, under its heading
    idx = [i for i, p in enumerate(points) if p[0] == loop]
    ax.text((idx[0] + idx[-1]) / 2, 1.40, notes[loop], ha="center", va="top", color=INK, fontsize=9, linespacing=1.15)

ax.set_xticks(range(len(points)))
ax.set_xticklabels(["start" if s == "start" else s.replace("try", "try ") for _, s, _ in points])
ax.set_xlim(-0.5, len(points) - 0.35)
ax.set_ylim(-0.08, 1.58)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_ylabel("score on the twin")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
ax.tick_params(axis="both", length=0, colors=INK)

legend = [Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=BLUE, mew=2, label="version the Loop starts from"),
          Line2D([], [], marker="o", ls="", ms=8, mfc=BLUE, mec=BLUE, mew=2, label="version written by the writer"),
          Line2D([], [], marker="x", ls="", ms=10, mec=ORANGE, mew=3, label="reviewer: fail"),
          Line2D([], [], marker="o", ls="", ms=12, mfc="none", mec=ORANGE, mew=2.2, label="reviewer: pass (adopted)")]
fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=9.5, handletextpad=0.4, columnspacing=1.6,
           bbox_to_anchor=(0.5, 0.055))
fig.text(0.5, 0.025, "A rejected version is not adopted, so Loop 2 starts again from the empty skill.", ha="center", va="center",
         color=MUTED, fontsize=8.5)
fig.subplots_adjust(left=0.10, right=0.99, top=0.99, bottom=0.31)
for ext in ("png", "svg", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300)
print(OUT.with_suffix(".png"))
