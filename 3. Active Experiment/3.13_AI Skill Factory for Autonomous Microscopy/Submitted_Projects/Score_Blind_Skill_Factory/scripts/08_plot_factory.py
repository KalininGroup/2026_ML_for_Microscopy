r"""08: plot the progress of one factory run.

Reads the log.csv that 07 leaves and draws how the score changed, one panel per task.
Without a folder, the newest run is used. The figure is progress.png in the same folder.

    .venv/bin/python scripts/08_plot_factory.py [results/factory_runs/<run folder>]

How to read the figure
    white dot    the start (the example, or the version adopted in the previous Loop) scored on that Loop's seeds
    blue dot     a version written by the LLM
    x            a version that broke a constraint (side effects, or failed review); never adopted, however high it scores
    black ring   the version adopted in that Loop
    dotted line  a new Loop (new seeds, that is, new specimen conditions)
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

BLUE, GRAY, INK, SUB = "#257de0", "#b9b9b9", "#191919", "#666666"


def latest_run():
    runs = sorted((ROOT / "results" / "factory_runs").glob("*/log.csv"), key=lambda p: p.stat().st_mtime)
    return runs[-1].parent


def read_log(run):
    with open(run / "log.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def folder_name(step):
    """Turn a log.csv step (start, try1, ...) into the folder name of the try (try0, try1, ...)."""
    return "try0" if step == "start" else step


def draw_task(ax, rows, task):
    """Lay out the scores of one task from left to right, across Loops."""
    x = 0
    for loop_no in sorted({int(r["loop"]) for r in rows}):
        mine = [r for r in rows if int(r["loop"]) == loop_no]
        scored = [r for r in mine if r["step"] == "start" or r["step"].startswith("try")]
        failed = {r["note"] for r in mine if r["step"] == "review" and r["audit"] != "pass"}
        adopted = {r["note"] for r in mine if r["step"] == "adopt"}

        if loop_no > 1:
            ax.axvline(x + 0.5, color=GRAY, linestyle=":", linewidth=1)
            ax.text(x + 0.6, 0.97, f"Loop {loop_no}", color=SUB, fontsize=9, va="top")

        xs = list(range(x + 1, x + 1 + len(scored)))
        ax.plot(xs, [float(r["score"]) for r in scored], color=BLUE, linewidth=1.2, zorder=2)

        for xi, r in zip(xs, scored):
            y = float(r["score"])
            face = "white" if r["step"] == "start" else BLUE
            ax.scatter(xi, y, s=46, facecolor=face, edgecolor=BLUE, linewidth=1.6, zorder=3, clip_on=False)
            if folder_name(r["step"]) in failed or int(r["side_effects"] or 0) > 0:
                ax.scatter(xi, y, s=70, marker="x", color=INK, linewidth=1.6, zorder=5, clip_on=False)
            if folder_name(r["step"]) in adopted:
                ax.scatter(xi, y, s=160, facecolor="none", edgecolor=INK, linewidth=1.2, zorder=4, clip_on=False)

        x += len(scored)

    ax.set_title(task, loc="left", fontsize=11.5, color=INK, pad=12)
    ax.set_xlim(0.3, x + 0.7)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel("order of scoring (start -> try 1, 2, ...)", color=SUB, fontsize=9)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SUB, length=0, labelsize=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRAY)


def main():
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
    rows = read_log(run)
    tasks = list(dict.fromkeys(r["task"] for r in rows))          # in the order they appear (= the factory's order)

    width = max(3.6 * len(tasks) + 1, 8)                         # wide enough for the note at the bottom
    fig, axes = plt.subplots(1, len(tasks), figsize=(width, 3.9),
                             sharey=True, facecolor="white", squeeze=False)

    for ax, task in zip(axes[0], tasks):
        draw_task(ax, [r for r in rows if r["task"] == task], task)

    axes[0][0].set_ylabel("score = success / (1 + s / 300)", color=SUB, fontsize=9.5)
    fig.text(0.012, 0.95, f"Skill factory progress ({run.name})", fontsize=13, color=INK)
    fig.text(0.012, 0.012, "white = start, blue = written by the LLM, x = broke a constraint (side effect or failed review)\n"
                           "ring = adopted version; a dotted line starts a new Loop (new specimen conditions)",
             fontsize=9, color=SUB, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.1, 1, 0.92))

    out = run / "progress.png"
    fig.savefig(out, dpi=150)
    print(out)


main()
