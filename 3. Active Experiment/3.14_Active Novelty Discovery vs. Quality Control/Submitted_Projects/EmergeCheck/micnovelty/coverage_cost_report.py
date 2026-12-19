"""Render the short and extended horizons of the same discovery curve."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
import numpy as np

from .report import read_csv


def make_coverage_cost_report(output):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    values = np.array([float(row["mean_fraction"]) for row in read_csv(output / "mean_curve.csv")])
    finish = manifest["last_observed"]
    stop = float(values[finish])
    assert np.all(np.diff(values) >= 0) and np.all(values[finish:] == stop)
    checkpoints = (50, 100, 200)
    assert all(np.isclose(values[k], manifest["mean_fraction"][str(k)]) for k in checkpoints)

    ink, muted, teal, grid, pale = "#142639", "#475b6f", "#007965", "#dce5eb", "#e7f5ef"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 14, "text.color": ink,
                         "axes.labelcolor": ink, "axes.titlecolor": ink, "axes.titleweight": "bold",
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": muted}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.25), dpi=160, sharey=True)
        fig.subplots_adjust(left=.105, right=.966, top=.80, bottom=.225, wspace=.23)
        fig.text(.052, .927, "How many calls get us close to 100%?", fontsize=22, weight="bold")
        left.set_title("First 200 calls", loc="left", fontsize=18, pad=13)
        right.set_title("Extended replay", loc="left", fontsize=18, pad=13)
        left.set_ylabel("Reference regions discovered", labelpad=10)
        for ax in (left, right):
            ax.set_ylim(0, 106)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.set_xlabel("Calls per episode", labelpad=9)
            ax.grid(axis="y", color=grid, lw=.85)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(labelsize=13)

        short_end = checkpoints[-1]
        left.step(np.arange(short_end + 1), values[:short_end + 1] * 100, where="post", color=teal, lw=2.6)
        left.set_xlim(0, short_end * 1.08)
        left.set_xticks([0, 50, 100, 150, 200])
        for call in checkpoints:
            percentage = values[call] * 100
            left.plot(call, percentage, "o", ms=7.5, color=teal, mec="white", mew=1.2, zorder=4)
            left.annotate(f"{percentage:.1f}%", (call, percentage), xytext=(0, 12),
                          textcoords="offset points", ha="center", color=teal, fontsize=14, weight="bold")

        right.axvspan(short_end, finish, color=pale, lw=0)
        right.step(np.arange(finish + 1), values[:finish + 1] * 100, where="post", color=teal, lw=2.6)
        right.set_xlim(0, finish * 1.09)
        spacing = max(500, round(finish / 3 / 500) * 500)
        right.set_xticks([0, spacing, 2 * spacing, finish])
        right.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:,.0f}"))
        right.plot(finish, stop * 100, "o", ms=7.5, color=teal, mec="white", mew=1.2, zorder=4)
        right.annotate(f"{stop:.2%} at call {finish:,}",
                       (finish, stop * 100), xytext=(-10, -46), textcoords="offset points",
                       ha="right", color=teal, fontsize=14, weight="bold",
                       arrowprops={"arrowstyle": "-", "color": teal, "lw": 1.2,
                                   "shrinkA": 5, "shrinkB": 6})
        right.text(.96, .48, f"{finish / short_end:.1f}×",
                   transform=right.transAxes, fontsize=23, weight="bold", color=teal, ha="right")
        right.text(.96, .414, "the 200-call budget", transform=right.transAxes,
                   fontsize=12.5, color=muted, ha="right")

        fig.text(.055, .092, f"Mean over the same {manifest['episodes']} mixed-fault episodes. "
                 f"{manifest['complete']} reached 100%.", fontsize=12.5, color=ink)
        fig.text(.055, .045, "Each region counts once. Finished episodes contribute their final coverage.",
                 fontsize=11.5, color=muted)
        fig.savefig(output / "coverage_tradeoff.png", dpi=160)
        plt.close(fig)

    report = ["# Cost of completing discovery", "",
              "Extended replay of GP + QC with Matérn 5/2 on the same 60 mixed-fault episodes from the "
              "main benchmark. Cost is measured in spectroscopy calls per episode.", "",
              "| Calls available per episode | Mean discovery |", "|---:|---:|"]
    for call in (*checkpoints, finish):
        report.append(f"| {call:,} | {values[call]:.2%} |")
    report.extend(["", f"**{manifest['complete']} of {manifest['episodes']}** episodes reached 100%. "
                   f"The last increase in mean discovery occurred at call **{finish:,}**, "
                   f"**{finish / short_end:.1f} times** the 200-call budget. Each run ends when it completes "
                   "discovery or reaches its maximum demonstrable coverage.",
                   "", "A separate evaluator replay checks each reference region for an eligible reading. "
                   "The policy measures each pixel once, so a region counts as discoverable only when it contains "
                   "an eligible reading for that scenario. Finished episodes contribute their final fraction to "
                   "the mean. The stopping rule uses the reference regions retrospectively.", "",
                   "Run `python -m micnovelty coverage-cost --report-only` to redraw the figure from saved data. "
                   "Run `python -m micnovelty coverage-cost --workers 8` in the benchmark environment to repeat the replay."])
    if manifest["example"] is not None:
        row = manifest["example"]
        report.extend(["", f"For example, `{row['preset']}` with seed {row['seed']} found all "
                       f"{row['regions']} regions in {row['calls_to_100']:,} calls. This case is the lower "
                       "median among complete episodes that required more than 200 calls."])
    (output / "results.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
