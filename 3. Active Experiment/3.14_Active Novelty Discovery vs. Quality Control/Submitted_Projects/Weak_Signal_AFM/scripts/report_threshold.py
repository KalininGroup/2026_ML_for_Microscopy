"""Summarise results/threshold.csv: tables on the screen and the figure results/threshold.png."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from plots import AXIS, GRID, INK, MUTED

DEFAULT = 3.0
REGIONS = {  # name in the CSV -> label, marker, colour (checked for colour-blind readers)
    "given": ("given spot", "o", "#257de0"),
    "conducting": ("conducting region", "s", "#c2410c"),
    "insulating": ("insulating region", "^", "#00a6a6"),
}
COUNTS = (*(f"measured_{name}" for name in REGIONS), *(f"confirmed_{name}" for name in REGIONS), "novel_inside",
          "novel_outside", "novel_artifact", "injected", "caught", "false_alarms", "neighbours", "repeats", "follow_ups")


def total(*keys):
    return lambda row: sum(int(row[key]) for key in keys)


CONFIRMED = total(*(f"confirmed_{name}" for name in REGIONS))
EXTRA = total("neighbours", "repeats")


def by_seed(rows, value):
    """The mean of value(row) for each seed. The strategies share a seed's starting points and added artifacts, so one
    seed, not one run, is the independent observation."""
    seeds = sorted({int(row["seed"]) for row in rows})
    return np.array([np.mean([value(row) for row in rows if int(row["seed"]) == seed]) for seed in seeds])


def mean_se(values):
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")


def map_error(row):
    return float(row["map_error"])


def summarise(rows):
    """One summary per threshold. Counts are added up over the runs; differences are paired by seed."""
    groups = {z: [row for row in rows if float(row["z"]) == z] for z in sorted({float(row["z"]) for row in rows})}
    if len({tuple(sorted((row["strategy"], int(row["seed"])) for row in group)) for group in groups.values()}) != 1:
        raise ValueError("every threshold needs the same runs")
    out = []
    for z, group in groups.items():
        changes = [map_error(row) - float(row["plain_error"]) for row in group]
        change, change_se = mean_se(by_seed(group, lambda row: map_error(row) - float(row["plain_error"])))
        row = {"z": z, "runs": len(group), **{key: sum(int(r[key]) for r in group) for key in COUNTS},
               "map_error": float(np.mean([map_error(r) for r in group])), "change": change, "change_se": change_se,
               "better_in": sum(c < 0 for c in changes)}
        if DEFAULT in groups:
            for name, value in (("error_vs_default", map_error), ("confirmed_vs_default", CONFIRMED)):
                row[name] = mean_se(by_seed(group, value) - by_seed(groups[DEFAULT], value))
        out.append(row)
    return out


def table_text(summary):
    lines = ["| Threshold | Regions confirmed (given / conducting / insulating) | Novelties outside the regions | "
             "Extra measurements per run (neighbours + repeats) | Follow-ups per run | Artifacts caught | Normal curves called artifact | "
             "Map error | Against no checks (± SE), runs improved | Against threshold 3 (± SE) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in summary:
        n = row["runs"]
        versus = "-" if row["z"] == DEFAULT else "{:+.3f} ± {:.3f}".format(*row["error_vs_default"])
        lines.append(f"| {row['z']:g} | {' / '.join(str(row[f'confirmed_{name}']) for name in REGIONS)} of {n} | {row['novel_outside']} | "
                     f"{(row['neighbours'] + row['repeats']) / n:.1f} | {row['follow_ups'] / n:.1f} | {row['caught']} of {row['injected']} | "
                     f"{row['false_alarms']} | {row['map_error']:.3f} | {row['change']:+.3f} ± {row['change_se']:.3f}, {row['better_in']} of {n} | {versus} |")
    return "\n".join(lines)


def figure(rows):
    """What a lower threshold buys (left) and what it costs (right), against the measurements spent on checking."""
    groups = {z: [row for row in rows if float(row["z"]) == z] for z in sorted({float(row["z"]) for row in rows})}
    extra = np.array([np.mean([EXTRA(row) for row in group]) for group in groups.values()])
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))

    def line(ax, value, label, marker, colour):
        centre, error = np.array([mean_se(by_seed(group, value)) for group in groups.values()]).T
        ax.errorbar(extra, centre, yerr=error, color=colour, marker=marker, markersize=7, linewidth=2, elinewidth=1,
                    markeredgecolor="white", markeredgewidth=1)
        ax.annotate(label, (extra[0], centre[0]), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=9)

    for name, (label, marker, colour) in REGIONS.items():
        line(left, lambda row: 100 * int(row[f"confirmed_{name}"]), label, marker, colour)
    line(right, lambda row: 100 * int(row["novel_outside"]), "", "o", MUTED)
    left.set_title("Lower threshold: more regions confirmed", loc="left", color=INK, fontsize=11, pad=24)
    right.set_title("The cost: more novelty calls elsewhere", loc="left", color=INK, fontsize=11, pad=24)
    left.set_ylabel("Runs that confirmed the region (%)")
    right.set_ylabel("Novelty calls elsewhere, per 100 runs")
    for ax in (left, right):
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(int(np.ceil(extra.min() - 0.3)), int(extra.max()) + 2))
        ax.set_xlim(extra.min() - 0.3, extra.max() + (1.6 if ax is left else 0.5))
        ax.set_xlabel("Extra measurements for checking, per run of 50")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED)
        for z, x in zip(groups, extra):
            ax.axvline(x, color=AXIS if z == DEFAULT else GRID, linewidth=1, linestyle="--", zorder=0)
            ax.annotate(f"{z:g}" + (" (now)" if z == DEFAULT else ""), (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", ha="center", color=INK if z == DEFAULT else MUTED, fontsize=9,
                        fontweight="bold" if z == DEFAULT else "normal")
        ax.annotate("threshold", (0, 1), xycoords="axes fraction", xytext=(-6, 4), textcoords="offset points", ha="right", color=MUTED, fontsize=9)
    fig.tight_layout()
    return fig


def load():
    with (ROOT / "results" / "threshold.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    rows = load()
    for name, keep in (("Check: the first runs (seeds 0-19)", lambda seed: seed < 20),
                       ("Result: fresh runs (seeds 100-199)", lambda seed: seed >= 100)):
        chosen = [row for row in rows if keep(int(row["seed"]))]
        print(f"\n{name}\n{table_text(summarise(chosen))}")
        for strategy in dict.fromkeys(row["strategy"] for row in chosen):
            print(f"\n{name}, {strategy}\n{table_text(summarise([row for row in chosen if row['strategy'] == strategy]))}")
    figure([row for row in rows if int(row["seed"]) >= 100]).savefig(ROOT / "results" / "threshold.png", dpi=150)
    print("\nwrote results/threshold.png")
