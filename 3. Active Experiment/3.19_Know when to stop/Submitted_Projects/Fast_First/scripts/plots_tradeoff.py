"""Main figure: error against cost. Do the warning lights pick the right regions?

The challenge asks for the error-cost-coverage tradeoff at several budgets,
compared with a random choice at the same budget (docs/evaluation.md, point 10).
For every method (ours and the starter) the figure shows:
  - always fast scan (cheapest) and always slow scan (most expensive),
  - ours, worry order (Alexander's step 8b): the slow scan for the 1, 2 or 3
    most worrying regions of each specimen, one point per budget, on a line,
  - decision rules (star): our trust rule (step 6, one region at a time) and
    the starter's quality gate (it ranks the regions of a specimen together:
    a "batch allocation policy", docs/evaluation.md point 5),
  - the fair control: a random choice with exactly the same number of slow scans
    per held-out specimen (hollow diamond: exact average over all random picks).
    For the worry order the diamonds are on a dashed line with a light band;
    next to a star there is a thin bar. Band and bar reach from the lowest to
    the highest error of ALL possible random picks (every way to place, in each
    specimen, as many slow scans as the policy bought there; see
    all_random_picks in plots_random_seeds.py). Until Dec 16 they showed seeds
    0-19 only, which are just 4 to 6 different picks (DECISIONS.md, Worker 2
    note on the random control),
  - the best possible choice with the same number of slow scans: it has no
    marker (the chart has no room), but it is the lower edge of the band at a
    worry-order point and the lower end of a bar. Its numbers are in the table.
    It uses the answers, so it is not a method: it is the best any warning
    light could do.
A point below the dashed line picked better regions than the average random
pick. A worry-order point cannot be below the band, and a star cannot be below
its bar: the lower end is the luckiest pick there is. Between the worry-order
points the band is only a straight line. How many random picks beat each point
is in figures/results_table.md.

Coverage (the share of regions that get an answer) is 100% for every point
except the starter's "quality gate + abstain". Its error is far above the rest,
so it is drawn at the top edge with its real numbers written next to it.

Run from the repository root:
    python scripts/plots_trust_rule.py      (first; makes results/trust_rule_full)
    python scripts/plots_tradeoff.py
    python scripts/plots_tradeoff.py --results results/trust_rule results/public

A results folder can be a plots_trust_rule.py output, Alexander's
save_trust_results.py output (results/trust_rule: the same numbers, no IoU),
a run_baseline.py output or a measure_*.py output (translated first, see
plots_convert.py). At most 3 folders.
The figure is sized for a report page: 6.5 inches wide.
Saves figures/tradeoff.png and figures/tradeoff_table.md.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save pictures to files instead of opening windows
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation

import plots_common as common
from plots_random_seeds import (SEEDS, all_random_picks, best_possible_result, exact_random_result, random_seed_range,
                                seed_results)

# What a policy does decides its marker. The legend and the table follow this order.
ROLE_ORDER = ["fast", "ranked", "rule", "random", "best", "slow", "abstain", "other"]
ROLE_MARKERS = {"fast": "o", "ranked": "^", "rule": "*", "random": "D", "slow": "s", "abstain": "v", "other": "P"}
ROLE_LEGEND = {
    "fast": "Always fast scan",
    "ranked": "Worry order: 1, 2 or 3 slow scans per specimen",
    "rule": "Decision rule: trust rule, quality gate",
    "random": "Random choice, same number of slow scans",
    "slow": "Always slow scan",
    "abstain": "Gives up on some regions",
    "other": "Other policy",
}
RULE_NAMES = {"trust_rule": "trust rule", "quality_gate": "quality gate"}

FIGURE_WIDTH = 6.5  # inches: the width of the text on a report page
FIGURE_HEIGHT = 5.0
FONT_SIZE = 7.5  # points; still readable when the figure fills the page width
MARKER_SIZE = 7
STAR_SIZE = 11  # a star looks smaller than a circle of the same size
BAND_OPACITY = 0.14  # the band of the random picks is a light tint of the method color
DODGE_POINTS = 9  # a rule's random control is drawn this far right of it (same cost, on the page only)
DASHED = (0, (4, 2.5))


def policy_role(policy_code, result):
    """Sort a policy into: fast, ranked, rule, slow, abstain or other."""
    if result["coverage"] < 0.995:
        return "abstain"
    if policy_code == "always_low":
        return "fast"
    if policy_code == "always_high":
        return "slow"
    if common.worry_count(policy_code) is not None:
        return "ranked"
    if policy_code in RULE_NAMES:
        return "rule"
    return "other"


def make_point(method, policy, role, result, slow_scans, pixels):
    """One marker: a policy, or the random / best possible control of a policy."""
    return {
        "method": method,
        "policy": policy,  # for a control: the policy whose number of slow scans it copies
        "role": role,
        "result": result,
        "slow_scans": slow_scans,
        "count": common.worry_count(policy),  # slow scans per specimen (worry order only)
        "seed_range": None,  # random control only: lowest and highest MAE of seeds 0-19 (table column)
        "picks_range": None,  # random control only: lowest and highest MAE of ALL random picks (band or bar)
        "note": "",
        "error_pp": result["mae_pp"],
        "cost": result["cost_proxy"] / pixels,  # µs of beam time per pixel
        "coverage_percent": 100 * result["coverage"],
    }


def collect_points(folder, name, pixels, data_folder):
    """Turn one results folder into points and its bar-to-beat value.

    One point per policy. Every policy that chooses regions (worry order, rule)
    also gets its random control and, for the worry order, the best possible
    choice. Both are made from the rows (plots_random_seeds.py), so any folder
    in the starter's format works.
    """
    summary = common.load_summary(folder)
    rows = common.load_roi_rows(folder)
    regions = common.load_regions(data_folder)
    slow_scans = common.slow_scan_counts(rows)

    # The starter saved its random control for one seed only; check we rebuild that number exactly.
    benchmark_note = ""
    if "random_upgrade" in summary["policies"]:
        seeds = seed_results(folder, data_folder)
        benchmark_note = f"benchmark seed {seeds['benchmark_seed']} alone: {seeds['benchmark_error']:.2f} pp"

    points = []
    bar_to_beat = None
    for code, result in summary["policies"].items():
        if code == "training_mean":
            bar_to_beat = result["mae_pp"]  # not a point: it becomes the dashed bar-to-beat line
            continue
        if code == "random_upgrade":
            continue  # replaced below: exact average and range of all random picks, plus seeds 0-19
        if result["mae_pp"] is None:
            print(f"Skipping {name} / {code}: it accepted no region, so it has no error")
            continue
        role = policy_role(code, result)
        points.append(make_point(name, code, role, result, slow_scans[code], pixels))
        if role in ("ranked", "rule"):
            random_point = make_point(name, code, "random", exact_random_result(rows, regions, code),
                                      slow_scans[code], pixels)
            seeds = random_seed_range(rows, regions, code)
            random_point["seed_range"] = (seeds["min"], seeds["max"])
            all_picks = all_random_picks(rows, regions, code)
            random_point["picks_range"] = (all_picks["min"], all_picks["max"])
            if code == "quality_gate":
                random_point["note"] = benchmark_note
            points.append(random_point)
        if role == "ranked":
            points.append(make_point(name, code, "best", best_possible_result(rows, regions, code),
                                     slow_scans[code], pixels))
    return points, bar_to_beat


def label_text(point, is_first_method):
    """The short text written next to a marker (selected points only)."""
    error = point["error_pp"]
    role = point["role"]
    if role == "fast":
        return f"always fast {error:.2f}"
    if role == "slow":
        return f"always slow {error:.2f}"
    if role == "ranked":
        return f"{point['count']} per specimen: {error:.2f}"
    if role == "rule":
        return f"{RULE_NAMES[point['policy']]} {error:.2f}"
    if not is_first_method:
        return None  # the starter's controls are in the table; the chart is busy there
    if role == "random" and point["count"] in (None, 1):
        return f"random {error:.2f}"
    if role in ("random", "best"):
        return None  # the other random numbers and the best possible choice are in the table
    return f"{common.policy_label(point['policy'])} {error:.2f}"


def label_place(point, bar_to_beat):
    """Where the label goes: (shift right, shift up) in points, horizontal and vertical alignment.

    Simple rules that keep labels off the lines: the worry-order line falls steeply
    from 'always fast' and then runs almost flat, with the random line above it,
    so below and to the left of a worry-order point there is free room.
    """
    role = point["role"]
    if role == "fast":
        return 5, 5, "left", "bottom"
    if role == "slow":
        if bar_to_beat is not None and 0 < point["error_pp"] - bar_to_beat < 1.5:
            return 3, 6, "right", "bottom"
        return 3, -6, "right", "top"
    if role == "ranked":
        return -3, -5, "right", "top"  # below left
    if role == "rule":
        return -8, 0, "right", "center"  # left: its random control sits on the right
    if role == "random":
        if point["count"] is None:
            return DODGE_POINTS + 6, 0, "left", "center"
        return 5, 4, "left", "bottom"
    return 7, 0, "left", "center"


def draw_lines(ax, points, color):
    """Lines of one method: worry order (solid) and its random control (dashed + band of all random picks).

    Both start at 'always fast' and end at 'always slow': with no or all slow
    scans there is nothing to choose, so the two meet there.
    """
    ends = [p for p in points if p["role"] in ("fast", "slow")]
    for role, style, width in (("ranked", "-", 1.4), ("random", DASHED, 1.1)):
        middle = [p for p in points if p["role"] == role and p["count"] is not None]
        if not middle:
            continue
        path = sorted(middle + ends, key=lambda p: p["cost"])
        costs = [p["cost"] for p in path]
        ax.plot(costs, [p["error_pp"] for p in path], color=color, linewidth=width, linestyle=style, zorder=2)
        if role == "random":
            # The band: from the luckiest to the unluckiest of all random picks. At 'always fast'
            # and 'always slow' there is only one way to pick, so the band closes to a point there.
            lowest = [p["picks_range"][0] if p["picks_range"] else p["error_pp"] for p in path]
            highest = [p["picks_range"][1] if p["picks_range"] else p["error_pp"] for p in path]
            ax.fill_between(costs, lowest, highest, color=color, alpha=BAND_OPACITY, linewidth=0, zorder=1)


def draw_figure(points, bar_to_beat, method_colors, output_file):
    """One panel: error (up) against cost (right)."""
    plt.rcParams.update({"font.size": FONT_SIZE})
    figure, ax = plt.subplots(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
    first_method = next(iter(method_colors))

    # Which points fit on the chart. Abstain points far above are drawn at the top edge.
    on_chart = [p for p in points if p["role"] != "abstain"]
    y_top = max(max(p["error_pp"], p["picks_range"][1] if p["picks_range"] else 0) for p in on_chart) * 1.12
    if bar_to_beat is not None:
        y_top = max(y_top, bar_to_beat * 1.12)
    if any(p["error_pp"] > y_top for p in points):
        y_top *= 1.12  # extra room at the top for the note of a point that is off the chart
    x_right = max(p["cost"] for p in points) * 1.06

    for method, color in method_colors.items():
        draw_lines(ax, [p for p in points if p["method"] == method], color)

    for point in points:
        role = point["role"]
        if role == "best":
            continue  # the best possible choice is in the table only
        color = method_colors[point["method"]]
        y = point["error_pp"]
        off_chart = y > y_top
        if off_chart:
            y = y_top  # drawn at the top edge, real number in the label

        # A rule's random control is drawn a little to the right of the rule, with a thin bar
        # from the luckiest to the unluckiest of all random picks.
        dodge = DODGE_POINTS if role == "random" and point["count"] is None else 0
        on_page = ax.transData + ScaledTranslation(dodge / 72, 0, figure.dpi_scale_trans)
        if dodge and point["picks_range"]:
            ax.plot([point["cost"]] * 2, point["picks_range"], transform=on_page, color=color,
                    linewidth=2.2, alpha=0.3, solid_capstyle="butt", zorder=2)
        hollow = role == "random"  # the control is drawn open, the policies filled
        size = STAR_SIZE if role == "rule" else MARKER_SIZE - (1 if hollow else 0)
        ax.plot(point["cost"], y, transform=on_page, marker=ROLE_MARKERS[role], markersize=size, color=color,
                markerfacecolor="white" if hollow else color,
                markeredgecolor=color if hollow else "white", markeredgewidth=1.2 if hollow else 0.8,
                linestyle="none", zorder=3 if hollow else 4, clip_on=False)

        # Text next to the marker.
        if off_chart:
            text = (f"{common.policy_label(point['policy'])}: {point['error_pp']:.1f} pp (off the chart),\n"
                    f"answers only {point['coverage_percent']:.0f}% of regions")
            ax.annotate(text, xy=(point["cost"], y), xytext=(7, 3), textcoords="offset points",
                        ha="left", va="top", color=common.SECONDARY_TEXT_COLOR, annotation_clip=False)
            continue
        text = label_text(point, point["method"] == first_method)
        if text:
            dx, dy, ha, va = label_place(point, bar_to_beat)
            ax.annotate(text, xy=(point["cost"], y), xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, color=common.TEXT_COLOR)

    # The bar to beat.
    if bar_to_beat is not None:
        ax.axhline(bar_to_beat, color=common.SECONDARY_TEXT_COLOR, linewidth=1.0, linestyle=DASHED, zorder=1)
        ax.annotate(f"Training-mean guess {bar_to_beat:.2f} pp (bar to beat)", xy=(0.99, bar_to_beat),
                    xycoords=("axes fraction", "data"), xytext=(0, -3), textcoords="offset points",
                    ha="right", va="top", color=common.SECONDARY_TEXT_COLOR)

    ax.set_xlim(0, x_right)
    ax.set_ylim(0, y_top)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # whole numbers on the error axis
    ax.set_xlabel("Cost: beam time per pixel, all scans of a region added up (µs)")
    ax.set_ylabel("Error (MAE, percentage points)")
    common.style_axes(ax)

    # Legend under the chart: color = method (a short thick line), shape or line = policy.
    handles = [Line2D([], [], color=color, linewidth=5) for color in method_colors.values()]
    labels = list(method_colors)
    gray = common.SECONDARY_TEXT_COLOR
    for role in ROLE_ORDER:
        if role == "best" or not any(p["role"] == role for p in points):
            continue
        if role == "random":
            band = Patch(facecolor=gray, alpha=BAND_OPACITY * 2, linewidth=0)
            line = Line2D([], [], marker="D", markersize=MARKER_SIZE - 1, color=gray, markerfacecolor="white",
                          linestyle=DASHED, linewidth=1.1)
            handles.append((band, line))
        elif role == "ranked":
            handles.append(Line2D([], [], marker="^", markersize=MARKER_SIZE, color=gray, linewidth=1.4))
        else:
            size = STAR_SIZE if role == "rule" else MARKER_SIZE
            handles.append(Line2D([], [], marker=ROLE_MARKERS[role], markersize=size, linestyle="none", color=gray))
        labels.append(ROLE_LEGEND[role])
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.085, 0.075), ncol=2,
                  frameon=False, columnspacing=2.0, handletextpad=0.6, handlelength=2.6)

    # Title, subtitle and the notes at the bottom.
    figure.text(0.085, 0.965, "Error vs cost: which regions deserve the slow scan?",
                fontsize=FONT_SIZE + 2, color=common.TEXT_COLOR, va="top", fontweight="bold")
    figure.text(0.085, 0.928,
                "Each specimen held out in turn; MAE averaged per specimen, then over the 3 specimens. "
                "Lower is better.",
                color=common.SECONDARY_TEXT_COLOR, va="top")
    notes = ("Random choice, same number of slow scans per specimen: diamond = exact average of all possible "
             "random picks;\nband or bar = their full range, from lowest to highest error.")
    if any(p["role"] == "rule" for p in points):
        notes += " A rule's random choice is drawn just right of its star (same cost)."
    figure.text(0.085, 0.012, notes, fontsize=FONT_SIZE - 1, color=gray, linespacing=1.4)

    figure.subplots_adjust(left=0.085, right=0.98, top=0.885, bottom=0.305)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=300)
    plt.close(figure)
    print(f"Saved {output_file}")


def format_number(value, decimals=2):
    """Show a number with fixed decimals, or a dash if there is no value."""
    if value is None:
        return "–"
    return f"{value:.{decimals}f}"


def table_policy_name(point):
    """Name of a point in the table: the policy, or which policy a control copies."""
    name = common.policy_label(point["policy"])
    if point["role"] == "random":
        return f"Random, same slow scans as: {name}"
    if point["role"] == "best":
        return f"Best possible (uses the answers), same slow scans as: {name}"
    return name


def write_table(points, bar_to_beat, output_file):
    """Write the plotted points as a Markdown table, one row per point.

    The ends of the band and of the bars are not in this table (they are in
    figures/results_table.md). Its last column is the range over seeds 0-19
    (docs/evaluation.md point 10).
    """
    specimens = []
    for point in points:
        for entry in point["result"]["per_specimen"]:
            if entry["specimen"] not in specimens:
                specimens.append(entry["specimen"])

    header = ["Method", "Policy", "Slow scans (of 12)", "MAE (pp)"]
    header += [f"MAE {name}" for name in specimens]
    header += ["Cost (µs/pixel)", "Coverage (%)", "IoU", "Wrong stops (% of all)",
               "Wrong stops (% of accepted)", f"Random: seeds {SEEDS[0]}-{SEEDS[-1]} (min-max)"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * (len(header) - 2)]

    # Per method: by cost, and each policy followed by its controls.
    methods = list(dict.fromkeys(p["method"] for p in points))
    control_order = {"random": 1, "best": 2}
    ordered = sorted(points, key=lambda p: (methods.index(p["method"]), p["role"] == "abstain",
                                            round(p["cost"], 6), p["policy"], control_order.get(p["role"], 0)))
    notes_needed = []
    for point in ordered:
        result = point["result"]
        error_by_specimen = {e["specimen"]: e["mae_pp"] for e in result["per_specimen"]}
        wrong_stops = result["wrong_stop_fraction_of_all"]
        wrong_stops_accepted = result["wrong_stop_fraction_of_accepted"]
        seed_range = point["seed_range"]
        policy = table_policy_name(point)
        if point["note"]:
            policy += " *"
            notes_needed.append(f"\\* {point['method']}, {policy[:-2]}: {point['note']}.")
        cells = [point["method"], policy, format_number(point["slow_scans"], 0), format_number(point["error_pp"])]
        cells += [format_number(error_by_specimen.get(name)) for name in specimens]
        cells += [
            format_number(point["cost"], 2),
            format_number(point["coverage_percent"], 0),
            format_number(result["iou"]),
            format_number(None if wrong_stops is None else 100 * wrong_stops, 0),
            format_number(None if wrong_stops_accepted is None else 100 * wrong_stops_accepted, 0),
            f"{seed_range[0]:.2f}-{seed_range[1]:.2f}" if seed_range else "–",
        ]
        lines.append("| " + " | ".join(cells) + " |")

    notes = [
        "",
        f"Bar to beat (training-mean guess): {format_number(bar_to_beat)} pp.",
        "MAE over accepted regions: averaged within each held-out specimen, then over specimens.",
        "Random rows: exact average over all random picks with the same number of slow scans per specimen "
        "as the policy named (so wrong stops can be fractions of a region).",
        "Best possible rows: the same number of slow scans per specimen, given to the regions where the slow "
        "scan lowers the error most. Needs the answers, so it is a ceiling, not a method.",
        "Wrong stops: accepted regions more than 5 pp off, as a share of all regions / of accepted regions.",
    ] + notes_needed + ["Made by scripts/plots_tradeoff.py. Do not edit by hand; rerun the script."]
    output_file.write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    print(f"Saved {output_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", type=Path,
                        default=[Path("results/trust_rule_full"), Path("results/public_otsu")],
                        help="results folders: plots_trust_rule.py, save_trust_results.py, run_baseline.py "
                             "or measure_*.py output (max 3)")
    parser.add_argument("--names", nargs="+", help="display names, one per results folder")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()

    # Check the inputs before doing any work.
    if len(args.results) > len(common.METHOD_COLORS):
        parser.error("At most 3 results folders: more colors would be hard to tell apart")
    if args.names and len(args.names) != len(args.results):
        parser.error("Give exactly one name per results folder")

    # Translate measure_*.py folders into the starter's format if needed.
    folders = [common.ready_results_folder(folder, args.data) for folder in args.results]
    names = args.names or [common.method_name(folder) for folder in folders]

    # Color follows the method, in the order the folders were given.
    method_colors = {}
    for index, name in enumerate(names):
        method_colors[name] = common.METHOD_COLORS[index]

    pixels = common.pixels_per_region(args.data)
    points = []
    bars = []
    for folder, name in zip(folders, names):
        folder_points, bar_to_beat = collect_points(folder, name, pixels, args.data)
        points += folder_points
        if bar_to_beat is not None:
            bars.append(bar_to_beat)

    # Every starter folder reports the same training-mean error (same data, same folds).
    if len({round(b, 6) for b in bars}) > 1:
        print(f"Warning: training-mean errors differ between folders: {bars}")
    bar_to_beat = bars[0] if bars else None

    draw_figure(points, bar_to_beat, method_colors, args.output / "tradeoff.png")
    write_table(points, bar_to_beat, args.output / "tradeoff_table.md")


if __name__ == "__main__":
    main()
