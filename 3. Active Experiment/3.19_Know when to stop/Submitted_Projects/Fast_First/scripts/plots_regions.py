"""All-12-regions check: error with the fast scan vs the slow scan, per region.

For every region we show two dots on one row:
  light blue = error when we measure on the fast BSE scan (0.3 or 0.5 µs per pixel)
  dark blue  = error when we measure on the slow BSE scan (10 µs per pixel)
A line joins them. If the dark dot is left of the light one, the slow scan helped.
A black ring shows which of the two answers the smart policy kept: our trust rule
(Alexander's step 6, deciding one region at a time) or the starter's quality gate.
One panel per method, so methods can be compared row by row.

It also writes a table with the same numbers, plus each method's own risk score
from the fast scan (the starter's predicted error; for us the worry score), so we
can spot "confident errors" (low risk score, big error).

Run from the repository root:
    python scripts/plots_regions.py
    python scripts/plots_regions.py --results results/public results/public_otsu

Default: our method (results/trust_rule_full, made by plots_trust_rule.py) and
the starter's Otsu run (results/public_otsu). measure_*.py folders also work; they are
translated first (plots_convert.py) and have no ring, because they have no trust rule.

Needs the policies always_low and always_high in roi_results.csv.
The figure is sized for a report page (6.5 inches wide).
Saves figures/regions.png and figures/region_table.md.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save pictures to files instead of opening windows
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plots_common as common

TOLERANCE_PP = 5.0  # the starter's error tolerance (docs/evaluation.md)
GAP_BETWEEN_SPECIMENS = 0.8  # extra empty space between specimen groups, in rows
# The smart policy whose choice gets the ring, in order of preference: our trust rule
# (scripts/trust_rule.py, step 6: one region at a time) or the starter's quality gate (it ranks the
# regions of a specimen together, docs/evaluation.md point 5).
SMART_POLICIES = ["trust_rule", "quality_gate"]
FIGURE_WIDTH = 6.5  # inches: the width of the text on a report page
FONT_SIZE = 7.5
NAME_SPACE = 1.75  # inches on the left for the region names


def rows_for(rows, policy):
    """Return {region name: row} for one policy."""
    result = {}
    for row in rows:
        if row["policy"] == policy:
            result[row["roi"]] = row
    return result


def region_layout(regions):
    """Sort regions by specimen, give each a row position and a label.

    Returns a list of (region, y position, label). A small gap separates specimens.
    """
    ordered = sorted(regions, key=lambda r: (r["specimen"], r["roi"]))
    layout = []
    y = 0.0
    previous_specimen = None
    for region in ordered:
        if previous_specimen is not None and region["specimen"] != previous_specimen:
            y += GAP_BETWEEN_SPECIMENS
        layout.append((region, y, region["roi"]))  # fast-scan dwell per region: see region_table.md
        previous_specimen = region["specimen"]
        y += 1
    return layout


def smart_choice(rows):
    """Which answer the smart policy kept per region: (policy code, {region: 'fast' or 'slow'}).

    Returns (None, {}) if the results folder has no smart policy (for example a
    measure_*.py folder, which only has always fast and always slow).
    """
    policies = {row["policy"] for row in rows}
    for policy in SMART_POLICIES:
        if policy in policies:
            kept = {}
            for row in rows:
                if row["policy"] == policy:
                    kept[row["roi"]] = "slow" if "bse_high" in row["requested"] else "fast"
            return policy, kept
    return None, {}


def draw_panel(ax, rows, layout, title):
    """One dumbbell per region: fast-scan error -> slow-scan error, ring on the kept answer."""
    fast_rows = rows_for(rows, "always_low")
    slow_rows = rows_for(rows, "always_high")
    smart_policy, kept = smart_choice(rows)
    for region, y, _ in layout:
        fast_error = fast_rows[region["roi"]]["error_pp"]
        slow_error = slow_rows[region["roi"]]["error_pp"]
        # Gray line from one dot to the other, then the two dots on top.
        ax.plot([fast_error, slow_error], [y, y], color=common.AXIS_COLOR, linewidth=1.6, zorder=2)
        ax.plot(fast_error, y, "o", markersize=6.5, color=common.FAST_SCAN_COLOR,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.plot(slow_error, y, "o", markersize=6.5, color=common.SLOW_SCAN_COLOR,
                markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        # Black ring around the answer the smart policy kept.
        if region["roi"] in kept:
            kept_error = slow_error if kept[region["roi"]] == "slow" else fast_error
            ax.plot(kept_error, y, "o", markersize=10.5, markerfacecolor="none",
                    markeredgecolor=common.TEXT_COLOR, markeredgewidth=1.0, zorder=5)

    # Dashed line at the tolerance: dots left of it count as "good enough".
    ax.axvline(TOLERANCE_PP, color=common.SECONDARY_TEXT_COLOR, linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(f"{TOLERANCE_PP:g} pp tolerance", xy=(TOLERANCE_PP, 1.0),
                xycoords=("data", "axes fraction"), xytext=(3, 2), textcoords="offset points",
                color=common.SECONDARY_TEXT_COLOR, va="bottom")
    ax.set_title(title, loc="left", fontsize=FONT_SIZE + 0.5, pad=14)
    ax.set_xlabel("Error vs reference mask (pp)")
    common.style_axes(ax)
    ax.grid(False, axis="y")  # rows are categories; only vertical grid lines help


def draw_figure(results_folders, names, layout, output_file):
    """Small multiples: one panel per method, regions on the shared vertical axis."""
    plt.rcParams.update({"font.size": FONT_SIZE})
    figure, axes = plt.subplots(1, len(results_folders), figsize=(FIGURE_WIDTH, 4.6),
                                sharey=True, squeeze=False)
    axes = axes[0]
    highest_error = 0.0
    smart_names = []  # for the legend, e.g. "trust rule"
    for ax, folder, name in zip(axes, results_folders, names):
        rows = common.load_roi_rows(folder)
        draw_panel(ax, rows, layout, name)
        smart_policy = smart_choice(rows)[0]
        if smart_policy:
            smart_names.append(common.policy_label(smart_policy).lower().split(" (")[0])
        for row in rows:
            if row["policy"] in ("always_low", "always_high"):
                highest_error = max(highest_error, row["error_pp"])

    # Same x range in every panel, so lengths can be compared across panels.
    for ax in axes:
        ax.set_xlim(0, highest_error * 1.08)
    axes[0].set_yticks([y for _, y, _ in layout])
    axes[0].set_yticklabels([label for _, _, label in layout])
    axes[0].invert_yaxis()  # first region at the top

    legend_items = [
        Line2D([], [], marker="o", linestyle="none", markersize=6.5, color=common.FAST_SCAN_COLOR,
               label="Fast BSE scan (0.3 or 0.5 µs per pixel)"),
        Line2D([], [], marker="o", linestyle="none", markersize=6.5, color=common.SLOW_SCAN_COLOR,
               label="Slow BSE scan (10 µs per pixel)"),
    ]
    if smart_names:
        legend_items.append(Line2D([], [], marker="o", linestyle="none", markersize=10.5,
                                   markerfacecolor="none", markeredgecolor=common.TEXT_COLOR,
                                   markeredgewidth=1.0, label="Answer kept by the " + " / ".join(smart_names)))
    figure.legend(handles=legend_items, loc="lower left", bbox_to_anchor=(0.005, 0.0),
                  ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.3)
    figure.text(0.01, 0.975, "Per-region error: fast scan vs slow scan (each specimen held out)",
                fontsize=FONT_SIZE + 2, color=common.TEXT_COLOR, va="top", fontweight="bold")
    figure.text(0.01, 0.935,
                "Each row is one region. Dark dot left of light dot = the slow scan helped. "
                "Numbers: figures/region_table.md.",
                color=common.SECONDARY_TEXT_COLOR, va="top")
    # Keep NAME_SPACE inches on the left for the region names.
    figure.subplots_adjust(left=NAME_SPACE / FIGURE_WIDTH, right=0.98, top=0.84, bottom=0.2, wspace=0.08)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=300)
    plt.close(figure)
    print(f"Saved {output_file}")


def risk_text(row):
    """The method's risk score as text, or a dash if the method has no risk score."""
    if row["low_risk_score_pp"] in ("", "None"):
        return "–"
    return f"{float(row['low_risk_score_pp']):.1f}"


def write_table(results_folders, names, layout, output_file):
    """Markdown table: one row per region, three columns per method."""
    header = ["Region", "Specimen", "Fast dwell (µs)", "Reference (%)"]
    for name in names:
        header += [f"{name}: fast err (pp)", f"{name}: slow err (pp)", f"{name}: kept",
                   f"{name}: risk score (pp)"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    rows_per_method = [common.load_roi_rows(folder) for folder in results_folders]
    smart_per_method = [smart_choice(rows) for rows in rows_per_method]
    for region, _, _ in layout:
        roi = region["roi"]
        fast_dwell_us = region["views"]["bse_low"]["dwell_s"] * 1e6
        first_fast_row = rows_for(rows_per_method[0], "always_low")[roi]
        cells = [roi, region["specimen"], f"{fast_dwell_us:g}",
                 f"{100 * first_fast_row['reference_fraction']:.1f}"]
        for rows, (_, kept) in zip(rows_per_method, smart_per_method):
            fast_row = rows_for(rows, "always_low")[roi]
            slow_row = rows_for(rows, "always_high")[roi]
            cells += [f"{fast_row['error_pp']:.1f}", f"{slow_row['error_pp']:.1f}",
                      kept.get(roi, "–"), risk_text(fast_row)]
        lines.append("| " + " | ".join(cells) + " |")

    notes = [
        "",
        "fast err / slow err: |predicted - reference| carbide fraction, measured on the fast / slow BSE scan.",
        "kept: the answer the smart policy kept (our trust rule, or the starter's quality gate).",
        "risk score: computed from the fast scan without the answers. Starter: its predicted error. "
        "Ours: the worry score, max(nudge, disagree) (Alexander's step 8b). – = no risk score.",
        "A confident error is a region with a low risk score but a large real error.",
        "Made by scripts/plots_regions.py. Do not edit by hand; rerun the script.",
    ]
    output_file.write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    print(f"Saved {output_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", type=Path,
                        default=[Path("results/trust_rule_full"), Path("results/public_otsu")])
    parser.add_argument("--names", nargs="+", help="display names, one per results folder")
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    if args.names and len(args.names) != len(args.results):
        parser.error("Give exactly one name per results folder")

    # Translate measure_*.py folders into the starter's format if needed.
    folders = [common.ready_results_folder(folder, args.data) for folder in args.results]
    names = args.names or [common.method_name(folder) for folder in folders]

    layout = region_layout(common.load_regions(args.data))
    draw_figure(folders, names, layout, args.output / "regions.png")
    write_table(folders, names, layout, args.output / "region_table.md")


if __name__ == "__main__":
    main()
