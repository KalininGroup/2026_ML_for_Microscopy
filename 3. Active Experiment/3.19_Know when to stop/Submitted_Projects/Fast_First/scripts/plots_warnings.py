"""Check Alexander's two warning lights on all 12 regions: do they flag the bad first guesses?

A warning light is a number computed WITHOUT the correct answer. Bigger = less sure.
A good one is big when the first guess (fast BSE scan, darkness only) is far off.
Alexander's trust rule (scripts/trust_rule.py) buys the slow scan when either light is on:
  nudge (step 5a, scripts/trust_nudge.py):
      how much the guess moves when the cut-off is nudged a little
  disagree (step 5c, scripts/trust_disagree.py):
      how far "darkness only" and "darkness + smoothness" are apart on the same fast scan

Three panels:
  1-2. each warning light against the real error of the first guess, one dot per region
  3.   "accept the calmest regions first": if we accept only the k calmest regions,
       how big is the error of the accepted ones? Lower is better.
       Two reference lines: perfect order (cheats: sorts by the real error) and random order.

The real error is only used to CHECK the warning lights, never to compute them.
Careful: this looks at all 12 regions at once, so it is a diagnostic. The trust rule
itself picks its limits on the training specimens only.

Panel 3 also shows the worry score = max(nudge, disagree), the single number
Alexander's step 8b ranks regions by.

The numbers come from results/trust_rule_full/decisions.csv, made by
plots_trust_rule.py with Alexander's functions.

Run from the repository root (after python scripts/plots_trust_rule.py):
    python scripts/plots_warnings.py

The figure is sized for a report page (6.5 inches wide).
Saves figures/warnings.png and figures/warnings_table.md.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save pictures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

import plots_common as common

DECISIONS = Path("results/trust_rule_full/decisions.csv")
OUTPUT = Path("figures")
TOLERANCE_PP = 5.0
LABEL_IF_ERROR_ABOVE = 10.0  # only name the regions whose first guess is badly off
FIGURE_WIDTH = 6.5  # inches: the width of the text on a report page
FONT_SIZE = 7

SIGNALS = [  # one scatter panel each
    ("nudge", "Nudge (step 5a)", common.METHOD_COLORS[0]),
    ("disagree", "Disagree (step 5c)", common.METHOD_COLORS[1]),
]
# Panel 3 and the table also use the worry score (Alexander's step 8b ranks regions by it).
ALL_SIGNALS = SIGNALS + [("worry", "Worry = max of both (step 8b)", common.METHOD_COLORS[2])]


def load_lights(path):
    """One entry per region: first guesses, the warning lights and the real error."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Make it first: python scripts/plots_trust_rule.py")
    results = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["region"] in results:
                raise ValueError(f"{row['region']} appears twice in {path}")
            results[row["region"]] = {
                "region": row["region"],
                "specimen": row["hidden_sample"],  # tested with its own specimen held out
                "guess_a": float(row["fast_guess_pct"]),  # darkness only (the first guess)
                "guess_b": float(row["fast_ds_guess_pct"]),  # darkness + smoothness, same fast scan
                "truth": float(row["true_pct"]),
                "error": float(row["fast_error_pp"]),
                "nudge": float(row["nudge_pp"]),
                "disagree": float(row["disagree_pp"]),
                "worry": float(row["worry_pp"]),
            }
    return list(results.values())


def accepted_error_curve(errors_in_order):
    """Mean error of the first k regions, for k = 1 .. all (accept the calmest first)."""
    curve = []
    total = 0.0
    for k, error in enumerate(errors_in_order, start=1):
        total += error
        curve.append(total / k)
    return curve


def draw_scatter(ax, results, key, title, color):
    """One dot per region: warning light (x) against real error of the first guess (y)."""
    warnings = [r[key] for r in results]
    errors = [r["error"] for r in results]
    rank_agreement = spearmanr(warnings, errors).statistic

    ax.plot(warnings, errors, "o", markersize=6, color=color,
            markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    # Name only the regions where the first guess is badly off; text on the side with more room.
    right_edge = max(warnings) * 1.08
    for r in results:
        if r["error"] > LABEL_IF_ERROR_ABOVE:
            on_left = r[key] > 0.5 * right_edge
            ax.annotate(r["region"], xy=(r[key], r["error"]), xytext=(-5 if on_left else 5, 0),
                        textcoords="offset points", va="center", ha="right" if on_left else "left",
                        fontsize=FONT_SIZE - 0.5, color=common.TEXT_COLOR)
    ax.axhline(TOLERANCE_PP, color=common.SECONDARY_TEXT_COLOR, linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(f"{TOLERANCE_PP:g} pp tolerance", xy=(1.0, TOLERANCE_PP), xycoords=("axes fraction", "data"),
                xytext=(0, 2), textcoords="offset points", ha="right", va="bottom",
                fontsize=FONT_SIZE - 0.5, color=common.SECONDARY_TEXT_COLOR)
    ax.set_title(f"{title}\nrank agreement with real error: {rank_agreement:+.2f}",
                 loc="left", fontsize=FONT_SIZE + 0.5)
    ax.set_xlabel("Warning light (pp), bigger = less sure")
    ax.set_ylabel("Real error of the first guess (pp)")
    ax.set_xlim(0, right_edge)
    ax.set_ylim(bottom=0)
    common.style_axes(ax)
    return rank_agreement


def draw_accept_calmest(ax, results):
    """Accept the k calmest regions; plot the mean error of the accepted ones."""
    count = len(results)
    coverage = [100 * k / count for k in range(1, count + 1)]
    overall_error = np.mean([r["error"] for r in results])

    for key, title, color in ALL_SIGNALS:
        in_order = sorted(results, key=lambda r: r[key])  # calmest first
        curve = accepted_error_curve([r["error"] for r in in_order])
        ax.plot(coverage, curve, "-o", color=color, linewidth=1.5, markersize=3.5,
                markeredgecolor="white", markeredgewidth=0.6, label=title.split(" (")[0], zorder=3)

    # Reference lines: random order (no information) and perfect order (cheats: uses the answers).
    # They are named in the legend; the curves leave no free space for labels next to the lines.
    ax.axhline(overall_error, color=common.SECONDARY_TEXT_COLOR, linewidth=1.0,
               linestyle=(0, (4, 3)), zorder=1, label="Random order")
    perfect = accepted_error_curve(sorted(r["error"] for r in results))
    ax.plot(coverage, perfect, color=common.SECONDARY_TEXT_COLOR, linewidth=1.0,
            linestyle=(0, (1, 2)), zorder=2, label="Best possible order")  # sorts by the real error

    ax.set_title("Accept the calmest regions first\n(all 12 pooled; lower is better)",
                 loc="left", fontsize=FONT_SIZE + 0.5)
    ax.set_xlabel("Coverage: regions accepted (%)")
    ax.set_ylabel("Error of the accepted first guesses (pp)")
    ax.set_xlim(0, 105)
    ax.set_ylim(bottom=0)
    # Upper right, nudged right and with short handles: the blue curve drops steeply just left of it.
    ax.legend(frameon=False, fontsize=FONT_SIZE - 0.5, loc="upper right", handlelength=1.1,
              bbox_to_anchor=(1.04, 1.02), borderaxespad=0.0)
    common.style_axes(ax)


def write_table(results, rank_agreements, output_file):
    """Markdown table: one row per region, sorted from worst to best first guess."""
    lines = [
        "| Region | Specimen | Reference (%) | First guess, darkness (%) | Darkness + smoothness (%) "
        "| Real error of first guess (pp) | Nudge warning (pp) | Disagree warning (pp) | Worry (pp) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: r["error"], reverse=True):
        lines.append(f"| {r['region']} | {r['specimen']} | {r['truth']:.1f} | {r['guess_a']:.1f} | "
                     f"{r['guess_b']:.1f} | {r['error']:.1f} | {r['nudge']:.1f} | {r['disagree']:.1f} | "
                     f"{r['worry']:.1f} |")
    lines += [
        "",
        "Rank agreement (Spearman) between each warning light and the real error, 12 regions: "
        + ", ".join(f"{title} {rank_agreements[key]:+.2f}" for key, title, _ in ALL_SIGNALS) + ".",
        "+1 = the warning light orders the regions exactly like their real errors; 0 = no relation.",
        "Both guesses use the fast BSE scan; settings picked with the region's own specimen held out.",
        "Warning lights are computed without the answers. Worry = max(nudge, disagree).",
        "From results/trust_rule_full/decisions.csv (plots_trust_rule.py).",
        "Made by scripts/plots_warnings.py. Do not edit by hand; rerun the script.",
    ]
    output_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {output_file}")


def main():
    plt.rcParams.update({"font.size": FONT_SIZE})
    results = load_lights(DECISIONS)

    figure, axes = plt.subplots(1, 3, figsize=(FIGURE_WIDTH, 2.9), layout="constrained")
    rank_agreements = {}
    for ax, (key, title, color) in zip(axes[:2], SIGNALS):
        rank_agreements[key] = draw_scatter(ax, results, key, title, color)
    rank_agreements["worry"] = spearmanr([r["worry"] for r in results], [r["error"] for r in results]).statistic
    draw_accept_calmest(axes[2], results)
    figure.suptitle("Do the warning lights flag the bad first guesses? (fast BSE scan, darkness only)",
                    x=0.0, ha="left", fontsize=FONT_SIZE + 2,
                    color=common.TEXT_COLOR, fontweight="bold")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / "warnings.png", dpi=300)
    plt.close(figure)
    print(f"Saved {OUTPUT / 'warnings.png'}")
    write_table(results, rank_agreements, OUTPUT / "warnings_table.md")


if __name__ == "__main__":
    main()
