"""Video scene 5, "Does it work?": the error against the number of slow photos we buy.

This is the report's figure (figures/tradeoff.png) made simple for the video.
Only what the voice talks about is on it:

    blue line       our method: always fast, then the slow photo for the 1, 2 or 3
                    most worrying spots of each sample (3, 6, 9 of 12), then always slow
    big triangle    our picks with 3 slow photos, with a glow around it and the biggest
                    label: this is the number the voice is about
    orange hollow   random picks with the same 3 slow photos: the exact average
    diamond         over all random picks (the "random" row of the results table)

Left out on purpose, to keep the picture simple (all of it is in figures/tradeoff.png):
the trust rule, the starter, the random picks for 6 and 9 slow photos, and how much
the random picks spread. A single random pick can be much better or much worse than
the average shown here.

The report's figure has beam time on the bottom axis. Here it is the number of
slow photos, which is easier to say in a video. It is the same picture as long as
every slow photo adds the same beam time. The script checks that in the table
and stops if it is not true.

Every number is read from figures/results_table.csv.

Run from the repository root:
    python scripts/plots_video_scene5.py
Saves figures/video_scene5.png
"""

import csv
from pathlib import Path

from plots_video_common import (BACKGROUND, FRAME_COLOR, GRID_COLOR, MEDIUM_TEXT, OURS_COLOR, RESULTS_TABLE,
                                SECONDARY_TEXT_COLOR, SMALL_TEXT, TEXT_COLOR, WARNING_COLOR, add_box, add_header,
                                new_picture, save_picture, write)

OUTPUT = Path("figures/video_scene5.png")
HEADER = "Does it work?"  # the scene title in report/video_script_simple.md

# Our rows in the results table: the block name starts like this.
OUR_BLOCK = "Ours: decisions"

# The points of the blue line, in the order they are drawn.
LINE_POLICIES = [
    "Always fast scan",
    "Worry order, 1 slow scan per specimen",
    "Worry order, 2 slow scans per specimen",
    "Worry order, 3 slow scans per specimen",
    "Always slow scan",
]
OUR_PICK = "Worry order, 1 slow scan per specimen"  # the point the voice talks about

LINE_WIDTH = 8
BIG_MARKER = 24
SMALL_MARKER = 17
HERO_TEXT = 56    # points: the label of our picks, the biggest text on the picture
LABEL_TEXT = 26   # points: the three other labels

# The chart goes up to this error. The labels were placed by hand for errors up to HIGHEST_ERROR_THAT_FITS.
TOP_OF_CHART = 12.6
HIGHEST_ERROR_THAT_FITS = 10.5


def read_our_rows():
    """The rows of our method in figures/results_table.csv, in the order of the file."""
    our_rows = []
    with open(RESULTS_TABLE, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["Block"].startswith(OUR_BLOCK):
                our_rows.append(row)
    if not our_rows:
        raise ValueError(f"No rows that start with '{OUR_BLOCK}' in {RESULTS_TABLE}")
    return our_rows


def find_row(rows, policy):
    """The row of one policy."""
    for row in rows:
        if row["Policy"] == policy:
            return row
    raise ValueError(f"No row '{policy}' in {RESULTS_TABLE}")


def random_row_after(rows, policy):
    """The random control of a policy: in the table it is the row right below the policy."""
    for index, row in enumerate(rows):
        if row["Policy"] == policy:
            row_below = rows[index + 1]
            if "random" not in row_below["Policy"]:
                raise ValueError(f"The row below '{policy}' is not its random control")
            return row_below
    raise ValueError(f"No row '{policy}' in {RESULTS_TABLE}")


def check_every_slow_photo_costs_the_same(rows):
    """Stop if counting slow photos is not the same as measuring beam time.

    The cost of always fast is the fast photos alone. Every other policy adds
    slow photos. If each slow photo adds the same beam time, then
    (extra beam time) / (number of slow photos) is the same for every policy.
    """
    fast_cost = float(find_row(rows, "Always fast scan")["Cost (µs/pixel)"])
    cost_per_slow_photo = []
    for policy in LINE_POLICIES[1:]:
        row = find_row(rows, policy)
        extra_cost = float(row["Cost (µs/pixel)"]) - fast_cost
        cost_per_slow_photo.append(extra_cost / int(row["Slow scans (of 12)"]))
    if max(cost_per_slow_photo) - min(cost_per_slow_photo) > 0.01:
        raise ValueError("Slow photos do not all add the same beam time, so the bottom axis would mislead. "
                         "Use beam time on the bottom axis instead.")


def draw_axes(ax, slow_photos):
    """A quiet chart: faint horizontal lines, no box around it."""
    most_photos = slow_photos[-1]  # always slow: all 12
    ax.set_facecolor(BACKGROUND)
    ax.set_xlim(-0.075 * most_photos, 1.11 * most_photos)
    ax.set_ylim(0, TOP_OF_CHART)
    ax.set_xticks(slow_photos)
    ax.set_yticks([0, 5, 10])  # few lines, so that no line runs through a label
    ax.tick_params(labelsize=SMALL_TEXT, colors=SECONDARY_TEXT_COLOR, length=0, pad=10)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=2)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(FRAME_COLOR)
    ax.spines["bottom"].set_linewidth(2)
    ax.set_xlabel(f"Slow photos we buy (of {most_photos})", fontsize=MEDIUM_TEXT - 4, color=SECONDARY_TEXT_COLOR,
                  labelpad=14)
    ax.set_ylabel("Average error (points off)", fontsize=MEDIUM_TEXT - 4, color=SECONDARY_TEXT_COLOR, labelpad=14)


def label(ax, x, y, name, number, size=LABEL_TEXT, name_color=SECONDARY_TEXT_COLOR):
    """Write a name in normal letters and its number in bold white on one line. The two parts meet at x."""
    ax.text(x, y, name + " ", fontsize=size, color=name_color, ha="right", va="center")
    ax.text(x, y, number, fontsize=size, color=TEXT_COLOR, fontweight="bold", ha="left", va="center")


def small_note(ax, x, y, text):
    """One small gray line under a label."""
    ax.text(x, y, text, fontsize=SMALL_TEXT, color=SECONDARY_TEXT_COLOR, ha="left", va="center")


def main():
    rows = read_our_rows()
    check_every_slow_photo_costs_the_same(rows)

    # The blue line: slow photos bought and average error of each policy.
    slow_photos = []
    errors = []
    for policy in LINE_POLICIES:
        row = find_row(rows, policy)
        slow_photos.append(int(row["Slow scans (of 12)"]))
        errors.append(float(row["MAE (pp)"]))

    # The four numbers the voice says.
    fast_error = float(find_row(rows, "Always fast scan")["MAE (pp)"])
    slow_error = float(find_row(rows, "Always slow scan")["MAE (pp)"])
    our_row = find_row(rows, OUR_PICK)
    our_photos = int(our_row["Slow scans (of 12)"])
    our_error = float(our_row["MAE (pp)"])
    random_error = float(random_row_after(rows, OUR_PICK)["MAE (pp)"])

    # The labels below were placed by hand. Stop if a new number no longer fits the layout.
    if max(errors + [random_error]) > HIGHEST_ERROR_THAT_FITS:
        raise ValueError(f"An error is above {HIGHEST_ERROR_THAT_FITS} points: place the labels again.")

    fig = new_picture()
    add_header(fig, 5, HEADER)
    write(fig, 0.6, 7.8, "Fair test: tune on two samples, test on the third.  Lower is better.",
          size=SMALL_TEXT + 2, color=SECONDARY_TEXT_COLOR, align="left")

    ax = add_box(fig, 1.75, 1.45, 13.6, 5.75)
    draw_axes(ax, slow_photos)

    # Random picks with the same 3 slow photos: an orange hollow diamond at their average.
    ax.plot(our_photos, random_error, marker="D", markersize=BIG_MARKER - 2, color=WARNING_COLOR,
            markerfacecolor=BACKGROUND, markeredgewidth=5, linestyle="none", zorder=4)

    # Our line, with a mark at every point: circle = always fast, triangles = worry order, square = always slow.
    # Every mark has a thin edge in the background colour, so it stands clear of the line.
    ax.plot(slow_photos, errors, color=OURS_COLOR, linewidth=LINE_WIDTH, solid_capstyle="round", zorder=3)
    for photos, error, policy in zip(slow_photos, errors, LINE_POLICIES):
        if policy == "Always fast scan":
            marker, size = "o", BIG_MARKER
        elif policy == "Always slow scan":
            marker, size = "s", BIG_MARKER - 2
        elif policy == OUR_PICK:
            marker, size = "^", BIG_MARKER + 10
            # Our picks are what this picture is about: a soft glow behind the mark.
            ax.plot(photos, error, marker="o", markersize=70, color=OURS_COLOR, alpha=0.25, markeredgecolor="none",
                    linestyle="none", zorder=2)
        else:
            marker, size = "^", SMALL_MARKER
        ax.plot(photos, error, marker=marker, markersize=size, color=OURS_COLOR, markeredgecolor=BACKGROUND,
                markeredgewidth=3, linestyle="none", zorder=5)

    # The four labels, each next to its mark. Our picks get the biggest label by far.
    # 9.95 is written as "10", like the voice says it (and like scene 3).
    # (Do not change :.0f to :.1f here: Python would write 9.9, because 9.95 is stored as 9.9499...)
    label(ax, 2.05, 11.05, "Always fast:", f"{fast_error:.0f} points off")
    label(ax, 6.45, random_error, "Random picks:", f"{random_error:.1f} points off")
    small_note(ax, 3.55, random_error - 0.95, "a random spot of each sample (average of all picks)")
    label(ax, 6.87, 3.0, "Our picks:", f"{our_error:.1f} points off", size=HERO_TEXT, name_color=TEXT_COLOR)
    small_note(ax, 2.62, 1.5, "the most worrying spot of each sample")
    label(ax, 9.75, 5.95, "Always slow:", f"{slow_error:.1f} points off")

    save_picture(fig, OUTPUT)


if __name__ == "__main__":
    main()
