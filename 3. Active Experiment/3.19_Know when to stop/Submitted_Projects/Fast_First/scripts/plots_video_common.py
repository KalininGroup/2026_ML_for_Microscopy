"""Shared helpers for the video pictures (scripts/plots_video_scene*.py).

The pictures are shown in a video, so each one is 1920 x 1080 pixels (16:9)
with big text and few words.

All six pictures look like one slide deck:
    dark navy background, white text
    bright blue  = ours
    orange       = warnings and mistakes
    the same small header top left: the scene number and a short title

No number is typed in by hand. The overall numbers are read from
figures/results_table.csv (the same table as figures/results_table.md).
"""

import csv
from pathlib import Path

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

# Alexander's step 2 script knows where the data is.
from measure_darkness import DATA

RESULTS_TABLE = Path("figures/results_table.csv")

FIGURE_SIZE = (16, 9)  # inches
DPI = 120              # 16 x 120 = 1920 pixels wide, 9 x 120 = 1080 pixels high

# Text sizes in points. On a 1080-pixel-high picture, 44 points is about 73 pixels.
BIG_TEXT = 44
MEDIUM_TEXT = 30
SMALL_TEXT = 22
HEADER_TEXT = 20

# The colours of the slide deck. The video scripts take their colours from here,
# not from plots_common.py (those are for the white pictures of the report).
BACKGROUND = "#0b1220"            # near-black navy
PANEL_COLOR = "#141e36"           # a little lighter than the background: a box behind text
FRAME_COLOR = "#33415f"           # thin frame around a photo, thin lines
GRID_COLOR = "#1f2b45"            # the horizontal lines of a chart: just visible, so the data stands out
TEXT_COLOR = "#ffffff"            # white
SECONDARY_TEXT_COLOR = "#9aa8c0"  # gray-blue: notes, axis labels
OURS_COLOR = "#4c9dff"            # bright blue: ours
WARNING_COLOR = "#f47230"         # orange: warnings and mistakes

# Two colours with one meaning each inside the photos, the same in every video picture.
# They are the colours the photos always had, so the photos themselves do not change.
CARBIDE_COLOR = "#00b894"  # aqua outline: the real carbide (the answer mask)
ANSWER_COLOR = "#257de0"   # blue fill: what the computer calls carbide

# The header: inches from the bottom-left corner.
HEADER_LEFT = 0.6
HEADER_Y = 8.5
FRAME_WIDTH = 0.025  # inches: 3 pixels


def table_error(block, policy):
    """Average error (MAE in pp) of one row of figures/results_table.csv."""
    with open(RESULTS_TABLE, newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["Block"] == block and row["Policy"] == policy:
                return float(row["MAE (pp)"])
    raise ValueError(f"No row '{block}' / '{policy}' in {RESULTS_TABLE}")


def load_answer(region_name):
    """The answer mask as a map: True where the pixel really is carbide."""
    return np.load(DATA / "labels" / f"{region_name}.npy").astype(bool)


def new_picture():
    """An empty dark 16:9 picture."""
    return plt.figure(figsize=FIGURE_SIZE, dpi=DPI, facecolor=BACKGROUND)


def add_box(fig, left, bottom, width, height):
    """Add a drawing area. All four numbers are in INCHES from the bottom-left corner."""
    return fig.add_axes([left / FIGURE_SIZE[0], bottom / FIGURE_SIZE[1],
                         width / FIGURE_SIZE[0], height / FIGURE_SIZE[1]])


def add_panel(fig, left, bottom, width, height, color=PANEL_COLOR, rounding=0.14):
    """Draw a filled box behind everything else. All numbers are in INCHES. rounding=0 gives sharp corners."""
    if rounding > 0:
        shape = f"round,pad=0,rounding_size={rounding}"
    else:
        shape = "square,pad=0"
    # dpi_scale_trans means: the numbers are inches. zorder=-1 means: below the photos and the text.
    fig.add_artist(FancyBboxPatch((left, bottom), width, height, boxstyle=shape, transform=fig.dpi_scale_trans,
                                  facecolor=color, edgecolor="none", zorder=-1))


def add_photo_box(fig, left, bottom, size, frame_color=FRAME_COLOR):
    """Add a square drawing area for a photo, with a thin frame around it.

    The frame lies outside the photo, so it does not cover any pixel of the photo.
    """
    add_panel(fig, left - FRAME_WIDTH, bottom - FRAME_WIDTH, size + 2 * FRAME_WIDTH, size + 2 * FRAME_WIDTH,
              color=frame_color, rounding=0)
    return add_box(fig, left, bottom, size, size)


def add_line(fig, x_start, y_start, x_end, y_end, color=FRAME_COLOR, width=1.5):
    """Draw a straight line. The positions are in INCHES, the width in points."""
    fig.add_artist(Line2D([x_start, x_end], [y_start, y_end], transform=fig.dpi_scale_trans, color=color,
                          linewidth=width, solid_capstyle="butt"))


def show_photo(ax, photo):
    """Show a photo in gray. Always the same gray scale (0 = black, 255 = white)."""
    ax.imshow(photo, cmap="gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def outline(ax, pixel_map, color=CARBIDE_COLOR, width=3):
    """Draw a line around the True areas of a map, with a thin dark edge so it shows on any gray."""
    lines = ax.contour(pixel_map, levels=[0.5], colors=[color], linewidths=width)
    lines.set_path_effects([patheffects.withStroke(linewidth=width + 2, foreground="#191919")])


def write(fig, x, y, text, size=MEDIUM_TEXT, color=TEXT_COLOR, weight="normal", align="center"):
    """Write text on the picture. x and y are in INCHES from the bottom-left corner."""
    fig.text(x / FIGURE_SIZE[0], y / FIGURE_SIZE[1], text, fontsize=size, color=color,
             fontweight=weight, ha=align, va="center")


def add_header(fig, scene_number, title):
    """The same small header on every picture, top left: the scene number and a short title.

    The titles are the scene titles of report/video_script_simple.md.
    """
    write(fig, HEADER_LEFT, HEADER_Y, f"{scene_number:02d}", size=HEADER_TEXT, color=SECONDARY_TEXT_COLOR,
          weight="bold", align="left")
    write(fig, HEADER_LEFT + 0.62, HEADER_Y, title, size=HEADER_TEXT, weight="bold", align="left")


def save_picture(fig, path):
    """Save the picture as a PNG of exactly 1920 x 1080 pixels."""
    fig.savefig(path, dpi=DPI, facecolor=BACKGROUND)
    plt.close(fig)
    print(f"Saved {path}")


def colour_in(photo, pixel_map, color=ANSWER_COLOR, strength=0.6):
    """Return the photo as a colour picture, with the True pixels of a map tinted in one colour."""
    gray = photo.astype(float) / 255
    picture = np.stack([gray, gray, gray], axis=-1)
    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    tint = np.array([red, green, blue])
    picture[pixel_map] = (1 - strength) * picture[pixel_map] + strength * tint
    return picture


def show_picture(ax, picture):
    """Show a colour picture (from colour_in) without axes."""
    ax.imshow(picture)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
