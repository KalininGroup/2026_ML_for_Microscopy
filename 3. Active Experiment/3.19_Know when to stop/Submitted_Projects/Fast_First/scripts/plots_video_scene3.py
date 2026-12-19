"""Video scene 3, "How we measure": one fast photo in 3 steps.

    photo  ->  blurred  ->  carbide coloured in

These are the steps of Alexander's step 2 (scripts/measure_darkness.py): blur
the photo, let Otsu pick a cut-off for THIS photo, call every darker pixel
carbide. The blur strength is the one the fair test used for this region
(results/trust_rule_full/decisions.csv). The script stops if its carbide % is
not exactly the one Alexander's function gives.

Text on the picture, read from figures/results_table.csv:
    Fast photo, darkness:               the row "Darkness only (step 2) on the fast scan"
    Slow photo, darkness + smoothness:  the row "Darkness + smoothness (step 3) on the slow scan"

Run from the repository root (results/trust_rule_full must exist, see figures/README.md):
    python scripts/plots_video_scene3.py
Saves figures/video_scene3.png
"""

from pathlib import Path

from scipy import ndimage

# The starter's helpers and Alexander's step 2 functions.
from reliable_sem.core import normalize, otsu
from measure_darkness import load_photo, measure_carbide_percent

from plots_examples import DECISIONS, load_decisions
from plots_video_common import (BIG_TEXT, MEDIUM_TEXT, OURS_COLOR, SECONDARY_TEXT_COLOR, add_header, add_panel,
                                add_photo_box, colour_in, new_picture, save_picture, show_photo, show_picture,
                                table_error, write)

OUTPUT = Path("figures/video_scene3.png")
HEADER = "How we measure"             # the scene title in report/video_script_simple.md
REGION = "Q980_9h_AC_Detail_Vilella"  # the third photo of scene 2
VIEW = "bse_low"                      # the fast BSE photo

PHOTO_SIZE = 4.1   # inches: side of each square picture
GAP = 0.9          # inches between two pictures (room for an arrow)
PHOTO_BOTTOM = 3.3
MEASUREMENTS = "Ours: measurement only (no decisions)"  # the block of the results table we read from

# The two boxes with our results, under the photos. Inches from the bottom-left corner.
BOX_BOTTOM = 0.55
BOX_HEIGHT = 2.25
BOX_GAP = 0.3
LEFT_BOX_WIDTH = 5.9   # the right box gets the rest: its first line is longer


def result_box(fig, left, width, name, number):
    """One box with a blue left edge (blue = ours): a name on top, a big number below."""
    add_panel(fig, left, BOX_BOTTOM, width, BOX_HEIGHT, color=OURS_COLOR)   # only its left edge stays visible
    add_panel(fig, left + 0.09, BOX_BOTTOM, width - 0.09, BOX_HEIGHT)
    middle = left + 0.045 + width / 2
    write(fig, middle, BOX_BOTTOM + 1.7, name, size=MEDIUM_TEXT - 2)
    write(fig, middle, BOX_BOTTOM + 0.78, number, size=BIG_TEXT + 8, weight="bold")


def main():
    photo = load_photo(REGION, VIEW)
    blur_strength = int(load_decisions(DECISIONS)[REGION]["fast_blur"])

    # Alexander's step 2, one line at a time, so that we can show the picture after each step.
    stretched = normalize(photo)                                  # brightness from 0 to 1
    blurred = ndimage.gaussian_filter(stretched, blur_strength)   # step 1: blur
    is_carbide = blurred < otsu(blurred)                          # step 2: darker than this photo's cut-off

    # Check: our three lines must give exactly the carbide % of Alexander's function.
    if is_carbide.mean() * 100 != measure_carbide_percent(photo, blur_strength):
        raise ValueError("The steps shown are not the same as measure_darkness.measure_carbide_percent")

    fig = new_picture()
    add_header(fig, 3, HEADER)
    total_width = 3 * PHOTO_SIZE + 2 * GAP
    first_left = (16 - total_width) / 2
    left = first_left
    titles = ["1  Fast photo", "2  Blur it", "3  Dark = carbide"]
    for step, title in enumerate(titles):
        ax = add_photo_box(fig, left, PHOTO_BOTTOM, PHOTO_SIZE)
        if step == 0:
            show_photo(ax, photo)
        elif step == 1:
            show_photo(ax, blurred * 255)   # back to the 0-255 gray scale of the photo
        else:
            show_picture(ax, colour_in(photo, is_carbide))
        write(fig, left + PHOTO_SIZE / 2, PHOTO_BOTTOM + PHOTO_SIZE + 0.4, title, size=MEDIUM_TEXT, weight="bold")
        if step < 2:   # an arrow to the next step
            write(fig, left + PHOTO_SIZE + GAP / 2, PHOTO_BOTTOM + PHOTO_SIZE / 2, "→", size=60,
                  color=SECONDARY_TEXT_COLOR)
        left += PHOTO_SIZE + GAP

    # The two results, each in its own box. Together the boxes are as wide as the three photos.
    # The video script says "10" for the fast photo: the table value rounded to a whole number.
    fast_error = table_error(MEASUREMENTS, "Darkness only (step 2) on the fast scan")
    slow_error = table_error(MEASUREMENTS, "Darkness + smoothness (step 3) on the slow scan")
    right_box_width = total_width - LEFT_BOX_WIDTH - BOX_GAP
    result_box(fig, first_left, LEFT_BOX_WIDTH, "Fast photo, darkness", f"{fast_error:.0f} points off")
    result_box(fig, first_left + LEFT_BOX_WIDTH + BOX_GAP, right_box_width, "Slow photo, darkness + smoothness",
               f"{slow_error:.1f} points off")

    save_picture(fig, OUTPUT)


if __name__ == "__main__":
    main()
