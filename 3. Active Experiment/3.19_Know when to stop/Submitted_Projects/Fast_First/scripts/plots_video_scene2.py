"""Video scene 2, "Why it's hard": three BSE photos, one per sample, carbide outlined.

The three photos are the same kind of photo (fast BSE scan, Detail, Vilella
etch) of the three samples. They are shown on the same gray scale, so a
darker photo really is darker. The outline is the answer mask.

Text on the picture, read from figures/results_table.csv:
    Guess the average: the row "Training-mean guess"
    Starter code:      the rows "Starter: Otsu threshold" and "Starter: fitted threshold"
                       / "Always fast scan". The starter has two methods, and the voice
                       says "both starter methods", so both numbers are shown.

Run from the repository root:
    python scripts/plots_video_scene2.py
Saves figures/video_scene2.png
"""

from pathlib import Path

# Alexander's loader from step 2.
from measure_darkness import load_photo

from plots_video_common import (BIG_TEXT, MEDIUM_TEXT, SECONDARY_TEXT_COLOR, SMALL_TEXT, add_header, add_photo_box,
                                load_answer, new_picture, outline, save_picture, show_photo, table_error, write)

OUTPUT = Path("figures/video_scene2.png")
HEADER = "Why it's hard"  # the scene title in report/video_script_simple.md
VIEW = "bse_low"  # the fast BSE photo: both numbers on the picture are about the fast photo

# One region per sample: (name shown on the picture, region).
PHOTOS = [
    ("AsCast", "AsCast_Detail_Vilella"),
    ("Q980_0h_WC", "Q980_0h_WC_Detail_Vilella"),
    ("Q980_9h_AC", "Q980_9h_AC_Detail_Vilella"),
]

PHOTO_SIZE = 4.5   # inches: side of each square photo
GAP = 0.35         # inches between two photos
PHOTO_BOTTOM = 2.95


def main():
    fig = new_picture()
    add_header(fig, 2, HEADER)

    # The three photos side by side, centred on the picture.
    total_width = 3 * PHOTO_SIZE + 2 * GAP
    left = (16 - total_width) / 2
    for sample_name, region_name in PHOTOS:
        ax = add_photo_box(fig, left, PHOTO_BOTTOM, PHOTO_SIZE)
        show_photo(ax, load_photo(region_name, VIEW))
        outline(ax, load_answer(region_name))
        write(fig, left + PHOTO_SIZE / 2, PHOTO_BOTTOM + PHOTO_SIZE + 0.4, sample_name, size=MEDIUM_TEXT, weight="bold")
        left += PHOTO_SIZE + GAP

    # One small line that says what we are looking at.
    write(fig, 8, PHOTO_BOTTOM - 0.4, "Fast BSE photos of three samples.  Green outline = carbide.",
          size=SMALL_TEXT, color=SECONDARY_TEXT_COLOR)

    # The two big lines. The numbers come from the results table.
    # The starter has two methods: Otsu (a cut-off per photo) and a fixed cut-off (fitted on training).
    guess_error = table_error("Bar to beat", "Training-mean guess")
    starter_otsu_error = table_error("Starter: Otsu threshold", "Always fast scan")
    starter_fixed_error = table_error("Starter: fitted threshold", "Always fast scan")
    write(fig, 6.75, 1.72, "Guess the average:", size=BIG_TEXT, align="right")
    write(fig, 7.05, 1.72, f"{guess_error:.1f} points off", size=BIG_TEXT, weight="bold", align="left")
    write(fig, 6.75, 0.78, "Starter code:", size=BIG_TEXT, align="right")
    write(fig, 7.05, 0.78, f"{starter_otsu_error:.1f} and {starter_fixed_error:.1f} points off",
          size=BIG_TEXT, weight="bold", align="left")

    save_picture(fig, OUTPUT)


if __name__ == "__main__":
    main()
