"""Video scene 1, the title: the fast and the slow BSE photo of the same spot, side by side.

Both photos show the same cut-out (the middle of one region) on the same gray
scale, so the only difference is how long the beam stayed on each pixel.
The two photos of a region are not perfectly on top of each other (DECISIONS.md,
Dec 16, "photo positions"). So the script first measures how far the slow photo
is moved, and cuts the slow photo that much further along.
The labels "fast 0.3 µs" and "slow 10 µs" are the dwell times of these two
photos, read from data/processed/index.json.

Run from the repository root:
    python scripts/plots_video_scene1.py
Saves figures/video_scene1.png
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

# Alexander's loader from step 2.
from measure_darkness import DATA, load_photo

from plots_video_common import (MEDIUM_TEXT, SECONDARY_TEXT_COLOR, SMALL_TEXT, add_header, add_line, add_photo_box,
                                new_picture, save_picture, show_photo, write)

OUTPUT = Path("figures/video_scene1.png")

HEADER = "The question"  # the scene title in report/video_script_simple.md
TITLE = "Fast first, slow if unsure"
TITLE_TEXT = 68     # points: the biggest text of all six pictures
NAMES = "Alexander Granlund & Bogdan Olsson"
TEAM_LINE = "Chalmers  ·  Student team  ·  Problem 3.19"

REGION = "Q980_0h_WC_Overview_Nital"
FIRST_PIXEL = 256   # we show the middle 512 x 512 pixels, so the noise is easy to see in a video
LAST_PIXEL = 768
SEARCH = 30         # we try moving the slow cut-out up to this many pixels in every direction
MATCH_BLUR = 2      # a little blur before comparing, so the noise does not hide the shapes

PHOTO_SIZE = 4.2    # inches: side of each square photo
GAP = 0.5           # inches between the two photos
PHOTO_BOTTOM = 2.4


def dwell_label(region, view):
    """The dwell time of one photo in microseconds, for example "0.3 µs"."""
    seconds = region["views"][view]["dwell_s"]
    return f"{seconds * 1e6:g} µs"


def find_shift(fast, slow):
    """How far the slow photo is moved against the fast photo: (pixels down, pixels right).

    We try every shift up to SEARCH pixels in each direction. For each one we
    compare the slow cut-out with the fast cut-out (correlation of the gray
    levels: 1 = the same picture) and keep the shift with the best match.
    """
    fast_blurred = ndimage.gaussian_filter(fast.astype(float), MATCH_BLUR)
    slow_blurred = ndimage.gaussian_filter(slow.astype(float), MATCH_BLUR)
    fast_cut = fast_blurred[FIRST_PIXEL:LAST_PIXEL, FIRST_PIXEL:LAST_PIXEL]

    best_match = -1.0
    best_shift = (0, 0)
    for down in range(-SEARCH, SEARCH + 1):
        for right in range(-SEARCH, SEARCH + 1):
            slow_cut = slow_blurred[FIRST_PIXEL + down:LAST_PIXEL + down, FIRST_PIXEL + right:LAST_PIXEL + right]
            match = np.corrcoef(fast_cut.ravel(), slow_cut.ravel())[0, 1]
            if match > best_match:
                best_match = match
                best_shift = (down, right)

    # If the best shift is at the edge of what we tried, the real shift may be bigger.
    if abs(best_shift[0]) == SEARCH or abs(best_shift[1]) == SEARCH:
        raise ValueError(f"The best shift {best_shift} is at the edge of the search. Make SEARCH bigger.")
    return best_shift


def main():
    # Find our region in the list of regions, to get the dwell times of its photos.
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    region = None
    for candidate in regions:
        if candidate["roi"] == REGION:
            region = candidate

    # Cut the same spot out of both photos. The slow cut-out is moved by the measured shift.
    fast = load_photo(REGION, "bse_low")
    slow = load_photo(REGION, "bse_high")
    down, right = find_shift(fast, slow)
    print(f"The slow photo sits {down} pixels lower and {right} pixels further right than the fast photo.")
    cut_outs = {
        "bse_low": fast[FIRST_PIXEL:LAST_PIXEL, FIRST_PIXEL:LAST_PIXEL],
        "bse_high": slow[FIRST_PIXEL + down:LAST_PIXEL + down, FIRST_PIXEL + right:LAST_PIXEL + right],
    }

    fig = new_picture()
    add_header(fig, 1, HEADER)
    write(fig, 8, 7.6, TITLE, size=TITLE_TEXT, weight="bold")

    # A thin line under the title, as wide as the two photos together.
    left = (16 - 2 * PHOTO_SIZE - GAP) / 2
    add_line(fig, left, 6.92, 16 - left, 6.92, color=SECONDARY_TEXT_COLOR, width=1.2)

    # The fast photo on the left, the slow photo of the same spot on the right.
    for word, view in [("fast", "bse_low"), ("slow", "bse_high")]:
        ax = add_photo_box(fig, left, PHOTO_BOTTOM, PHOTO_SIZE)
        show_photo(ax, cut_outs[view])
        write(fig, left + PHOTO_SIZE / 2, PHOTO_BOTTOM - 0.42, f"{word} {dwell_label(region, view)}",
              size=MEDIUM_TEXT, weight="bold")
        left += PHOTO_SIZE + GAP

    write(fig, 8, 1.2, NAMES, size=MEDIUM_TEXT)
    write(fig, 8, 0.58, TEAM_LINE, size=SMALL_TEXT + 2, color=SECONDARY_TEXT_COLOR)

    save_picture(fig, OUTPUT)


if __name__ == "__main__":
    main()
