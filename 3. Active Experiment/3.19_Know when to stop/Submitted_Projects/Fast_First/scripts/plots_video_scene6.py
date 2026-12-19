"""Video scene 6, "Limits + thanks": one photo of our biggest miss, three limits, link and credits.

Left: Q980_0h_WC_Overview_Nital, the slow photo. Orange = pixels our slow
answer counts as carbide although they are not (the same pixels as in the
right panel of figures/examples.png). Green outline = the real carbide.
The script rebuilds our answer with Alexander's functions and stops if it
does not give the carbide % saved in results/trust_rule_full/decisions.csv.

Right: the three limits from the video script (report/video_script_simple.md).
Bottom: the link to our code and the credits for the starter code and the dataset.

Run from the repository root (results/trust_rule_full must exist, see figures/README.md):
    python scripts/plots_video_scene6.py
Saves figures/video_scene6.png
"""

from pathlib import Path

# Alexander's loader from step 2.
from measure_darkness import load_photo

from plots_examples import DECISIONS, check_same_as_saved, dark_smooth_mask, load_decisions
from plots_video_common import (MEDIUM_TEXT, SECONDARY_TEXT_COLOR, SMALL_TEXT, TEXT_COLOR, WARNING_COLOR, add_header,
                                add_photo_box, colour_in, load_answer, new_picture, outline, save_picture,
                                show_picture, write)

OUTPUT = Path("figures/video_scene6.png")
HEADER = "Limits + thanks"  # the scene title in report/video_script_simple.md
REGION = "Q980_0h_WC_Overview_Nital"
WRONG_COLOR = WARNING_COLOR  # orange (#f47230), the same "wrongly added" colour as in figures/examples.png

LIMITS = [
    "Austenite is smooth like carbide\nand fools even the slow photo",
    "The SE photo fix truly helped\nonly one spot, so we left it out",
    "Three samples: better on average,\nnot always",
]

CODE_LINK = "github.com/Alexander-Granlund/michack3-reliable-sem"
CREDITS = [
    "Starter code: DL4EM/michack3-reliable-sem (MIT)",
    "HCCI dataset: Bachmann et al., Zenodo 10.5281/zenodo.21931379 (CC BY 4.0)",
]

PHOTO_SIZE = 4.6   # inches: side of the square photo
PHOTO_LEFT = 0.6
PHOTO_BOTTOM = 3.3
TEXT_LEFT = 6.2    # inches from the left edge: where the limits start


def main():
    # Our slow answer for this region, rebuilt and checked against the saved carbide %.
    ours = load_decisions(DECISIONS)[REGION]
    photo = load_photo(REGION, "bse_high")
    our_map = dark_smooth_mask(photo, int(ours["slow_blur"]), float(ours["slow_weight"]))
    check_same_as_saved(our_map, float(ours["slow_guess_pct"]), "ours, slow photo")
    answer = load_answer(REGION)
    wrongly_added = our_map & ~answer   # we say carbide, the answer mask says no

    fig = new_picture()
    add_header(fig, 6, HEADER)

    # Left: the photo. Orange frame: it shows a mistake.
    ax = add_photo_box(fig, PHOTO_LEFT, PHOTO_BOTTOM, PHOTO_SIZE, frame_color=WARNING_COLOR)
    show_picture(ax, colour_in(photo, wrongly_added, color=WRONG_COLOR, strength=0.75))
    outline(ax, answer, width=1.5)
    write(fig, PHOTO_LEFT, PHOTO_BOTTOM - 0.42, "Orange = wrongly counted as carbide.", size=SMALL_TEXT - 2,
          color=SECONDARY_TEXT_COLOR, align="left")
    write(fig, PHOTO_LEFT, PHOTO_BOTTOM - 0.82, "Green outline = real carbide.", size=SMALL_TEXT - 2,
          color=SECONDARY_TEXT_COLOR, align="left")

    # Right: the three limits, each with an orange dot.
    write(fig, TEXT_LEFT, 7.55, "Our limits", size=40, weight="bold", align="left")
    y = 6.35
    for limit in LIMITS:
        write(fig, TEXT_LEFT, y, "•", size=MEDIUM_TEXT + 4, color=WARNING_COLOR, align="left")
        fig.text((TEXT_LEFT + 0.45) / 16, (y + 0.28) / 9, limit, fontsize=MEDIUM_TEXT, ha="left", va="top",
                 linespacing=1.25, color=TEXT_COLOR)
        y -= 1.4

    # Bottom: where the code is, and whose work we built on.
    write(fig, 8, 1.75, CODE_LINK, size=MEDIUM_TEXT, weight="bold")
    write(fig, 8, 1.05, CREDITS[0], size=SMALL_TEXT, color=SECONDARY_TEXT_COLOR)
    write(fig, 8, 0.55, CREDITS[1], size=SMALL_TEXT, color=SECONDARY_TEXT_COLOR)

    save_picture(fig, OUTPUT)


if __name__ == "__main__":
    main()
