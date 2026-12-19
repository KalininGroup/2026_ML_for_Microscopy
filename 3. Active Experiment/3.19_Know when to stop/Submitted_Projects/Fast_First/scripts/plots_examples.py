"""Examples figure: what our trust rule decided on three held-out regions.

Our method (Alexander's steps 2-6, scripts/trust_rule.py): measure the fast BSE
scan with "darkness only" (step 2). Two warning lights look at that fast scan
only: nudge (step 5a) and disagree (step 5c). If nudge > N or disagree > D, the
rule buys the slow BSE scan and measures it with "darkness + smoothness" (step 3).
N and D are picked on the two other specimens, where at most half of the regions
may get the slow scan (Alexander's setting in trust_rule.py).

One column per region, one per kind of outcome:
  1. a light is on, and the slow scan fixes a bad first guess   (right call)
  2. both lights are calm, and the fast answer is good          (right call)
  3. a light is on, the slow scan helps, but it is still off    (our known blind spot)
Top row: the fast scan with the first guess. Bottom row: the slow scan with the
guess made on it (faded if the rule did not buy it: shown only for comparison).
Colors: carbide found, carbide missed, wrongly added; found + missed = the correct answer.
The fourth kind, false alarms (a light is on but the fast answer was already good),
happens on three of the four Q980_9h_AC regions: see figures/regions.png.

Everything comes from results/trust_rule_full/decisions.csv (made by
plots_trust_rule.py with Alexander's functions). The masks are rebuilt with the
settings saved there, and the script checks that each rebuilt mask gives exactly
the saved carbide %. For column 3 it also counts which material the wrongly added
pixels really are, using the dataset's 7-class masks in data/raw/Masks/.

Run from the repository root (after python scripts/plots_trust_rule.py):
    python scripts/plots_examples.py

The figure is sized for a report page (6.5 inches wide).
Saves figures/examples.png.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save pictures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage

# Alexander's helpers, used as they are (not changed):
from measure_dark_smooth import make_scores
from reliable_sem.core import normalize, otsu

import plots_common as common

DATA = Path("data/processed")
RAW_MASKS = Path("data/raw/Masks")
DECISIONS = Path("results/trust_rule_full/decisions.csv")
OUTPUT = Path("figures/examples.png")
TOLERANCE_PP = 5.0
FIGURE_WIDTH = 6.5  # inches: the width of the text on a report page
FONT_SIZE = 7

# The three example regions and the outcome each one should show.
EXAMPLES = [
    ("AsCast_Detail_Nital", "slow_fixes_it"),
    ("Q980_0h_WC_Overview_Vilella", "accept_good"),
    ("Q980_0h_WC_Overview_Nital", "still_wrong"),
]

# Colors for the error maps (the 3 colorblind-checked method colors).
CORRECT_COLOR = "#00b894"  # aqua: carbide, and the method found it
MISSED_COLOR = "#257de0"  # blue: carbide, but the method missed it
EXTRA_COLOR = "#f47230"  # orange: not carbide, but the method called it carbide

# The dataset's 7 classes and their colors (data/raw/Classes.txt).
CLASS_COLORS = {
    "Austenite_AsCast": (0, 0, 255),
    "FreshMartensite_AsCast": (0, 255, 255),
    "EutecticCarbides_all": (255, 0, 255),
    "TemperedMartensite_Q980_inclSecCarb": (135, 100, 65),
    "SecondaryCarbides_Q980": (0, 255, 0),
    "TemperedMartensite_Q980_pure": (255, 255, 0),
    "RetainedAustenite_Q980_0h": (247, 148, 29),
}
# Plain-language names for the figure (the class name stays in the printout).
READABLE_CLASS_NAMES = {
    "Austenite_AsCast": "austenite",
    "FreshMartensite_AsCast": "fresh martensite",
    "EutecticCarbides_all": "eutectic carbide",
    "TemperedMartensite_Q980_inclSecCarb": "tempered martensite with secondary carbides",
    "SecondaryCarbides_Q980": "secondary carbides",
    "TemperedMartensite_Q980_pure": "tempered martensite",
    "RetainedAustenite_Q980_0h": "retained austenite",
}


# --- Loading -------------------------------------------------------------------


def load_photo(region_name, view):
    return np.load(DATA / "images" / f"{region_name}__{view}.npy")


def load_answer(region_name):
    return np.load(DATA / "labels" / f"{region_name}.npy").astype(bool)


def load_decisions(path):
    """Read decisions.csv (plots_trust_rule.py): {region name: row}."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Make it first: python scripts/plots_trust_rule.py")
    with path.open(newline="") as file:
        return {row["region"]: row for row in csv.DictReader(file)}


def load_class_mask(region):
    """The 7-class mask of a region, cut to the same 1024 x 1024 window as the photos."""
    file_id = region["views"]["bse_high"]["file_id"]
    full = np.array(Image.open(RAW_MASKS / f"{file_id}_Mask.png").convert("RGB"))
    top, left, height, width = region["crop_yxhw"]
    return full[top:top + height, left:left + width]


# --- Rebuilding the masks (same steps as Alexander's measure functions) -----------


def darkness_mask(photo, blur):
    """Step 2, as in measure_darkness.measure_carbide_percent, but keep the mask."""
    blurred = ndimage.gaussian_filter(normalize(photo), blur)
    return blurred < otsu(blurred)


def dark_smooth_mask(photo, blur, darkness_weight):
    """Step 3, as in measure_dark_smooth.measure_carbide_percent, but keep the mask."""
    darkness, smoothness = make_scores(photo)
    mix = darkness_weight * darkness[blur] + (1 - darkness_weight) * smoothness
    return mix > otsu(mix)


def check_same_as_saved(mask, saved_percent, label):
    """Stop if the rebuilt mask does not give the carbide % saved in decisions.csv."""
    rebuilt = 100 * mask.mean()
    if abs(rebuilt - saved_percent) > 1e-6:
        raise ValueError(f"{label}: rebuilt {rebuilt:.4f}% but decisions.csv says {saved_percent:.4f}%")


# --- Drawing ------------------------------------------------------------------


def hex_to_rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def error_map(photo, guess, answer, faded=False):
    """Dimmed gray photo with colored pixels: found, missed, wrongly added."""
    gray = normalize(photo) * 0.6 + 0.2  # dim it, so the colors stand out
    picture = np.stack([gray, gray, gray], axis=-1)
    layers = [
        (guess & answer, CORRECT_COLOR, 0.45),
        (answer & ~guess, MISSED_COLOR, 0.75),
        (guess & ~answer, EXTRA_COLOR, 0.75),
    ]
    for where, color, strength in layers:
        picture[where] = strength * hex_to_rgb(color) + (1 - strength) * picture[where]
    if faded:
        picture = 0.35 * picture + 0.65  # mix with white: "not bought, only for comparison"
    return picture


def show(ax, picture, title):
    ax.imshow(picture, interpolation="antialiased")
    ax.set_title(title, fontsize=FONT_SIZE, color=common.TEXT_COLOR, loc="left", linespacing=1.35)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def limit_text(limit):
    """A limit as text; 'never' means this warning light is switched off."""
    return "never" if limit == float("inf") else f"{limit:g}"


def lights_text(decision):
    """Both warning lights against their limits, e.g. 'nudge 2.6 ≤ 7.5 · disagree 33.7 > 25'."""
    parts = []
    for light, limit_key, short in (("nudge_pp", "n_limit", "nudge"), ("disagree_pp", "d_limit", "disagree")):
        value = float(decision[light])
        limit = float(decision[limit_key])
        sign = ">" if value > limit else "≤"
        parts.append(f"{short} {value:.1f} {sign} {limit_text(limit)}")
    return " · ".join(parts)


# --- Outcome stories --------------------------------------------------------------


def outcome_text(ending, decision):
    """Header of one column, and a check that the numbers still tell that story."""
    fast_error = float(decision["fast_error_pp"])
    slow_error = float(decision["slow_error_pp"])
    bought = decision["choice_trust_rule"] == "slow"
    stories = {
        "slow_fixes_it": (bought and fast_error > TOLERANCE_PP and slow_error <= TOLERANCE_PP,
                          "✓ Right call: the slow scan fixed it"),
        "accept_good": (not bought and fast_error <= TOLERANCE_PP,
                        "✓ Right call: fast answer accepted"),
        "still_wrong": (bought and slow_error > TOLERANCE_PP,
                        "✗ Slow scan bought, still off"),
    }
    ok, text = stories[ending]
    if not ok:
        print(f"WARNING: {decision['region']} no longer tells the story '{text}'. Pick another example.")
    return text


def wrongly_added_materials(guess, answer, class_mask):
    """Share of the wrongly added pixels per material, largest first."""
    extra = guess & ~answer
    shares = []
    for name, color in CLASS_COLORS.items():
        is_class = np.all(class_mask == color, axis=-1)
        count = np.count_nonzero(extra & is_class)
        if count:
            shares.append((count / np.count_nonzero(extra), name))
    return sorted(shares, reverse=True)


def main():
    plt.rcParams.update({"font.size": FONT_SIZE})
    regions = {r["roi"]: r for r in json.loads((DATA / "index.json").read_text())["regions"]}
    decisions = load_decisions(DECISIONS)

    # "constrained" layout packs the pictures and titles tightly without overlaps.
    # Strips from top to bottom: header text, fast-scan row, slow-scan row, footer.
    figure = plt.figure(figsize=(FIGURE_WIDTH, 6.5), layout="constrained")
    header, fast_strip, slow_strip, footer = figure.subfigures(4, 1, height_ratios=[0.55, 2.95, 2.6, 0.45])
    columns = fast_strip.subfigures(1, len(EXAMPLES))  # one per region, for its header
    slow_axes = slow_strip.subplots(1, len(EXAMPLES))

    for column, slow_ax, (name, ending) in zip(columns, slow_axes, EXAMPLES):
        region = regions[name]
        decision = decisions[name]
        answer = load_answer(name)
        fast_photo = load_photo(name, "bse_low")
        slow_photo = load_photo(name, "bse_high")

        # Rebuild both guesses with the settings picked on the other two specimens.
        fast_guess = darkness_mask(fast_photo, float(decision["fast_blur"]))
        check_same_as_saved(fast_guess, float(decision["fast_guess_pct"]), f"{name} fast guess")
        slow_guess = dark_smooth_mask(slow_photo, int(decision["slow_blur"]), float(decision["slow_weight"]))
        check_same_as_saved(slow_guess, float(decision["slow_guess_pct"]), f"{name} slow guess")

        bought = decision["choice_trust_rule"] == "slow"
        fast_dwell = region["views"]["bse_low"]["dwell_s"] * 1e6
        slow_dwell = region["views"]["bse_high"]["dwell_s"] * 1e6
        column.suptitle(f"{name}\n{outcome_text(ending, decision)}", x=0.02, ha="left",
                        fontsize=FONT_SIZE + 0.5, color=common.TEXT_COLOR, linespacing=1.4)

        fast_ax = column.subplots(1, 1)
        fast_title = (f"Fast scan ({fast_dwell:g} µs): off by {float(decision['fast_error_pp']):.1f} pp\n"
                      f"{lights_text(decision)}\n"
                      f"→ rule {'buys the slow scan' if bought else 'accepts the fast answer'}")
        show(fast_ax, error_map(fast_photo, fast_guess, answer), fast_title)

        slow_title = f"Slow scan ({slow_dwell:g} µs): off by {float(decision['slow_error_pp']):.1f} pp"
        if not bought:
            slow_title += "\n(not bought; shown for comparison)"
        show(slow_ax, error_map(slow_photo, slow_guess, answer, faded=not bought), slow_title)

        # For the "still wrong" column: what material are the wrongly added pixels really?
        if ending == "still_wrong":
            shares = wrongly_added_materials(slow_guess, answer, load_class_mask(region))
            top_share, top_class = shares[0]
            slow_ax.set_xlabel(f"{100 * top_share:.0f}% of the orange pixels are\n"
                               f"{READABLE_CLASS_NAMES[top_class]} (7-class mask)",
                               fontsize=FONT_SIZE, color=common.SECONDARY_TEXT_COLOR)
            print(f"{name}: wrongly added pixels on the slow scan, by material:")
            for share, class_name in shares:
                print(f"  {100 * share:5.1f}%  {class_name}")

        print(f"{name}: rule {decision['choice_trust_rule']}, fast off by {float(decision['fast_error_pp']):.1f} pp, "
              f"slow off by {float(decision['slow_error_pp']):.1f} pp "
              f"({lights_text(decision).replace('≤', '<=').replace('·', '|')})")  # plain text for the console

    header.text(0.0, 0.94, "What the trust rule decided on three held-out regions",
                va="top", fontsize=FONT_SIZE + 2.5, color=common.TEXT_COLOR, fontweight="bold")
    header.text(0.0, 0.08,
                "Warning lights use the fast scan only; the rule buys the slow scan if nudge > N or disagree > D.\n"
                "N and D were picked on the other two specimens. Top: darkness only. Bottom: darkness + smoothness.",
                va="bottom", color=common.SECONDARY_TEXT_COLOR, linespacing=1.4)

    # One legend for the whole figure, and the data credit.
    legend_items = [
        Patch(color=CORRECT_COLOR, label="Carbide, found"),
        Patch(color=MISSED_COLOR, label="Carbide, missed"),
        Patch(color=EXTRA_COLOR, label="Not carbide, wrongly added"),
    ]
    footer.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(0.0, 1.0),
                  ncol=3, frameon=False, borderaxespad=0, handlelength=1.4)
    credit = ("Photos and masks: HCCI dataset, Bachmann, Stiefel, Müller & Mücklich, "
              "Zenodo 10.5281/zenodo.21931379 (CC BY 4.0), central 1024 x 1024 crop.")
    footer.text(0.0, 0.0, credit, va="bottom", fontsize=FONT_SIZE - 1, color=common.SECONDARY_TEXT_COLOR)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=200)
    plt.close(figure)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
