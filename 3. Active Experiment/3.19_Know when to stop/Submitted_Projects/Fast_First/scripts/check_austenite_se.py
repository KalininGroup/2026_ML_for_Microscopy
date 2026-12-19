"""Step 7b: can a photo tell smooth austenite apart from carbide?

Why: our two worst slow answers count smooth austenite as carbide.
If some photo type (especially the cheap fast SE photo) shows austenite and
carbide with clearly different brightness, we could use it as a warning light.

How: the dataset also has DETAILED masks with 7 material classes (not just
carbide / not carbide). We use them to find austenite pixels and carbide
pixels, and print their average brightness in each of the 4 photos.
Brightness is stretched to 0..1 per photo, like in our measurement.

This only LOOKS at the answer masks to learn about the material; it is a
check for us, not part of the method.

Run from the repository root:
    python scripts/check_austenite_se.py
"""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from reliable_sem.core import normalize

DATA = Path("data/processed")
RAW_MASKS = Path("data/raw/Masks")
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]

# Colors of the classes we need (from data/raw/Classes.txt).
CARBIDE = (255, 0, 255)
AUSTENITE_COLORS = [(0, 0, 255), (247, 148, 29)]  # AsCast austenite, Q980_0h retained austenite


def class_pixels(color_mask, color):
    """True where the detailed mask has exactly this color."""
    return np.all(color_mask == color, axis=-1)


def load_detailed_mask(region):
    """Load the 7-class color mask and cut out the same window as our photos."""
    file_ids = {}
    with open("data/selection.csv") as file:
        for row in csv.DictReader(file):
            file_ids[(row["roi"], row["view"])] = row["file_id"]
    file_id = file_ids[(region["roi"], "bse_low")]  # all 4 views share one mask
    color_mask = np.asarray(Image.open(RAW_MASKS / f"{file_id}_Mask.png").convert("RGB"))
    top, left, height, width = region["crop_yxhw"]
    return color_mask[top:top + height, left:left + width]


def main():
    regions = json.loads((DATA / "index.json").read_text())["regions"]
    print("Average brightness (0 = darkest, 1 = brightest in that photo)\n")
    print(f"  {'region':<28} {'austenite share':>15}   " + "   ".join(f"{v:^17}" for v in VIEWS))
    print(f"  {'':<28} {'':>15}   " + "   ".join(f"{'carbide/austen.':^17}" for _ in VIEWS))

    for region in regions:
        color_mask = load_detailed_mask(region)
        carbide = class_pixels(color_mask, CARBIDE)
        austenite = np.zeros(carbide.shape, dtype=bool)
        for color in AUSTENITE_COLORS:
            austenite |= class_pixels(color_mask, color)

        share = austenite.mean() * 100
        if share < 1:  # skip regions with (almost) no austenite
            continue

        columns = []
        for view in VIEWS:
            photo = normalize(np.load(DATA / "images" / f"{region['roi']}__{view}.npy"))
            columns.append(f"{photo[carbide].mean():.2f} / {photo[austenite].mean():.2f}")
        print(f"  {region['roi']:<28} {share:13.1f} %   " + "   ".join(f"{c:^17}" for c in columns))


if __name__ == "__main__":
    main()
