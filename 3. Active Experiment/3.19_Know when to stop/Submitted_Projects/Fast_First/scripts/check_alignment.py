"""Check that the answer mask lines up with the photos.

For each region we draw the outline of the mask (the "correct answer") in pink
on top of all 4 photos. If the mask lines up, the pink line should sit right
on the edges of the dark carbide patches in every photo.

Run from the repository root:
    python scripts/check_alignment.py                      # all 12 regions
    python scripts/check_alignment.py AsCast_Detail_Nital  # just one region

Pictures are saved in results/alignment/.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save pictures to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

DATA = Path("data/processed")
OUTPUT = Path("results/alignment")
VIEWS = ["bse_low", "bse_high", "se_low", "se_high"]
PINK = [255, 0, 255]


def mask_outline(mask):
    """Return True only on the border pixels of the mask.

    Shrinking the mask by 3 pixels and keeping what disappeared
    leaves a 3-pixel-wide border line.
    """
    shrunk = ndimage.binary_erosion(mask, iterations=3)
    return mask & ~shrunk


def photo_with_outline(photo, outline):
    """Turn the gray photo into a color picture and paint the outline pink."""
    color = np.stack([photo, photo, photo], axis=-1)  # gray -> red, green, blue
    color[outline] = PINK
    return color


def save_region_picture(region_name):
    """Make one picture with the 4 photos of a region, each with the pink outline."""
    mask = np.load(DATA / "labels" / f"{region_name}.npy").astype(bool)
    outline = mask_outline(mask)

    figure, panels = plt.subplots(1, 4, figsize=(20, 5.5))
    for panel, view in zip(panels, VIEWS):
        photo = np.load(DATA / "images" / f"{region_name}__{view}.npy")
        panel.imshow(photo_with_outline(photo, outline))
        panel.set_title(view)
        panel.axis("off")
    figure.suptitle(f"{region_name}: pink = edge of the answer mask")
    figure.tight_layout()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT / f"{region_name}.png"
    figure.savefig(out_file, dpi=80)
    plt.close(figure)
    print(f"Saved {out_file}")


def main():
    # Use the region names typed after the script name, or all 12 if none were typed.
    names = sys.argv[1:]
    if not names:
        index = json.loads((DATA / "index.json").read_text())
        names = [region["roi"] for region in index["regions"]]

    for name in names:
        save_region_picture(name)


if __name__ == "__main__":
    main()
