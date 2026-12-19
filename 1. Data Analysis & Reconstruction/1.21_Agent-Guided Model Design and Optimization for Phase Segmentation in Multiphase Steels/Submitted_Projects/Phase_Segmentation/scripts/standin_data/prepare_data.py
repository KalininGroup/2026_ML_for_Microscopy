"""Build the DP800 ferrite/martensite benchmark for challenge 1.21.

Source: Zenodo 11224127 (CC BY 4.0), the `Data/` folder of 1_GAN/Data.zip.
The challenge describes "170 prepared SEM image-mask pairs ... 0 ferrite,
1 martensite, 255 ignored". That prepared package is not published, so this
script derives it from the public RGB masks.

Colour mapping, measured over the full set (see verify output):
    (62, 38, 168)   71.45%   ferrite     -> 0
    (20, 190, 184)  28.13%   martensite  -> 1
    (249, 251, 21)   0.42%   damage      -> 255 (ignored in loss and metrics)
    (0, 0, 0)        0.003%  border artifact in 3 fields -> 255

Images are 512x512, 512x513, 513x512 or 513x513; everything is cropped to
512x512 from the top-left corner so shapes are uniform.

Usage:
    python prepare_data.py --src <Data dir> --out <output dir> [--seed 0]
"""

import argparse
import hashlib
import json
import os
import re

import numpy as np
from PIL import Image

# RGB -> class id. 255 is the ignore label.
COLOURS = {
    (62, 38, 168): 0,     # ferrite
    (20, 190, 184): 1,    # martensite
    (249, 251, 21): 255,  # damage / unlabelled
    (0, 0, 0): 255,       # 1-px border artifact, in 3 fields only
}
NAMES = {0: "ferrite", 1: "martensite", 255: "ignore"}
SIZE = 512
PAPER_TEST = {"164", "165", "166", "167", "168", "169", "170"}
# Fields that show the same spot of one micrograph (66-98% overlap), found by
# check_overlap.py. Each pair stays inside one split, or val would leak into train.
OVERLAP_PAIRS = [("58", "146"), ("26", "147"), ("41", "82"), ("27", "148"), ("47", "52"),
                 ("149", "152"), ("120", "123"), ("49", "55"), ("24", "28"), ("121", "122")]
NOTE = ("Derived locally. Test = the paper's 7 test fields (164-170). Val/train seeded, overlapping "
        "field pairs kept in one split; the challenge's official 143/20/7 split is not published.")


def make_split(stems, seed, pairs=OVERLAP_PAIRS):
    """Test = PAPER_TEST; 20 val / 143 train in seeded hash order, never splitting a pair."""
    partner = {a: b for a, b in pairs} | {b: a for a, b in pairs}
    rest = [s for s in stems if s not in PAPER_TEST]
    # A group is a lone field or an overlapping pair; it sorts by its smallest id's hash,
    # so lone fields keep the position they had in split_v1.
    groups = sorted({tuple(sorted({s, partner.get(s, s)}, key=int)) for s in rest},
                    key=lambda g: hashlib.sha256(f"{seed}:{g[0]}".encode()).hexdigest())
    split = {"test": sorted((s for s in stems if s in PAPER_TEST), key=int),
             "val": [], "train": [], "unused": []}
    for g in groups:
        name = next(n for n, cap in (("val", 20), ("train", 143), ("unused", 10**9))
                    if len(split[n]) + len(g) <= cap)
        split[name] += g
    for name in ("val", "train", "unused"):
        split[name].sort(key=int)
    if not split["unused"]:
        del split["unused"]
    return split


def rgb_to_labels(rgb):
    """Map an HxWx3 uint8 mask to an HxW uint8 label map. Unknown colours raise."""
    out = np.full(rgb.shape[:2], 254, np.uint8)
    seen = np.zeros(rgb.shape[:2], bool)
    for colour, cls in COLOURS.items():
        hit = np.all(rgb == np.array(colour, np.uint8), axis=-1)
        out[hit] = cls
        seen |= hit
    if not seen.all():
        bad = np.unique(rgb[~seen].reshape(-1, 3), axis=0)[:5]
        raise ValueError(f"unmapped mask colours: {bad.tolist()}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="the extracted Data/ directory")
    ap.add_argument("--out", required=True, help="where to write the benchmark")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    img_dir = os.path.join(args.src, "images_256")
    msk_dir = os.path.join(args.src, "masks_256")
    # Only the un-cropped fields: the *_cropped_* files are derived from these
    # and would leak between splits.
    stems = sorted(
        (f[:-4] for f in os.listdir(img_dir) if re.fullmatch(r"\d+\.png", f)),
        key=int,
    )

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels"), exist_ok=True)

    rows, totals = [], np.zeros(3, np.int64)
    for stem in stems:
        image = np.array(Image.open(os.path.join(img_dir, stem + ".png")).convert("L"))
        rgb = np.array(Image.open(os.path.join(msk_dir, stem + ".png")).convert("RGB"))
        labels = rgb_to_labels(rgb)
        # 7 of the 171 fields have a mask one pixel larger than the image. Both
        # are cropped from the top-left; which row/column is the spare one is
        # ambiguous, but trying all four offsets moves the ferrite/martensite
        # intensity separation by under 2%, so it does not matter.
        image, labels = image[:SIZE, :SIZE], labels[:SIZE, :SIZE]
        if image.shape != (SIZE, SIZE) or labels.shape != (SIZE, SIZE):
            raise ValueError(f"{stem}: too small, {image.shape} / {labels.shape}")

        Image.fromarray(image).save(os.path.join(args.out, "images", stem + ".png"))
        Image.fromarray(labels).save(os.path.join(args.out, "labels", stem + ".png"))

        counts = np.array([(labels == c).sum() for c in (0, 1, 255)], np.int64)
        totals += counts
        valid = counts[0] + counts[1]
        rows.append({
            "stem": stem,
            "martensite_fraction": float(counts[1] / valid) if valid else 0.0,
            "ignore_fraction": float(counts[2] / labels.size),
        })

    # Test = the paper's 7 test fields. In the Zenodo archive they appear as
    # 2_ForResults_Presentation/DBGAN_vs_nnUNET_512_withGTs_ConfMat/27..33; their
    # *_GT_512.png masks match dataset fields 164..170 exactly (martensite IoU
    # 1.000; next best match 0.38), so the archive's 27-33 are renumbered 164-170.
    # Deterministic val/train cut (sha256, not numpy's RNG), overlapping pairs kept together.
    split = make_split([r["stem"] for r in rows], args.seed)

    grand = totals.sum()
    meta = {
        "source": "Zenodo 11224127 (CC BY 4.0), 1_GAN/Data.zip, Data/images_256 + masks_256",
        "note": NOTE,
        "classes": {str(k): v for k, v in NAMES.items()},
        "n_fields": len(rows),
        "size": SIZE,
        "seed": args.seed,
        "pixel_fraction": {NAMES[c]: float(n / grand) for c, n in zip((0, 1, 255), totals)},
        "split_sizes": {k: len(v) for k, v in split.items()},
        "split": split,
        "per_field": rows,
    }
    with open(os.path.join(args.out, "benchmark.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"wrote {len(rows)} pairs to {args.out}")
    for cls, n in zip((0, 1, 255), totals):
        print(f"  {NAMES[cls]:<11} {100 * n / grand:6.2f}% of pixels")
    print("  split:", {k: len(v) for k, v in split.items()})
    mf = np.array([r["martensite_fraction"] for r in rows])
    print(f"  martensite fraction per field: mean {mf.mean():.3f}, "
          f"min {mf.min():.3f}, max {mf.max():.3f}")


if __name__ == "__main__":
    main()
