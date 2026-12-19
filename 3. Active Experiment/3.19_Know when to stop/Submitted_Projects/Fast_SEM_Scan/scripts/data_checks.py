"""Describe the public subset before any training. Fits nothing.

Writes results/data_checks/: reference fractions, per-class area shares,
frame sizes, view-to-view registration shift, and how far a one-pixel
boundary change moves the reference fraction (label noise floor).
"""

import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

DATA = Path("data/processed")
RAW = Path("data/raw")
OUT = Path("results/data_checks")
VIEWS = ("bse_low", "bse_high", "se_low", "se_high")


def palette():
    text = (RAW / "Classes.txt").read_text()
    found = re.findall(r'"(\w+)"\s*:\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)', text)
    return {name: (int(r), int(g), int(b)) for name, r, g, b in found}


def shift(a, b, window=512):
    """Integer (dy, dx) that best aligns b to a, from gradient-magnitude correlation."""

    def prep(x):
        x = x.astype(float)
        x = (x - x.mean()) / (x.std() + 1e-6)
        g = np.hypot(ndi.sobel(ndi.gaussian_filter(x, 2), 0), ndi.sobel(ndi.gaussian_filter(x, 2), 1))
        h, w = g.shape
        t, l = (h - window) // 2, (w - window) // 2
        g = g[t : t + window, l : l + window]
        return g - g.mean()

    fa, fb = np.fft.rfft2(prep(a)), np.fft.rfft2(prep(b))
    cc = np.fft.irfft2(fa * np.conj(fb), s=(window, window))
    dy, dx = np.unravel_index(np.argmax(cc), cc.shape)
    dy = dy - window if dy > window // 2 else dy
    dx = dx - window if dx > window // 2 else dx
    peak = cc.max() / (np.sqrt((prep(a) ** 2).sum() * (prep(b) ** 2).sum()) + 1e-9)
    return int(dy), int(dx), float(peak)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    classes = palette()
    index = json.loads((DATA / "index.json").read_text())["regions"]
    rows, reg_rows = [], []
    for region in index:
        roi = region["roi"]
        label = np.load(DATA / "labels" / f"{roi}.npy").astype(bool)
        top, left, h, w = region["crop_yxhw"]
        fid = region["views"]["bse_low"]["file_id"]
        rgb = np.asarray(Image.open(RAW / f"Masks/{fid}_Mask.png").convert("RGB"))[
            top : top + h, left : left + w
        ]
        shares = {
            name: float(np.all(rgb == colour, axis=-1).mean()) * 100
            for name, colour in classes.items()
        }
        grown = ndi.binary_dilation(label).mean() * 100
        shrunk = ndi.binary_erosion(label).mean() * 100
        boundary = (ndi.binary_dilation(label) ^ ndi.binary_erosion(label)).mean() * 100
        rows.append(
            {
                "roi": roi,
                "specimen": region["specimen"],
                "original_hw": "x".join(map(str, region["original_hw"])),
                "low_dwell_us": region["views"]["bse_low"]["dwell_s"] * 1e6,
                "reference_fraction_pp": round(label.mean() * 100, 2),
                "plus_1px_pp": round(grown - label.mean() * 100, 2),
                "minus_1px_pp": round(shrunk - label.mean() * 100, 2),
                "boundary_band_pp": round(boundary, 2),
                **{f"class_{k}_pp": round(v, 2) for k, v in shares.items()},
            }
        )
        images = {v: np.load(DATA / "images" / f"{roi}__{v}.npy") for v in VIEWS}
        for other in VIEWS[1:]:
            dy, dx, peak = shift(images["bse_low"], images[other])
            reg_rows.append(
                {"roi": roi, "reference": "bse_low", "view": other, "dy": dy, "dx": dx, "peak": round(peak, 3)}
            )
        stats = {v: (int(images[v].min()), int(images[v].max()), round(float(images[v].mean()), 1)) for v in VIEWS}
        rows[-1]["intensity_min_max_mean"] = json.dumps(stats)
    for name, data in (("regions.csv", rows), ("registration.csv", reg_rows)):
        with (OUT / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for r in rows:
        print(
            f"{r['roi']:28s} {r['original_hw']:>10s} low={r['low_dwell_us']:.1f}us "
            f"frac={r['reference_fraction_pp']:6.2f}  +1px={r['plus_1px_pp']:+.2f} -1px={r['minus_1px_pp']:+.2f}"
        )
    print()
    names = list(classes)
    print("class shares (pp):", ", ".join(names))
    for r in rows:
        print(f"{r['roi']:28s}", "  ".join(f"{r[f'class_{k}_pp']:6.2f}" for k in names))
    print()
    for r in reg_rows:
        print(f"{r['roi']:28s} {r['view']:9s} dy={r['dy']:+d} dx={r['dx']:+d} peak={r['peak']}")


if __name__ == "__main__":
    main()
