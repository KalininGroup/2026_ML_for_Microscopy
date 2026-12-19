#!/usr/bin/env python3
"""Crop and losslessly optimize bundled matplotlib-exported MoS2 cAFM PNGs.

Matches `detectMatplotlibPlotBox` in `src/pipeline/runner.ts`:
  - Detects the inner axes spines on white-background matplotlib figures
  - Insets 2 px inside the black spine so border lines are excluded
  - Resizes with area (`BOX`) interpolation to 256x256 lossless 8-bit RGB PNG
    (`optimize=True, compress_level=9`) while preserving exact filenames.
  - Verifies `invertHotColormap` parity on 128x128 downsampled samples before writing.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

FALLBACK_BOX = (126, 52, 693, 619)  # (left, top, right, bottom)
TARGET_SIZE = 256
PARITY_GRID = 128


def detect_matplotlib_plot_box(img: Image.Image) -> Optional[Tuple[int, int, int, int]]:
    """Mirror `detectMatplotlibPlotBox` from `src/pipeline/runner.ts`."""
    w, h = img.size
    if w < 200 or h < 200:
        return None

    rgb = img.convert("RGB")
    px = rgb.load()

    def is_near_white(x: int, y: int) -> bool:
        r, g, b = px[x, y]
        return r >= 242 and g >= 242 and b >= 242

    def is_dark_spine(x: int, y: int) -> bool:
        r, g, b = px[x, y]
        return r < 60 and g < 60 and b < 60

    if not (is_near_white(4, 4) and is_near_white(w - 5, 4) and is_near_white(4, h - 5)):
        return None

    mid_y = round(h * 0.44)
    mid_x = round(w * 0.56)

    def is_vertical_spine(col: int) -> bool:
        y0 = round(h * 0.15)
        y1 = round(h * 0.75)
        dark = sum(1 for y in range(y0, y1, 2) if is_dark_spine(col, y))
        return dark >= (y1 - y0) * 0.35

    def is_horizontal_spine(row: int) -> bool:
        x0 = round(w * 0.25)
        x1 = round(w * 0.85)
        dark = sum(1 for x in range(x0, x1, 2) if is_dark_spine(x, row))
        return dark >= (x1 - x0) * 0.35

    left = next((x for x in range(20, int(w * 0.4)) if is_dark_spine(x, mid_y) and is_vertical_spine(x)), -1)
    right = next((x for x in range(w - 2, int(w * 0.65), -1) if is_dark_spine(x, mid_y) and is_vertical_spine(x)), -1)
    top = next((y for y in range(10, int(h * 0.3)) if is_dark_spine(mid_x, y) and is_horizontal_spine(y)), -1)
    bottom = next((y for y in range(h - 20, int(h * 0.6), -1) if is_dark_spine(mid_x, y) and is_horizontal_spine(y)), -1)

    if left >= 0 and right > left + 100 and top >= 0 and bottom > top + 100:
        # Matches runner.ts: x=left+2, y=top+2, width=right-left-3, height=bottom-top-3
        return (left + 2, top + 2, right - 1, bottom - 1)

    if abs(h - 729) <= 6 and 700 <= w <= 736:
        return FALLBACK_BOX

    return None


def invert_hot_scalar(img_rgb: Image.Image) -> list[float]:
    """Exact mirror of `invertHotColormap` in `src/pipeline/dsp.ts`."""
    out: list[float] = []
    for r, g, b in img_rgb.getdata():
        val = (0.375 * r + 0.375 * g + 0.250 * b) / 255.0
        out.append(0.0 if val < 0.0 else 1.0 if val > 1.0 else val)
    return out


def optimize_one(path: Path) -> Tuple[bytes, int, int, Optional[Tuple[int, int, int, int]]]:
    orig_bytes = path.stat().st_size
    with Image.open(path) as im:
        box = detect_matplotlib_plot_box(im)
        rgb = im.convert("RGB")
        cropped = rgb.crop(box) if box is not None else rgb
        if cropped.size != (TARGET_SIZE, TARGET_SIZE):
            resized = cropped.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BOX)
        else:
            resized = cropped

    buf = io.BytesIO()
    resized.save(buf, format="PNG", optimize=True, compress_level=9)
    data = buf.getvalue()
    return data, orig_bytes, len(data), box


def check_parity(path: Path) -> Tuple[float, float, Optional[Tuple[int, int, int, int]]]:
    with Image.open(path) as im:
        box = detect_matplotlib_plot_box(im)
        rgb = im.convert("RGB")
        cropped = rgb.crop(box) if box is not None else rgb
        ref_128 = cropped.resize((PARITY_GRID, PARITY_GRID), Image.Resampling.BILINEAR)

        opt_256 = (
            cropped.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.BOX)
            if cropped.size != (TARGET_SIZE, TARGET_SIZE)
            else cropped
        )
        buf = io.BytesIO()
        opt_256.save(buf, format="PNG", optimize=True, compress_level=9)
        buf.seek(0)
        reloaded = Image.open(buf).convert("RGB")
        assert detect_matplotlib_plot_box(reloaded) is None, f"Re-opened {path.name} triggered crop!"
        opt_128 = reloaded.resize((PARITY_GRID, PARITY_GRID), Image.Resampling.BILINEAR)

    s_ref = invert_hot_scalar(ref_128)
    s_opt = invert_hot_scalar(opt_128)
    diffs = [abs(a - b) for a, b in zip(s_ref, s_opt)]
    return sum(diffs) / len(diffs), max(diffs), box


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("public/assets/aistudio"),
        help="Directory containing bundled reference PNGs",
    )
    parser.add_argument("--apply", action="store_true", help="Overwrite PNG files in place")
    args = parser.parse_args()

    files = sorted(args.dir.glob("*.png"))
    if not files:
        raise SystemExit(f"No PNG files found in {args.dir}")

    # Verify parity on representative frames from DS1, DS3, DS4 (when present)
    sample_indices = sorted({0, min(82, len(files) - 1), min(164, len(files) - 1)})
    print("Parity check (128x128 invertHotColormap, ref vs 256x256 lossless PNG):")
    for idx in sample_indices:
        p = files[idx]
        mean_d, max_d, box = check_parity(p)
        print(f"  {p.name}: box={box}, mean_abs_diff={mean_d:.5f}, max_abs_diff={max_d:.5f}")
        if mean_d >= 0.01:
            raise SystemExit(f"Parity check failed for {p.name}: mean_abs_diff={mean_d:.5f} >= 0.01")

    if not args.apply:
        print("Dry run complete (pass --apply to overwrite files).")
        return

    total_before = 0
    total_after = 0
    cropped_count = 0
    for p in files:
        data, before, after, box = optimize_one(p)
        p.write_bytes(data)
        total_before += before
        total_after += after
        if box is not None:
            cropped_count += 1

    print(
        f"Optimized {len(files)} PNGs ({cropped_count} cropped): "
        f"{total_before / (1024 * 1024):.2f} MB -> {total_after / (1024 * 1024):.2f} MB "
        f"({(1 - total_after / max(1, total_before)) * 100:.1f}% reduction)"
    )


if __name__ == "__main__":
    main()
