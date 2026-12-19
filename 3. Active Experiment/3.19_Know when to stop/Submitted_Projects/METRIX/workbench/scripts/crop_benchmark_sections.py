"""Cut section crops from the real full-page benchmark screenshot.

Headless Chrome's one-shot --screenshot does not render scrolled viewports reliably, so
sections of the Benchmark tab are produced as plain PIL crops of the unedited full-page
capture ``11_benchmark_full.png`` (captured from the running app at 1720 px width).
No pixels are edited, added or synthesised.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

SHOTS = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
SOURCE = SHOTS / "11_benchmark_full.png"

# (output filename, top y, bottom y) in pixels of the 1720-px-wide full-page capture
CROPS = [
    ("08_benchmark_charts.png", 1268, 1705),
    ("09_benchmark_perspecimen_tables.png", 1690, 2490),
    ("10_benchmark_roi_table.png", 2410, 3180),
    ("14_benchmark_crosschecks_files.png", 3110, 3700),
]


def main() -> int:
    if not SOURCE.exists():
        raise SystemExit(f"Missing full-page capture: {SOURCE}")
    img = Image.open(SOURCE)
    if img.size != (1720, 3980):
        print(f"note: source size is {img.size}; crops use fixed y bands for the documented 1720x3980 layout")
    for name, top, bottom in CROPS:
        out = SHOTS / name
        img.crop((0, top, img.size[0], bottom)).save(out)
        print(f"[ok] {name}: crop y={top}..{bottom} of {SOURCE.name} -> {out.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
