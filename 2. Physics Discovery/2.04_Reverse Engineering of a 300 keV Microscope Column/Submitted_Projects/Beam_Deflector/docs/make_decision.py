"""Plot the manufactured case from the archived numerical check.

Run python -B docs/make_decision.py from the repository root. Uses Pillow
12.1.1 and the DejaVu fonts shipped with Matplotlib 3.10.8. Only decision.png
is written. No optical fit, camera call, or fabricated detector pixels.

study/offline/fixture.py constructs ideal centroids and sets all four RMS
radii to 0.5 mm. The left map uses the saved centroids as points, not images.
The labels use the local model from study/candidate.py (features, forecast).
The right panel reads estimates and SDs directly from the saved transcript.
"""

import argparse
from functools import lru_cache
from importlib.util import find_spec
import json
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
FONTS = Path(find_spec("matplotlib").origin).parent / "mpl-data/fonts/ttf"
INK, MUTED, PAPER = "#102f32", "#3f5e60", "#f8fbf9"
TEAL, RUST, RULE = "#006d60", "#a74a23", "#ceddda"
W, H, S = 960, 620, 4


def read_case(root):
    study = root / "study"
    doc = json.loads((study / "examples/measurement-template.json").read_text("utf-8"))
    model = json.loads((study / "model.json").read_text("utf-8"))
    report = (study / "tests/detached.txt").read_text("utf-8").split("New local JSON")[0]
    if (doc["instrument"], doc["origin"], doc["units"]["xy_r_det"], len(doc["frames"])) != (
            "manufactured", "analytical", "mm", 102):
        raise ValueError("Expected the 102 analytical summaries in detector millimeters")
    points = []
    for j, (row, coef) in enumerate(zip(doc["frames"][-4:], model["coefficients"]["local"],
                                        strict=True), 98):
        x, y, radius = (row[k] for k in ("x", "y", "r"))
        r = math.hypot(x, y)
        if not (row["control"]["j"] == j and radius == 0.5 and row["pixels"] > 0
                and row["intensity"] / row["meta"]["electrons"] > 0.985
                and max(abs(x), abs(y)) + 2 * radius < 28.672 and r > 0.03):
            raise ValueError("Expected all four eligible gun views with assigned RMS radii")
        a, b, c = coef
        points.append((x, y, 1000 * (a + b * r / 20 + c * radius)))

    def fit(name):
        match = re.search(rf"^{name}\s+([\d.]+)\s+([\d.]+)\s+", report, re.M)
        return tuple(map(float, match.groups()))

    z = float(re.search(r"reference deflector position is ([\d.]+) mm", report)[1])
    old, new = fit("Baseline"), fit("Updated fit")
    if not (z == old[0] and new[0] - 2 * new[1] > z and new[1] < old[1]):
        raise ValueError("This layout requires the archived narrower interval that misses")
    return points, z, old, new


@lru_cache(maxsize=None)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONTS / name), round(S * size),
                              layout_engine=ImageFont.Layout.BASIC)


def xy(x, y):
    return round(S*x), round(S*y)


def render(root):
    points, ref, old, new = read_case(root)
    canvas = Image.new("RGB", xy(W, H), PAPER)
    pen = ImageDraw.Draw(canvas)

    def label(x, y, text, size=18, color=INK, bold=False, anchor="lm", background=None):
        face = font(size, bold)
        bounds = pen.textbbox(xy(x, y), text, font=face, anchor=anchor)
        if min(bounds) < 0 or bounds[2] > W*S or bounds[3] > H*S:
            raise ValueError(f"Clipped label {text!r}")
        if background:
            x1, y1, x2, y2 = bounds
            pen.rectangle((x1-S*3, y1-S*2, x2+S*3, y2+S*2), fill=background)
        pen.text(xy(x, y), text, fill=color, font=face, anchor=anchor)
        return bounds

    def line(x1, y1, x2, y2, color, w=1):
        pen.line([xy(x1, y1), xy(x2, y2)], fill=color, width=round(w*S))

    def dot(x, y, r, color):
        pen.ellipse([xy(x-r, y-r), xy(x+r, y+r)], fill=color)

    label(32, 41, "A narrower interval misses the known position", 31, INK, True)
    label(33, 82, "Manufactured case   ·   The centers match the optical model. Each RMS radius is set to 0.50 mm.",
          18, MUTED)
    line(32, 111, 928, 111, RULE, 1.5)

    label(32, 140, "Spot centers by view", 22, INK, True)
    label(32, 171, "Predicted radial offsets (+ outward)", 17.7, MUTED)
    # Superpose points from four distinct settings on the same 57.344 mm field.
    cx, cy, half = 204, 373, 172
    k = half / 28.672
    field = "#10393d"
    pen.rectangle([xy(cx-half, cy-half), xy(cx+half, cy+half)], fill=field)
    for j in range(-2, 3):
        off = 10 * k * j
        grid = "#39696b" if j else "#70a5a2"
        line(cx+off, cy-half, cx+off, cy+half, grid, 0.8)
        line(cx-half, cy+off, cx+half, cy+off, grid, 0.8)
    for x, y, _ in points:
        line(cx, cy, cx+x*k, cy-y*k, "#5c918f", 1.3)
    line(cx-8, cy, cx+8, cy, "#bddfda", 2)
    line(cx, cy-8, cx, cy+8, "#bddfda", 2)
    # Leaders label the signed model offsets. Their lengths carry no magnitude.
    labels = [(218, 256, 208, 256), (53, 229, 121, 249),
              (211, 465, 289, 444), (49, 416, 85, 394)]
    for n, ((x, y, bias), (tx, ty, lx, ly)) in enumerate(zip(points, labels), 1):
        px, py = cx+x*k, cy-y*k
        line(px, py, lx, ly, "#cce8e2", 1.3)
        dot(px, py, 7, field)
        dot(px, py, 5.4, "#97f0d5")
        label(tx, ty, f"V{n}", 17, "#97f0d5", True, background=field)
        value = f"{bias:+.1f} µm".replace("-", "−")
        label(tx+34, ty, value, 17.5, "white", True, background=field)
    line(51, 520, 51+10*k, 520, "#f8fbf9", 3)
    label(121, 519, "10 mm", 16.5, "#f8fbf9", background=field)

    label(414, 140, "Gun deflector position", 22, INK, True)
    label(414, 171, "Bars show ±2 reported standard deviations.", 18, MUTED)

    def zpx(z):
        return 668 + (z-ref) * 57.5

    for z in (334, 336, 338, 340, 342):
        x = zpx(z)
        line(x, 238, x, 486, RULE)
        label(x, 501, str(z), 17.5, MUTED, anchor="mm")
    line(414, 478, 928, 478, "#7e9b98", 1.3)
    label(671, 535, "Distance from the source (mm)", 18.5, MUTED, anchor="mm")
    x0 = zpx(ref)
    label(x0, 216, f"Known position   {ref:.3f} mm", 19, TEAL, True, "mm")
    for t in range(237, 477, 10):
        line(x0, t, x0, t+6, TEAL, 1.8)

    for sample, y, color, title in ((old, 298, TEAL, "Original fit"),
                                     (new, 388, RUST, "After correction")):
        center, sd = sample
        left, pos, right = [zpx(center+i*sd) for i in (-2, 0, 2)]
        label(420, y-34, title, 19.5, color, True, background=PAPER)
        label(922, y-34, f"{center:.3f} mm", 19.5, color, True, "rm", PAPER)
        line(left, y, right, y, color, 4)
        for end in (left, right):
            line(end, y-11, end, y+11, color, 3)
        if sample == old:
            dot(pos, y, 8.5, color)
        else:
            pen.polygon([xy(pos-11, y), xy(pos, y-11), xy(pos+11, y), xy(pos, y+11)], fill=color)
    x1 = zpx(new[0])
    line(x1, 401, x1, 438, RUST, 1.5)
    line(x0, 434, x1, 434, RUST, 2)
    for x, step in ((x0, 9), (x1, -9)):
        pen.polygon([xy(x, 434), xy(x+step, 429), xy(x+step, 439)], fill=RUST)
    label(x0-18, 434, f"{new[0]-ref:.3f} mm error", 19.5, RUST, True, "rm", PAPER)

    line(32, 564, 928, 564, RULE, 1.5)
    gap = new[0] - 2 * new[1] - ref
    left = label(32, 592, "All four views pass screening.", 19.5, INK, True)
    right = label(928, 592, f"Truth lies {gap:.3f} mm outside the new interval.", 19.5,
                  RUST, True, "rm")
    if left[2] + 10*S > right[0]:
        raise ValueError("Overlapping footer labels")
    return canvas.resize((W*2, H*2), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository containing study/ and the archived example")
    render(parser.parse_args().root).save(HERE / "decision.png", optimize=True)
