"""Compare axial errors and the paired uncertainty in two differences.

Run python -B docs/make_hero.py from the repository root. Reads only the
bundled tables. No model fitting, simulation or downloads. Rendered using
CPython 3.14.0, Pillow 12.1.1 and the fonts bundled with Matplotlib 3.10.8.
"""

from argparse import ArgumentParser
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
import csv

from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
FONT_DIR = Path(find_spec("matplotlib").origin).parent / "mpl-data" / "fonts" / "ttf"
S = 4  # Draw in quarter-pixels, then downsample to twice the layout size.


def records(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


@lru_cache(maxsize=None)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / name), round(S * size),
                              layout_engine=ImageFont.Layout.BASIC)


def xy(x, y):
    return (round(x * S), round(y * S))


def label(x, y, text, size=19, color=None, bold=False, anchor="lm"):
    face = font(size, bold)
    point = xy(x, y)
    bounds = draw.textbbox(point, text, font=face, anchor=anchor)
    if min(bounds) < 0 or bounds[2] > canvas.width or bounds[3] > canvas.height:
        raise ValueError(f"Clipped label {text!r}")
    draw.text(point, text, font=face, fill=color or INK, anchor=anchor)


def line(x1, y1, x2, y2, color, width=1):
    draw.line([xy(x1, y1), xy(x2, y2)], fill=color, width=round(width * S))


def box(x1, y1, x2, y2, color):
    draw.rectangle([xy(x1, y1), xy(x2, y2)], fill=color)


W, H = 960, 476
INK, MUTED = "#102f32", "#3f5e60"
TEAL, RUST = "#006d60", "#a74a23"
PAPER, RULE = "#f8fbf9", "#ceddda"
canvas = Image.new("RGB", xy(W, H), PAPER)
draw = ImageDraw.Draw(canvas)


def error_x(um):
    # The plotted quantity is a difference, so a CI may run below zero.
    return 545 + 1.84 * um


def estimate(y, row, color):
    low, mid, high = (1000 * float(row[k]) for k in ("lower", "full_advantage", "upper"))
    left, point, right = map(error_x, (low, mid, high))
    line(left, y, right, y, color, 3)
    for x in (left, right):
        line(x, y - 7, x, y + 7, color, 2.5)
    draw.ellipse([xy(point - 8, y - 8), xy(point + 8, y + 8)], fill=color)
    bounds = f"{low:.0f} to {high:.0f}".replace("-", "−")
    if low < 0:
        label(right + 16, y, f"{mid:.0f}  ({bounds})", 19, color, True)
    else:
        label(point, y + 26, f"{mid:.0f}  ({bounds})", 19, color, True, "mm")


def render(root):
    data = root / "study/evidence/recovery/assessment"
    stats = {r["arm"]: r for r in records(data / "summary.csv")}
    paired = {r["against"]: r for r in records(data / "contrasts.csv")
              if r["metric"] == "height_saved_mm"}
    coverage = {r["arm"]: int(r["covered"]) for r in records(data / "properties.csv")
                if r["parameter"] == "gun_deflector.z_mm"}
    order = ("distance", "no_current", "full")
    errors = {k: 1000 * float(stats[k]["height_mae_mm"]) for k in order}
    n = int(stats["full"]["columns"])
    for key in order:
        row = stats[key]
        if (int(row["columns"]), int(row["images"]), int(row["units"])) != (n, 102*n, 51*n):
            raise ValueError("Methods must share the instrument and acquisition counts")
        if key != "full":
            reduction = float(paired[key]["full_advantage"]) * 1000
            if abs(errors[key] - errors["full"] - reduction) > 1e-7:
                raise ValueError("Mean difference disagrees with the paired contrast")

    change = paired["distance"]
    pct = 100 * (1 - errors["full"] / errors["distance"])
    label(32, 41, f"Spot width and recalibration cut axial error by {pct:.0f}%", 30, INK, True)
    label(33, 82, f"{n} simulated microscopes   ·   102 images and 51 acquisition units each",
          20, MUTED)
    line(32, 111, 928, 111, RULE, 1.5)

    label(33, 138, "Deflector fit", 18, MUTED, True)
    label(322, 138, "Mean", 18, MUTED, True, "rm")
    label(322, 162, "abs. error", 18, MUTED, False, "rm")
    label(430, 138, "Within", 18, MUTED, True, "rm")
    label(430, 162, "±2 SD", 18, MUTED, False, "rm")
    label(462, 138, "Mean error reduction with the full fit (µm)", 18, INK, True)
    label(462, 162, "Points with paired 95% bootstrap intervals", 17.5, MUTED)

    box(22, 326, 938, 377, "#e4f2ed")
    for tick in range(-50, 201, 50):
        x = error_x(tick)
        line(x, 181, x, 377, "#6c8885" if not tick else RULE, 2 if not tick else 1)
        label(x, 396, str(tick).replace("-", "−"), 17.5, MUTED, False, "mm")

    for key, y in zip(order, (209, 283, 351)):
        accent = TEAL if key == "full" else INK
        if key == "no_current":
            label(33, y - 12, "Width, no extra", 19, INK)
            label(33, y + 12, "deflector current", 19, INK)
        else:
            name = "Full correction" if key == "full" else "Displacement only"
            label(33, y, name, 19, accent, key == "full")
        label(322, y, f"{errors[key]:.0f} µm", 21, accent, True, "rm")
        label(430, y, f"{coverage[key]}/{n}", 21, accent, key == "full", "rm")
        if key == "full":
            box(error_x(0) - 6, y - 6, error_x(0) + 6, y + 6, TEAL)
            label(error_x(0) + 18, y, "Reference", 19, TEAL, True)
        else:
            estimate(y - (9 if key == "distance" else 0), paired[key],
                     TEAL if key == "distance" else RUST)

    line(32, 420, 928, 420, RULE, 1.5)
    label(33, 447, "Full fit vs displacement alone", 18.5, MUTED)
    label(928, 447, f"{change['wins']} lower errors   ·   {change['ties']} ties   ·   "
                    f"{change['losses']} higher errors", 19, INK, True, "rm")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository containing the archived data")
    render(parser.parse_args().root)
    out = HERE / "hero.png"
    canvas.resize((2 * W, 2 * H), Image.Resampling.LANCZOS).save(out, optimize=True)
    print(out)
