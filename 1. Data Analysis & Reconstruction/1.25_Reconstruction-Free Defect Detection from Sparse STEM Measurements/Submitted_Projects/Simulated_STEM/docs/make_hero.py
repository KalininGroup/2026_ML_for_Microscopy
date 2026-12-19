"""Compare processing time, pooled F1 and own-match position error.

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


def label(x, y, text, size=19, color=None, bold=False, anchor="lm", halo=False):
    face = font(size, bold)
    point = xy(x, y)
    bounds = draw.textbbox(point, text, font=face, anchor=anchor)
    if min(bounds) < 0 or bounds[2] > canvas.width or bounds[3] > canvas.height:
        raise ValueError(f"Clipped label {text!r}")
    if halo:
        x0, y0, x1, y1 = bounds
        draw.rectangle((x0 - 5*S, y0 - 3*S, x1 + 5*S, y1 + 3*S), fill=PAPER)
    draw.text(point, text, font=face, fill=color or INK, anchor=anchor)


def line(x1, y1, x2, y2, color, width=1):
    draw.line([xy(x1, y1), xy(x2, y2)], fill=color, width=round(width * S))


def box(x1, y1, x2, y2, color):
    draw.rectangle([xy(x1, y1), xy(x2, y2)], fill=color)


W, H = 960, 538
INK, MUTED = "#28213d", "#4f4966"
PAPER, RULE = "#fbfaff", "#ddd9ea"
PURPLE, BLUE, AMBER = "#6232aa", "#046687", "#975314"
canvas = Image.new("RGB", xy(W, H), PAPER)
draw = ImageDraw.Draw(canvas)


def x_time(ms):
    return 84 + (924 - 84) * ms / 120


def y_error(px):
    # An expanded, labeled y scale for point coordinates, not a bar length.
    return 366 - 224 * (px - .50) / .10


def point(row, name, color, shape, side):
    ms = float(row["median_ms"])
    px = float(row["error"])
    x, y = x_time(ms), y_error(px)
    if shape == "circle":
        draw.ellipse([xy(x - 10, y - 10), xy(x + 10, y + 10)], fill=color)
    elif shape == "square":
        box(x - 9, y - 9, x + 9, y + 9, color)
    else:
        draw.polygon([xy(x, y - 13), xy(x + 13, y), xy(x, y + 13), xy(x - 13, y)],
                     fill=color)
    anchor = "lm" if side > 0 else "rm"
    tx = x + 25 * side
    f1 = float(row["f1"])
    label(tx, y - 13, f"{name}  ·  F1 {f1:.4f}", 20, color, True, anchor, halo=True)
    label(tx, y + 15, f"{ms:.2f} ms  ·  {px:.3f} px", 19, INK, False, anchor, halo=True)


def render(root):
    rows = {r["method"]: r for r in records(root / "paper/comparison.csv")}
    grid = records(root / "study/science/data/cnn/emseek.csv")
    direct = {r["stress"]: r for r in grid
              if float(r["percent"]) == 20 and r["model"] == "direct"}
    pooled, noisy = direct["pooled"], direct["read_noise"]
    for row in rows.values():
        hits, fp, fn = (int(row[k]) for k in ("hits", "false", "missed"))
        if hits + fn != int(pooled["truth"]):
            raise ValueError("Methods must share the target count")
        if abs(float(row["f1"]) - 2 * hits / (2 * hits + fp + fn)) > 1e-10:
            raise ValueError("Mismatch between F1 and matched appearances")
    if (int(pooled["groups"]), int(pooled["addresses"])) != (21, 209715):
        raise ValueError("Unexpected field count or measurement budget")
    raw = rows["direct"]
    if (int(raw["hits"]) != int(pooled["hits"]) or
            float(raw["median_ms"]) != float(pooled["warm_median_ms"])):
        raise ValueError("Paper and archive disagree on the direct comparison")
    if not float(noisy["precision"]) < .9 <= float(pooled["precision"]):
        raise ValueError("Precision comparison changed")

    label(32, 39, "Faster screening or lower position error?", 33, INK, True)
    label(33, 79, "21 simulated fields   ·   20% sampling   ·   Native and noisy views pooled",
          20, MUTED)
    label(33, 115, "Mean position error on each method’s matches (px)", 18.5, INK, True)
    for ms in range(0, 121, 20):
        x = x_time(ms)
        line(x, 142, x, 366, RULE, 1)
        label(x, 390, str(ms), 18, MUTED, False, "mm")
    for hundredths in range(50, 61, 2):
        y = y_error(hundredths / 100)
        line(84, y, 924, y, RULE, 1)
        label(69, y, f"{hundredths/100:.2f}", 18, MUTED, False, "rm")
    line(84, 142, 84, 366, MUTED, 1.3)
    line(84, 366, 924, 366, MUTED, 1.3)
    point(rows["direct"], "Direct", PURPLE, "circle", -1)
    point(rows["local_marked"], "Local fill", BLUE, "square", 1)
    point(rows["marked"], "Fourier fill", AMBER, "diamond", -1)
    label(504, 423, "Median processing time per field on one CPU thread (ms)",
          18.5, INK, True, "mm")

    box(0, 453, W, H, "#f0ebfb")
    saving = 1 - float(raw["median_ms"]) / float(rows["local_marked"]["median_ms"])
    label(33, 479, f"Direct detection used {saving:.1%} less processing time than local filling.",
          19, INK, True)
    label(33, 512, "Direct precision", 20, INK)
    label(241, 512, f"{float(pooled['precision']):.1%} pooled", 20, PURPLE, True)
    label(462, 512, f"{float(noisy['precision']):.1%} noisy only", 20, "#a52c4c", True)
    label(926, 512, "Target ≥90%", 20, INK, True, "rm")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository containing the archived data")
    render(parser.parse_args().root)
    out = HERE / "hero.png"
    canvas.resize((2 * W, 2 * H), Image.Resampling.LANCZOS).save(out, optimize=True)
    print(out)
