"""Render the direct CNN's paired precision and recall from saved counts.

From the repository root run python -B docs/make_decision.py. Uses only the
archived table, Pillow and Matplotlib's DejaVu Sans fonts. Reference render
uses Python 3.14.0, Pillow 12.1.1 and Matplotlib 3.10.8.
"""
from argparse import ArgumentParser
import csv
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from math import isclose
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONTS = Path(find_spec("matplotlib").origin).parent / "mpl-data/fonts/ttf"
INK, MUTED = "#28213d", "#4f4966"
PURPLE, LIGHT, TEAL = "#6232aa", "#a891d4", "#086a5e"
PAPER, GREEN, RULE = "#fbfaff", "#dcf4ee", "#ddd9ea"
W, H, S = 960, 632, 4
canvas = Image.new("RGB", (S * W, S * H), PAPER)
draw = ImageDraw.Draw(canvas)


def observations(root):
    data = root / "study/science/data"
    path = data / "cnn/emseek.csv"
    with (data / "receipts.csv").open(encoding="utf-8", newline="") as src:
        receipt, = (r for r in csv.DictReader(src)
                    if (r["study"], r["table"]) == ("cnn", path.name))
    if sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("CNN table differs from the archive")
    points = {}
    with path.open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            if row["model"] != "direct" or row["stress"] not in ("clean", "read_noise"):
                continue
            key = float(row["percent"]), row["stress"]
            hits, calls, sites, n = (int(row[k]) for k in ("hits", "calls", "truth", "groups"))
            if (key in points or (sites, n) != (3133, 21)
                    or not isclose(hits / calls, float(row["precision"]))
                    or not isclose(hits / sites, float(row["recall"]))):
                raise ValueError(f"Check grouping or counts for {key}")
            points[key] = (100 * hits / sites, 100 * hits / calls, hits, calls - hits)
    return points


def xy(x, y):
    return round(S * x), round(S * y)


@lru_cache(None)
def face(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONTS / name), round(S * size),
                              layout_engine=ImageFont.Layout.BASIC)


def label(x, y, text, size=18, color=INK, bold=False, anchor="lm"):
    font = face(size, bold)
    box = draw.textbbox(xy(x, y), text, font=font, anchor=anchor)
    if min(box) < 0 or box[2] > W * S or box[3] > H * S:
        raise ValueError(f"Clipped label {text}")
    draw.text(xy(x, y), text, font=font, fill=color, anchor=anchor)


def line(x, y, u, v, color=RULE, width=1):
    draw.line((xy(x, y), xy(u, v)), fill=color, width=round(S * width))


def marker(x, y, noisy):
    if noisy:
        draw.polygon([xy(x, y-9), xy(x+9, y), xy(x, y+9), xy(x-9, y)], PURPLE)
    else:
        draw.ellipse((xy(x-7, y-7), xy(x+7, y+7)), PAPER, INK, 3 * S)


def render(points):
    label(32, 39, "With added noise, no fraction met both targets", 31, INK, True)
    label(33, 80, "Direct CNN   ·   21 simulated WSe₂ images   ·   3,133 sites per condition", 20, MUTED)
    line(32, 109, 928, 109)
    marker(42, 137, False)
    label(59, 137, "Native", 18)
    marker(163, 137, True)
    label(180, 137, "Added noise", 18, PURPLE, True)
    draw.rectangle((xy(337, 128), xy(357, 146)), GREEN, TEAL, S)
    label(368, 137, "Both targets met", 18, TEAL)
    label(928, 137, "Labels show the sampling fraction", 18, MUTED, anchor="rm")

    def x(recall):
        return 86 + (recall - 15) * 9.35

    def y(precision):
        return 492 - (precision - 87) * 34

    label(34, 180, "Precision  ·  correct calls / all calls", 18, MUTED, True)
    draw.rectangle((xy(x(75), y(95.5)), xy(x(100), y(90))), GREEN)
    for t in (88, 90, 92, 94):
        line(x(15), y(t), x(100), y(t), TEAL if t == 90 else RULE, 1.6 if t == 90 else 1)
        label(x(15)-12, y(t), f"{t}%", 17, TEAL if t == 90 else MUTED, t == 90, "rm")
    for t in (20, 30, 40, 50, 60, 75, 90, 100):
        if t == 75:
            line(x(t), y(87), x(t), y(95.5), TEAL, 1.6)
        else:
            line(x(t), y(87), x(t), y(87)+6, MUTED, 1.4)
        label(x(t), 516, f"{t}%", 17, TEAL if t == 75 else MUTED, t == 75, "mm")
    line(x(15), y(87), x(100), y(87), MUTED, 1.2)
    label(480, 547, "Recall  ·  sites found / all sites", 18, MUTED, True, "mm")

    for fraction in (10, 15, 17.5, 20, 25):
        a, b = (points[fraction, stress] for stress in ("clean", "read_noise"))
        ax, ay, bx, by = x(a[0]), y(a[1]), x(b[0]), y(b[1])
        if not (a[0] > b[0] and a[1] > b[1] and (b[0] < 75 or b[1] < 90)):
            raise ValueError("Review caption against the paired data")
        line(ax, ay, bx, by, LIGHT, 3)
        marker(ax, ay, False)
        marker(bx, by, True)
        dx, dy = (29, -39) if fraction == 17.5 else (0, -24)
        label(ax+dx, ay+dy, f"{fraction:g}%", 19, INK, True, "mm")

    a, b = (points[f, "read_noise"] for f in (20, 25))
    line(555, 430, x(a[0])-12, 430, LIGHT, 1.5)
    line(x(a[0])-12, 430, x(a[0])-4, y(a[1])+11, LIGHT, 1.5)
    label(226, 414, "20% sampled with noise", 18, INK, True)
    label(226, 442, f"{a[0]:.1f}% recall, {a[1]:.1f}% precision", 19, PURPLE, True)
    line(32, 571, 928, 571)
    label(480, 602, f"With noise, 25% vs 20% yielded {b[2]-a[2]} more hits and "
          f"{b[3]-a[3]} more false calls.", 21, PURPLE, True, "mm")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository containing study/science/data")
    render(observations(parser.parse_args().root))
    out = HERE / "decision.png"
    canvas.resize((2 * W, 2 * H), Image.Resampling.LANCZOS).save(out, optimize=True)
    print(out)
