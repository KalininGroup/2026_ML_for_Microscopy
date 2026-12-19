"""Account for all specimen and vacuum frames, including declined attempts.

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


W, H = 960, 574
INK, MUTED = "#f7fbff", "#c5d4e3"
PAPER, RULE = "#10243b", "#3b5369"
REPORT, DECLINE = "#75dce6", "#f6b27d"
canvas = Image.new("RGB", xy(W, H), PAPER)
draw = ImageDraw.Draw(canvas)
CONDITIONS = {"official", "steady", "smooth", "episode", "startup",
              "oscillatory", "hinge", "damage"}


def spending(stops, row):
    # A terminal stop at n pairs costs 2n frames, charged exactly once.
    selected = [r for r in stops if r["scope"] in CONDITIONS and r["arm"] == row["arm"]]
    issued = declined = 0
    for r in selected:
        unit = 2 * int(r["pairs"])
        paid, reports = int(r["attempts"]), int(r["issued"])
        if unit * paid != int(r["frames"]) or not 0 <= reports <= paid:
            raise ValueError("Invalid terminal record")
        issued += reports * unit
        declined += (paid - reports) * unit
    for key in ("attempts", "issued", "wrong"):
        if sum(int(r[key]) for r in selected) != int(row[key]):
            raise ValueError(f"Stopping records disagree on {key}")
    if issued + declined != int(row["frames"]):
        raise ValueError("Reports and refusals do not reconcile with total frames")
    return issued, declined


def y_frame(n):
    return 391 - 224 * n / 600_000


def render(root):
    data = root / "study/science/data/matched"
    rows = {r["arm"]: r for r in records(data / "summary.csv") if r["scope"] == "eight"}
    stops = records(data / "stops.csv")
    methods = ("wait", "quadratic", "projection", "compact")
    names = ("Wait for threshold", "Quadratic", "Power projection", "Compact")
    attempts = int(rows["compact"]["attempts"])
    for method in methods:
        if int(rows[method]["attempts"]) != attempts or int(rows[method]["wrong"]) != 2:
            raise ValueError("Matched attempt or error counts changed")
    # The earlier-refusal statement specifically concerns this pair of methods.
    comparison, = [r for r in records(data / "comparisons.csv")
                   if (r["scope"], r["trial"], r["comparator"]) ==
                   ("eight", "compact", "quadratic")]
    saved = int(comparison["frames_saved"])
    neither = int(comparison["frames_saved_neither"])
    if saved != int(rows["quadratic"]["frames"]) - int(rows["compact"]["frames"]):
        raise ValueError("Paired frame difference disagrees with aggregate totals")
    vs_quad = saved / int(rows["quadratic"]["frames"])
    vs_power = 1 - int(rows["compact"]["frames"]) / int(rows["projection"]["frames"])

    label(33, 39, "Which frames did early stopping save?", 33, INK, True)
    label(34, 79, f"{attempts:,} simulated attempts   ·   Two errors over 30 mrad per method",
          20, MUTED)
    label(34, 121, "Specimen + vacuum frames", 18, MUTED, True)
    for x, name, color in ((396, "Spent on reports", REPORT), (667, "Spent on refusals", DECLINE)):
        box(x, 114, x + 16, 129, color)
        label(x + 26, 121, name, 18, color, True)

    for tick in (0, 200_000, 400_000, 600_000):
        y = y_frame(tick)
        line(103, y, 927, y, RULE if tick else MUTED, 1)
        label(88, y, f"{tick//1000}k" if tick else "0", 18, MUTED, False, "rm")

    for i, (method, name) in enumerate(zip(methods, names)):
        row = rows[method]
        report, decline = spending(stops, row)
        base, boundary, top = map(y_frame, (0, report, report + decline))
        x = 206 + 206 * i
        for bottom, upper, value, color in ((base, boundary, report, REPORT),
                                             (boundary, top, decline, DECLINE)):
            box(x - 72, upper + .5, x + 72, bottom - .5, color)
            label(x, (bottom + upper) / 2, f"{value:,}", 19, PAPER, True, "mm")
        box(x - 56, top - 31, x + 56, top - 3, PAPER)
        label(x, top - 18, f"{report + decline:,}", 22, INK, True, "mm")
        label(x, 416, name, 18.5, INK, True, "mm")
        label(x, 446, f"{int(row['issued']):,} reports", 19, MUTED, False, "mm")

    line(33, 477, 927, 477, RULE, 1.5)
    label(33, 507, f"Compact saved {vs_quad:.2%} of frames vs quadratic and {vs_power:.2%} vs projection.",
          22, INK, True)
    label(33, 542, f"Of {saved:,} saved vs quadratic, {neither:,} came from attempts both declined.",
          20, DECLINE)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository containing the archived data")
    render(parser.parse_args().root)
    out = HERE / "hero.png"
    canvas.resize((2 * W, 2 * H), Image.Resampling.LANCZOS).save(out, optimize=True)
    print(out)
