"""Draw the held-out calibration replay from three archived CSVs.

From the package root, run: python3 -B calibration/figure.py
For a separate copy, use --study DIRECTORY containing targets.csv, paired.csv
and table.csv. The default output is figure.png beside this script.

The plotting environment used Python 3.14.0, Pillow 12.1.1 and Matplotlib
3.10.8 (bundled DejaVu fonts only). No instrument or network access.

Recorded AFM curves: Schaude and Hausotte, doi:10.5281/zenodo.7318734,
CC BY. This figure visualizes archived fitted offsets, forecasts and errors.
The plotted tolerance is illustrative. The time axis is observation order.
The scheduling illustration follows the independent trace14b audit.
"""
from math import isclose
from statistics import fmean, median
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


W, H = 1120, 904
PAPER, INK, MUTED = "#fffcf5", "#163a39", "#455f5c"
TEAL, ORANGE = "#006e63", "#bc5019"
FAINT, MINT, GRID = "#f1f0e7", "#ddf0e9", "#dadfd7"
canvas = Image.new("RGB", xy(W, H), PAPER)
draw = ImageDraw.Draw(canvas)
METHODS = ("last", "prefix_setup", "prefix_running")
TOLERANCE_NM = 0.5
HELD = range(11, 51)


def checked_equal(value, expected, description):
    if not isclose(value, expected, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"{description}: {value} != {expected}")


def read_replay(path):
    """Reconcile scores and information available at each archived stop."""
    targets = records(path / "targets.csv")
    if ([int(row["i"]) for row in targets] != list(range(1, 51))
            or [row["split"] for row in targets] != ["setup"]*10 + ["test"]*40):
        raise ValueError("Expected 10 setup curves followed by 40 consecutive test curves")
    early = {int(t["i"]): float(t["high_nm"]) for t in targets}
    later = {int(t["i"]): float(t["central_nm"]) for t in targets}
    fixed_gap = median(later[i] - early[i] for i in range(1, 11))
    summary = {r["method"]: r for r in records(path / "table.csv")}
    pairs = records(path / "paired.csv")
    predictions, errors = {}, {}
    for key in METHODS:
        rows = [r for r in pairs if r["method"] == key]
        if [int(r["file"]) for r in rows] != list(HELD):
            raise ValueError(f"Assessment order differs for {key}")
        predictions[key], errors[key] = {}, {}
        for row in rows:
            i = int(row["file"])
            if row["valid"] != "1" or row["fallback"] != "0":
                raise ValueError("The audited replay used valid records without fallback")
            if key == "last":
                expected = later[i - 1]
            elif key == "prefix_setup":
                expected = early[i] + fixed_gap
            else:
                # Only previously completed curves contribute a transfer distance.
                expected = early[i] + median(later[j] - early[j] for j in range(1, i))
            value, loss = float(row["forecast_nm"]), float(row["loss_nm"])
            checked_equal(float(row["target_nm"]), later[i], "Local target")
            checked_equal(value, expected, "Archived forecast")
            checked_equal(loss, abs(value - later[i]), "Absolute error")
            predictions[key][i], errors[key][i] = value, loss
        stats = summary[key]
        checked_equal(int(stats["current_points"]), 0 if key == "last" else 450, "Points")
        checked_equal(int(stats["available"]), len(HELD), "Available targets")
        checked_equal(float(stats["MAE_nm"]), fmean(errors[key].values()), "Mean error")
        within = sum(v <= TOLERANCE_NM for v in errors[key].values())
        checked_equal(int(stats["within_half_nm"]), within, "Count within tolerance")
    for budget, winner in ((0, "last"), (450, "prefix_running")):
        options = [m for m in summary if int(summary[m]["current_points"]) == budget]
        if min(options, key=lambda m: float(summary[m]["MAE_nm"])) != winner:
            raise ValueError("Expected comparator does not minimize the archived mean error")
    return later, predictions, errors, summary, fixed_gap


def dot(x, y, radius, color, stroke=None):
    draw.ellipse([xy(x - radius, y - radius), xy(x + radius, y + radius)],
                 fill=color, outline=stroke, width=round(1.6*S))


def path(series, color, stroke, dashed=False):
    for (x1, y1), (x2, y2) in zip(series, series[1:]):
        if not dashed:
            line(x1, y1, x2, y2, color, stroke)
            continue
        # Equal dash length in drawing units, even on steep segments.
        parts = max(1, round(((x2-x1)**2 + (y2-y1)**2)**0.5 / 12))
        for j in range(parts):
            a, b = j / parts, (j + .60) / parts
            line(x1 + a*(x2-x1), y1 + a*(y2-y1),
                 x1 + b*(x2-x1), y1 + b*(y2-y1), color, stroke)


def timeline(gap):
    label(34, 39, "How an early AFM reading changes the forecast", 35, INK, True)
    label(35, 82, "One instrument and session   ·   10 setup curves   ·   40 consecutive test approaches",
          21, MUTED)
    cut = 34 + (W - 68) * 450 / 1101
    box(34, 111, cut, 186, MINT)
    box(cut, 111, W - 34, 186, FAINT)
    line(cut, 111, cut, 186, TEAL, 3)
    label(50, 132, "Predict after 450 points", 21, TEAL, True)
    label(50, 163, f"12,000-count position + {gap:.2f} nm", 19.5, INK)
    label(cut + 20, 132, "Score on points 451–1,101 of the same curve", 21, INK, True)
    label(cut + 20, 163, "The target is the fitted position at 3,600 counts.", 19.5, MUTED)


def trace(later, predictions, errors):
    x = lambda i: 74 + (i - 11) * (1006 / 39)
    y = lambda nm: 330 - 19 * nm
    label(34, 219, "Position offset (nm)", 21, INK, True)
    path([(293, 219), (336, 219)], ORANGE, 3, True)
    label(349, 219, "Previous offset", 19.5, ORANGE, True)
    dot(565, 219, 6, TEAL)
    label(583, 219, "Check + setup median", 19.5, TEAL, True)
    line(864, 219, 898, 219, INK, 3)
    label(910, 219, "Later target", 19.5, INK, True)

    # Highlight only the largest carry-forward error. All 40 rows are visible.
    big = max(HELD, key=errors["last"].get)
    box(x(big) - 10, y(4), x(big) + 10, y(-10), "#feeedc")
    for t in (4, 2, 0, -2, -4, -6, -8, -10):
        line(x(11), y(t), x(50), y(t), GRID if t else "#9baea8", 1.5 if t == 0 else 1)
        label(60, y(t), str(t).replace("-", "−"), 18, MUTED, anchor="rm")
    for i in (11, 15, 20, 25, big, 35, 40, 45, 50):
        line(x(i), y(-10), x(i), y(-10) + 5, MUTED)
        label(x(i), 541, str(i), 18, ORANGE if i == big else MUTED, i == big, "mm")
    label(577, 566, "Approach number in recording order", 18.5, MUTED, anchor="mm")

    path([(x(i), y(predictions["last"][i])) for i in HELD], ORANGE, 2.8, True)
    path([(x(i), y(later[i])) for i in HELD], INK, 2.6)
    for i in HELD:
        dot(x(i), y(predictions["last"][i]), 3.2, ORANGE)
        dot(x(i), y(predictions["prefix_setup"][i]), 5.5, TEAL, PAPER)

    # The annotation compares absolute errors. It is not a mean or a typical case.
    old = errors["last"][big]
    new = errors["prefix_setup"][big]
    box(83, 433, 529, 501, PAPER)
    label(94, 452, f"Approach {big}  ·  Largest prior error", 20, INK, True)
    label(94, 483, f"{old:.2f} nm", 21, ORANGE, True)
    label(201, 483, "→", 22, MUTED)
    label(242, 483, f"{new:.2f} nm after the check", 21, TEAL, True)
    line(503, 453, x(big) - 9, y(predictions["prefix_setup"][big]) + 6, MUTED, 1.5)


def scores(errors, summary, gap):
    line(34, 586, 1086, 586, "#bacac1", 1.5)
    label(34, 610, "Forecast", 18.5, MUTED, True)
    label(375, 610, "New points", 18, MUTED, True, "mm")
    label(624, 610, "Mean abs. error", 18, MUTED, True, "rm")
    label(661, 610, "Within 0.5 nm", 18, MUTED, True)
    box(831, 604, 844, 617, TEAL)
    label(852, 610, "yes", 17, TEAL)
    draw.rectangle([xy(912, 604), xy(925, 617)], outline=ORANGE, width=round(2*S))
    label(934, 610, "no", 17, ORANGE)
    label(1085, 610, "Count", 18, MUTED, True, "rm")
    names = ("Previous offset", "Check + setup median", "Check + running median")
    for n, (key, name) in enumerate(zip(METHODS, names)):
        row = summary[key]
        center = 649 + n * 39
        color = (ORANGE, TEAL, INK)[n]
        label(34, center, name, 20, color, True)
        label(375, center, row["current_points"], 20, INK, False, "mm")
        label(624, center, f"{float(row['MAE_nm']):.3f} nm", 21, color, True, "rm")
        for j, i in enumerate(HELD):
            xpos = 662 + 8.05 * j + 3.1 * (j // 5)
            hit = errors[key][i] <= TOLERANCE_NM
            draw.rectangle([xy(xpos, center - 7), xy(xpos + 5.7, center + 7)],
                           fill=TEAL if hit else None, outline=TEAL if hit else ORANGE,
                           width=round(1.4*S))
        label(1085, center, f"{row['within_half_nm']}/{len(HELD)}", 20, color, True, "rm")
    line(34, 753, 1086, 753, "#bacac1", 1.5)
    wins = sum(errors["prefix_setup"][i] < errors["last"][i] for i in HELD)
    label(34, 781, f"The check with the setup median reduced error on {wins} of 40 curves vs the last offset.",
          21, INK, True)
    label(34, 813, f"Updating the {gap:.2f} nm setup median after each curve gave slightly lower mean error at equal cost.",
          18.7, MUTED)
    label(34, 840, "The 0.5 nm tolerance is illustrative. This replay cannot establish a cause or hardware savings.",
          18.7, MUTED)
    label(34, 875, "Data adapted from Schaude and Hausotte   ·   CC BY   ·   doi:10.5281/zenodo.7318734",
          18, MUTED)


if __name__ == "__main__":
    parser = ArgumentParser(description="Render the recorded AFM calibration comparison.")
    parser.add_argument("--study", type=Path, default=HERE / "protocol" / "study")
    parser.add_argument("--out", type=Path, default=HERE / "figure.png")
    args = parser.parse_args()
    target, predictions, errors, summary, gap = read_replay(args.study)
    timeline(gap)
    trace(target, predictions, errors)
    scores(errors, summary, gap)
    canvas.resize((2*W, 2*H), Image.Resampling.LANCZOS).save(args.out, optimize=True)
    print(args.out)
