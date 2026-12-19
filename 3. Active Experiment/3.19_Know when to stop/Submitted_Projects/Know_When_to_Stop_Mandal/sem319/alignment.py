"""Check registration on the two BSE exposures independently of estimation.

The nine landmark tests never move a crop or change the score.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

from .dataset import LONG, QUICK, fields, locations, scan_id
from .files import REFERENCE, check, new_folder, rows, write_csv
from .rebuild import frames, view_crops

SITES = (160, 512, 864)  # centre of a 256-square, with ±24-pixel search halo
MARGIN = 24
RADIUS = 128
MINIMUM = 0.13
SEPARATION = 0.025
TOLERANCE = 5


def gradients(frame):
    a = ndimage.gaussian_filter(np.asarray(frame, np.float32), 1.5)
    y, x = np.gradient(a)
    mag = np.hypot(x, y)
    # Truncate isolated outliers without reversing the contrast of a phase boundary.
    cutoff = max(float(np.quantile(mag, 0.99)), 1e-6)
    weight = cutoff / np.maximum(mag, cutoff)
    return np.stack((x * weight, y * weight, np.minimum(mag, cutoff)))


def sums(image, width):
    s = (
        np.pad(image, ((0, 0), (1, 0), (1, 0)))
        .cumsum(1, dtype=float)
        .cumsum(2, dtype=float)
    )
    return (
        s[:, width:, width:]
        - s[:, :-width, width:]
        - s[:, width:, :-width]
        + s[:, :-width, :-width]
    )


def align(a, b, y, x):
    """Find the strongest displaced gradient match and its nearest competing score."""
    i = RADIUS
    j = RADIUS + MARGIN
    left = a[:, y - i : y + i, x - i : x + i].astype(float)
    right = b[:, y - j : y + j, x - j : x + j].astype(float)
    left -= left.mean(axis=(1, 2), keepdims=True)
    power = np.sum(left**2, axis=(1, 2))
    other = np.maximum(
        0, sums(right**2, 2 * i) - sums(right, 2 * i) ** 2 / (2 * i) ** 2
    )
    corr = signal.fftconvolve(right, left[:, ::-1, ::-1], mode="valid", axes=(1, 2))
    signed = (corr[0] + corr[1]) / np.sqrt(
        np.maximum(1e-16, (other[0] + other[1]) * (power[0] + power[1]))
    )
    unsigned = corr[2] / np.sqrt(np.maximum(1e-16, other[2] * power[2]))
    values = np.maximum(np.abs(signed), unsigned)
    row, col = np.unravel_index(values.argmax(), values.shape)
    yi, xi = np.indices(values.shape)
    rival = float(values[np.maximum(abs(yi - row), abs(xi - col)) > 5].max())
    score = float(values[row, col])
    dx, dy = int(col) - MARGIN, int(row) - MARGIN
    unique = score >= MINIMUM and score - rival >= SEPARATION
    return {
        "cx": x,
        "cy": y,
        "dx": dx,
        "dy": dy,
        "score": round(score, 6),
        "margin": round(score - rival, 6),
        "signed": round(float(signed[row, col]), 6),
        "edge": round(float(unsigned[row, col]), 6),
        "status": "weak"
        if not unique
        else "offset"
        if max(abs(dx), abs(dy)) > TOLERANCE
        else "pass",
    }


def grid(a, b):
    return [align(a, b, y, x) for y, x in product(SITES, repeat=2)]


def run(raw, output):
    output = new_folder(output)
    records = []
    for region in fields():
        site = next(p for p in locations(region) if p["panel"] == "centre")
        images = view_crops(frames(raw, region), site)
        for match in grid(gradients(images[LONG]), gradients(images[QUICK])):
            records.append({"scan": scan_id(region), **match})
    write_csv(output / "alignment.csv", records)
    expected = {
        (int(r["scan"]), int(r["cx"]), int(r["cy"])): r
        for r in rows(REFERENCE / "alignment.csv")
    }
    for r in records:
        saved = expected.pop((r["scan"], r["cx"], r["cy"]))
        check(
            all(str(r[k]) == saved[k] for k in ("dx", "dy", "status")),
            "Registration differs",
        )
    check(not expected, "Missing landmarks")
    failed = sorted({r["scan"] for r in records if r["status"] != "pass"})
    print(
        f"Matched {len(records)} landmarks. Fields with unresolved registration", failed
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw", type=Path, required=True, help="Starter data/raw folder"
    )
    parser.add_argument("--output", type=Path, required=True, help="New results folder")
    args = parser.parse_args()
    run(args.raw, args.output)
