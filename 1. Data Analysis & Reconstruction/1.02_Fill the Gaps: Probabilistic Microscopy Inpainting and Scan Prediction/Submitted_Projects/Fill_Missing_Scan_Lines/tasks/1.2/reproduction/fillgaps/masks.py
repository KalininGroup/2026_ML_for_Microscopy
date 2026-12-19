"""Damage masks drawn with the organizer masking code (kit/starter_kit/scar.py), nothing else.

A mask is identified by (mask id, image file name, base seed).  The seed rule is the one the
organizer CLI uses, so `scar.py <dir> <out> -m <spec> --seed <base>` reproduces every mask here.
Row schedules chosen by a scan policy are not damage masks; they are built in fillgaps.replay and
scored through the same organizer evaluator.
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1] / "kit" / "starter_kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
import scar  # noqa: E402  (organizer code)

# id -> (label used by the organizer CLI for seeding, specs, family)
# Thickness / size are given in pixels (relative=False) where the organizer default would scale a
# 200-row frame down to single-pixel features; everything else uses organizer defaults or recipes.
SUITE = {
    # missing scan rows, several amounts
    "rows10": ("random_rows", [("random_rows", {"fraction": 0.10})], "rows"),
    "rows25": ("random_rows", [("random_rows", {"fraction": 0.25})], "rows"),
    "rows50": ("random_rows", [("random_rows", {"fraction": 0.50})], "rows"),
    "rows75": ("random_rows", [("random_rows", {"fraction": 0.75})], "rows"),
    "under2": ("undersampled_2x", scar.RECIPES["undersampled_2x"], "rows"),
    "under4": ("undersampled_4x", scar.RECIPES["undersampled_4x"], "rows"),
    "under8": ("regular_rows", [("regular_rows", {"interval": 8, "keep_every": True})], "rows"),
    # contiguous bands of missing rows
    "band5": ("lines", [("lines", {"n_lines": 3, "thickness": 5, "orientation": "horizontal", "relative": False})], "band"),
    "band10": ("lines", [("lines", {"n_lines": 3, "thickness": 10, "orientation": "horizontal", "relative": False})], "band"),
    "band20": ("lines", [("lines", {"n_lines": 2, "thickness": 20, "orientation": "horizontal", "relative": False})], "band"),
    "band40": ("lines", [("lines", {"n_lines": 1, "thickness": 40, "orientation": "horizontal", "relative": False})], "band"),
    "aborted": ("aborted_scan", scar.RECIPES["aborted_scan"], "band"),
    "afm": ("afm_scan", scar.RECIPES["afm_scan"], "band"),
    # damaged patches
    "lakes3": ("lakes", [("lakes", {"n_lakes": 3})], "patch"),
    "torn": ("torn", scar.RECIPES["torn"], "patch"),
    "dust": ("detector_dust", scar.RECIPES["detector_dust"], "patch"),
    "blobs": ("blobs", [("blobs", {"n_blobs": 12, "size_range": (6, 20), "relative": False})], "patch"),
    "runs": ("pixel_dropouts", scar.RECIPES["pixel_dropouts"], "patch"),
}
FAMILY = {k: v[2] for k, v in SUITE.items()}


def cli_seed(stem, label, base=0, variant=0):
    """Seed rule of the organizer CLI (scar.py main)."""
    return (base * 1_000_003 + zlib.crc32(f"{stem}|{label}|{variant}".encode())) % (2 ** 32)


def make(mask_id, name, shape, base=0):
    """Organizer mask for image file `name` (True = damaged)."""
    label, specs, _ = SUITE[mask_id]
    rng = np.random.default_rng(cli_seed(Path(name).stem, label, base))
    return scar.make_mask(tuple(shape[:2]), specs, seed=int(rng.integers(2 ** 32)))


def rows_mask(shape, measured_rows):
    """Mask of a row schedule: every row not in `measured_rows` is missing."""
    m = np.ones(tuple(shape[:2]), bool)
    m[np.asarray(sorted(measured_rows), int)] = False
    return m


def apply(img, mask):
    """Observed image with NaN at damaged pixels (organizer apply_scar with fill='nan')."""
    return scar.apply_scar(img, mask, fill="nan").astype(np.float64)
