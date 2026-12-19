"""Exact detector decisions at each integer percentage of SE and their cross-fitted costs."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from typing import Any

import numpy as np
from common import PAPER, require, samples
from scale_map import CELLS

BANK = PAPER / "runs/scale-weights-v1"
SIDE = 512
ANCHORS = (0, 50, 100)
DESIGNS = ("global", "voltage", "setting")
Row = dict[str, Any]


def encode(bse: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Compress 101 nested decisions per cell, allowing opposite directions across cells.

    A positive c gives the number of initial foreground decisions, including
    constant 101. A negative c marks the first foreground at -c. Zero is
    constant background. For each disputed cell binary search finds the first
    departure from the BSE decision without dividing near the cutoff.
    """
    require(
        bse.dtype == se.dtype == np.float32
        and bse.ndim == 2
        and bse.size > 0
        and bse.shape == se.shape
        and all(np.all((x >= 0) & (x <= 1)) for x in (bse, se)),
        "Expected two equal maps of foreground probability",
    )
    first = bse >= 0.5
    varies = first != (se >= 0.5)
    b, s = (x[varies].astype(np.float64) for x in (bse, se))
    initial = first[varies]
    lo = np.zeros(len(b), dtype=np.int16)
    hi = np.full_like(lo, 100)
    for _ in range(7):
        mid = (lo + hi) // 2
        retains = (((100 - mid) * b + mid * s) >= 50) == initial
        lo = np.where(retains, mid, lo)
        hi = np.where(retains, hi, mid)
    require(np.all(hi == lo + 1), "Unresolved transition")
    codes = np.where(first, 101, 0).astype(np.int8)
    codes[varies] = np.where(initial, hi, -hi)
    return codes


def decision(code: np.ndarray, weight: int) -> np.ndarray:
    """Return one mask for an integer percentage weight on SE."""
    require(isinstance(weight, int) and 0 <= weight <= 100, "Weight outside grid")
    return (code > weight) | ((code < 0) & (-code <= weight))


def counts(code: np.ndarray) -> np.ndarray:
    """Return foreground counts at all weights, without assuming monotone area."""
    require(
        code.dtype == np.int8 and code.size > 0 and code.min() >= -100 and code.max() <= 101,
        "Invalid detector code",
    )
    bins = np.bincount(code.ravel().astype(np.int16) + 100, minlength=202)
    loss = bins[101:201]
    gain = bins[99::-1]
    return np.r_[bins[101:].sum(), bins[101:].sum() + (gain - loss).cumsum()]


def field_weights(rows: list[Row]) -> list[Fraction]:
    """Weight training specimens, fields within specimen and records within field equally."""
    keys = [(r["specimen"], r["roi"]) for r in rows]
    cases = Counter(keys)
    fields = Counter(s for s, _ in cases)
    return [Fraction(1, len(fields) * fields[s] * cases[s, r]) for s, r in keys]


def donors(fold: str, pool: list[Row], mode: str, sem: str, voltage: int) -> tuple[str, list[Row]]:
    """Fall back one stratum at a time until both training specimens contribute."""
    allowed = samples(fold)
    require(
        len(allowed) == 2
        and mode in DESIGNS
        and all(
            r["specimen"] in allowed
            and samples(r["train"]) == allowed - {r["specimen"]}
            and r["fold"] == fold
            for r in pool
        ),
        "Contaminated or unknown calibration pool",
    )
    for level in reversed(DESIGNS[: DESIGNS.index(mode) + 1]):
        group = [
            r
            for r in pool
            if level == "global"
            or (int(r["voltage"]) == voltage and (level == "voltage" or r["sem"] == sem))
        ]
        if {r["specimen"] for r in group} == allowed:
            return level, group
    raise ValueError("Both training specimens required")


def choose(rows: list[Row], options: tuple[int, ...]) -> tuple[int, Fraction, Fraction]:
    """Minimise miss rate, absolute error, distance from equality and then SE weight."""
    require(rows and options and all(0 <= i <= 100 for i in options), "Missing or invalid weights")
    weights = field_weights(rows)

    def score(k: int) -> tuple[Fraction, Fraction, int, int]:
        """Rank a weight by weighted misses, then by absolute area error."""
        err = [abs(int(r["counts"][k]) - int(r["truth"])) for r in rows]
        return (
            sum((w for w, e in zip(weights, err, strict=True) if e * 20 > CELLS), Fraction(0)),
            sum((w * e for w, e in zip(weights, err, strict=True)), Fraction(0)) * 100 / CELLS,
            abs(k - 50),
            k,
        )

    misses, loss, _, k = min(map(score, options))
    return k, misses, loss
