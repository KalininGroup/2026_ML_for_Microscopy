"""Read the same paid field at alternative grids while keeping area and location distinct."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from common import PAPER, read_json, require, sha
from measure import REFERENCE, Estimate, key
from scipy.ndimage import zoom

if TYPE_CHECKING:
    from pathlib import Path

CONFIG = read_json(PAPER / "configs/scale-v1.json")
BASE = int(CONFIG["baseline_side"])
FINE = int(CONFIG["challenge_side"])
CELLS = REFERENCE**2
SEEDS = CONFIG["seeds"]
TOLERANCE = float(CONFIG["percent_tolerance"])
Row = dict[str, Any]


@dataclass(frozen=True)
class Surface:
    """Single-field evidence on one grid, with its individual foreground probabilities."""

    probability: np.ndarray
    fitted: np.ndarray

    @classmethod
    def from_outputs(cls, fitted: np.ndarray, side: int) -> Surface:
        """Combine three probability maps using the same rounding as the original ensemble."""
        require(
            fitted.dtype == np.float32
            and fitted.shape == (len(SEEDS), side, side)
            and np.all((fitted >= 0) & (fitted <= 1)),
            "Invalid per-fit probabilities",
        )
        mean = fitted.mean(0, dtype=np.float64).astype(np.float32)
        mean.setflags(write=False)
        fitted.setflags(write=False)
        return cls(mean, fitted)

    def estimate(self, image: np.ndarray) -> Estimate:
        """Supply the 256 predictor's original risk features without resizing any scores."""
        return Estimate.from_outputs(image, self.fitted)

    @property
    def area(self) -> float:
        """Mean foreground probability, including every pixel of the paid field."""
        return float(self.probability.mean(dtype=np.float64))


class MapBank:
    """Look up separately hashed predictions by revealed image bytes and training fold."""

    def __init__(self, path: Path, fold: str) -> None:
        """Validate one fitted ensemble and its coverage declaration."""
        self.path = path
        self.fold = fold
        self.index = read_json(path / "index.json")
        require(
            self.index["fold"] == fold
            and self.index["entries"]
            and (len(self.index["entries"]) == self.index["count"]),
            "Invalid prediction cache",
        )

        self.lookup = lru_cache(maxsize=12)(self._get)

    def get(self, image: np.ndarray, train: int, side: int, tile: int = 0) -> Surface:
        """Resolve only a paid frame under the requested inference geometry."""
        return self.lookup(key(image), train, side, tile)

    def _get(self, digest: str, train: int, side: int, tile: int) -> Surface:
        """Check each file at load time and never share mutable cached arrays."""
        name = map_name(digest, train, side, tile)
        row = self.index["entries"].get(name)
        require(
            row
            and row["image"] == digest
            and (row["train"], row["grid"], row["tile"]) == (train, side, tile)
            and row["fold"] == self.fold
            and sha(self.path / name) == row["sha256"],
            "Missing or corrupt scale prediction",
        )
        return Surface.from_outputs(np.load(self.path / name, allow_pickle=False), side)


def map_name(digest: str, train: int, side: int, tile: int) -> str:
    """Use a geometry-specific name so that whole fields and native tiles cannot alias."""
    require(
        len(digest) == 64
        and all(t in "0123456789abcdef" for t in digest)
        and train in CONFIG["train_sides"]
        and side in CONFIG["test_sides"]
        and (tile == 0 or (side == REFERENCE and tile in CONFIG["tiles"])),
        "Invalid image key or grid",
    )
    return f"{digest}-t{train}-g{side}-tile{tile}.npy"


def routes() -> list[tuple[int, int, int]]:
    """Every short-BSE deployment uses the complete registered field once."""
    return [
        (train, side, 0) for train in CONFIG["train_sides"] for side in CONFIG["test_sides"]
    ] + [(train, REFERENCE, tile) for train in CONFIG["train_sides"] for tile in CONFIG["tiles"]]


def restore(grid: np.ndarray, side: int = REFERENCE) -> np.ndarray:
    """Give each cell its complete native support without smoothing any hard boundaries."""
    require(
        grid.ndim == 2
        and grid.shape[0] == grid.shape[1] > 0
        and grid.dtype == bool
        and side >= grid.shape[0]
        and side % grid.shape[0] == 0,
        "Expected a square Boolean grid with integral expansion",
    )
    span = side // grid.shape[0]
    return grid if span == 1 else grid.repeat(span, 0).repeat(span, 1)


def hard(p: np.ndarray, second: np.ndarray | None = None) -> np.ndarray:
    """Keep the original fixed 0.5 rule with optional equal-weight short-detector fusion."""
    if second is not None:
        require(p.shape == second.shape, "Mismatched sensor grids")
        p = np.mean([p, second], axis=0, dtype=np.float64)
    return restore(p >= 0.5)


def interpolate(probability: np.ndarray, side: int = REFERENCE) -> np.ndarray:
    """Linearly interpolate cell-centred probabilities, extending the nearest boundary."""
    require(
        probability.ndim == 2
        and probability.shape[0] == probability.shape[1] > 0
        and side >= probability.shape[0]
        and side % probability.shape[0] == 0,
        "Grid mismatch",
    )
    return zoom(
        probability.astype(np.float64),
        side // probability.shape[0],
        order=1,
        mode="nearest",
        grid_mode=True,
        prefilter=False,
    )


def area_mask(scores: np.ndarray, fraction: float) -> np.ndarray:
    """Maximise the summed foreground scores at the nearest representable pixel count.

    Args:
        scores: Square probability map defining spatial rank.
        fraction: A fraction in [0,1] from a paid image, independent of the reference.

    Returns:
        The mask at the score-map resolution. Count ties round upwards. Score ties
        at the selection boundary use row-major order.

    Raises:
        ValueError: If the input is empty, nonfinite or outside the unit interval.
    """
    require(
        0 <= fraction <= 1
        and scores.ndim == 2
        and scores.shape[0] == scores.shape[1] > 0
        and np.all((scores >= 0) & (scores <= 1)),
        "Invalid ranking",
    )
    k = math.floor(fraction * scores.size + 0.5)
    if k in (0, scores.size):
        return np.full(scores.shape, k > 0, dtype=bool)
    flat = scores.ravel()
    cutoff = np.partition(flat, flat.size - k)[flat.size - k]
    chosen = flat > cutoff
    residual = k - int(chosen.sum())
    chosen[np.flatnonzero(flat == cutoff)[:residual]] = True
    require(int(chosen.sum()) == k, "Wrong count")
    return chosen.reshape(scores.shape)


def difference(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Separate the net fraction shift from changes that cancel in the pixel count."""
    require(
        first.dtype == second.dtype == bool and first.shape == second.shape and first.size > 0,
        "Incompatible masks",
    )
    added = int(np.count_nonzero(second & ~first))
    removed = int(np.count_nonzero(first & ~second))
    unit = 100.0 / first.size
    return {
        "enter_pp": unit * added,
        "leave_pp": unit * removed,
        "net": unit * abs(added - removed),
        "changed": unit * (added + removed),
        "cancelled_pp": unit * 2 * min(added, removed),
    }


def order(records: list[Row], cue: str, count: int) -> tuple[set[str], bool]:
    """Make a stable batch allocation and expose a tie at the price cutoff."""
    require(
        cue in CONFIG["ranking"]
        and 0 <= count <= len(records)
        and len({r["roi"] for r in records}) == len(records)
        and all(math.isfinite(r[cue]) and r[cue] >= 0 for r in records),
        "Invalid ranking panel",
    )
    ordered = sorted(records, key=lambda r: (-r[cue], r["roi"]))
    tied = 0 < count < len(ordered) and ordered[count - 1][cue] == ordered[count][cue]
    return {r["roi"] for r in ordered[:count]}, tied


def digest_mask(mask: np.ndarray) -> str:
    """Bind the final mask to its fixed native support."""
    require(mask.shape == (REFERENCE, REFERENCE) and mask.dtype == bool, "Bad issued mask")
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
