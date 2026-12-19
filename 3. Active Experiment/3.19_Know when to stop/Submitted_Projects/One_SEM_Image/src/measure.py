"""Image-only inference records and the lightweight CPU replay backend."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

import numpy as np
from common import read_json, require, sha

if TYPE_CHECKING:
    from pathlib import Path

SIDE = 256
REFERENCE = 1024
N_SEEDS = 3


@dataclass(frozen=True)
class Estimate:
    """Three-model prediction with optional individual hard masks for sensitivity checks."""

    probability: np.ndarray
    members: np.ndarray
    contrast: float

    @classmethod
    def from_outputs(cls, images: np.ndarray, values: np.ndarray) -> Estimate:
        """Summarise three independently fitted networks on the same revealed image."""
        require(
            values.shape == (N_SEEDS, SIDE, SIDE) and values.dtype == np.float32,
            "Expected three probability maps",
        )
        require(bool((values >= 0).all() and (values <= 1).all()), "Invalid probabilities")
        lo, hi = np.percentile(images, [5, 95])
        return cls(
            values.mean(axis=0, dtype=np.float64).astype(np.float32),
            values >= 0.5,
            float(hi - lo) / 255.0,
        )

    @property
    def mask(self) -> np.ndarray:
        """Return the hard ensemble decision on its prediction grid."""
        return self.probability >= 0.5

    @property
    def features(self) -> dict[str, float]:
        """Measure the area, disagreement, entropy, sensitivity and contrast."""
        p = self.probability.astype(np.float64)
        q = np.clip(p, 1e-12, 1 - 1e-12)
        return {
            "fraction": float(self.mask.mean()),
            "soft": float(p.mean()),
            "sd_pp": float(100 * self.members.mean(axis=(1, 2)).std()),
            "entropy": float((-q * np.log2(q) - (1 - q) * np.log2(1 - q)).mean()),
            "contrast": self.contrast,
            "sensitivity_pp": float(((p >= 0.4) & (p < 0.6)).mean() * 100),
        }

    def write(self, path: Path) -> None:
        """Write lossless mean probabilities and bit-packed individual segmentations."""
        np.savez(
            path,
            probability=self.probability,
            bits=np.packbits(self.members),
            contrast=np.float64(self.contrast),
        )

    @classmethod
    def read(cls, path: Path) -> Estimate:
        """Read a prediction without any target or fold data."""
        with np.load(path, allow_pickle=False) as data:
            p = data["probability"]
            require(
                p.shape == (SIDE, SIDE)
                and p.dtype == np.float32
                and bool((p >= 0).all() and (p <= 1).all()),
                "Bad ensemble",
            )
            masks = np.unpackbits(data["bits"]).reshape(N_SEEDS, SIDE, SIDE).astype(bool)
            contrast = float(data["contrast"])
            require(0 <= contrast <= 1, "Bad contrast")
        return cls(p, masks, contrast)


class Predictor(Protocol):
    """The estimator sees the observation and no reference or identifiers."""

    def __call__(self, image: np.ndarray) -> Estimate:
        """Predict from a single greyscale crop."""
        ...


class Cached:
    """Look up one immutable model output only after seeing the image bytes."""

    def __init__(self, root: Path, arm: str, pool: str, fold: str) -> None:
        """Open an input-digest index for exactly one model ensemble."""
        self.path = root / f"{arm}-{pool}-train{fold}"
        index = read_json(self.path / "index.json")
        require(
            index["arm"] == arm
            and index["pool"] == pool
            and index["fold"] == fold
            and index["schema"] == "pixels-v1",
            "Prediction index mismatch",
        )
        self.hashes: dict[str, str] = index["blobs"]

    @lru_cache(maxsize=256)  # noqa: B019 - bounded, process-local cache of immutable predictions
    def _read(self, digest: str) -> Estimate:
        """Check each file digest before exposing it."""
        path = self.path / f"{digest}.npz"
        require(
            digest in self.hashes and sha(path) == self.hashes[digest],
            "Unrecognised observation or damaged prediction",
        )
        result = Estimate.read(path)
        result.members.setflags(write=False)
        result.probability.setflags(write=False)
        return result

    def __call__(self, image: np.ndarray) -> Estimate:
        """Only observations from the locked challenge can use this exact cache."""
        return self._read(key(image))


def key(image: np.ndarray) -> str:
    """Identify a revealed greyscale observation, including its type and dimensions."""
    require(
        image.shape == (REFERENCE, REFERENCE) and image.dtype in (np.uint8, np.float32),
        "Expected a grey 1024 crop",
    )
    h = hashlib.sha256(image.dtype.str.encode())
    h.update(np.ascontiguousarray(image))
    return h.hexdigest()


def expand(mask: np.ndarray) -> np.ndarray:
    """Expand Boolean cells to the scoring grid with no interpolation."""
    require(mask.shape == (SIDE, SIDE) and mask.dtype == np.bool_, "Invalid prediction grid")
    block = REFERENCE // SIDE
    return mask.repeat(block, 0).repeat(block, 1)
