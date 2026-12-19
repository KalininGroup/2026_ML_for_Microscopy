"""Public contract for offline reconstruction adapters. All values in original units."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASKS = ("scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff")


@dataclass(frozen=True)
class Input:
    """Only inference data. True in mask means missing (image is NaN there)."""

    image: np.ndarray
    mask: np.ndarray
    dataset: str
    mask_kind: str
    config: dict
    seed: int


@dataclass
class Prediction:
    """2D mean, optional raw sigma and/or (K,H,W) draws, JSON metadata.

    Supply the sample mean when returning samples. Without std_raw the runner
    estimates sigma with ddof=1. The runner restores all visible measurements.
    """

    mean: np.ndarray
    std_raw: np.ndarray | None = None
    samples: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)


class Reconstructor(Protocol):
    def __call__(self, x: Input) -> Prediction: ...


@dataclass(frozen=True)
class TrainingExample:
    """Only for fit. The 2D target is NaN everywhere except on holdout."""

    x: Input
    target: np.ndarray
    holdout: np.ndarray


class Trainer(Protocol):
    """Write a single checkpoint. Re-iterate examples for additional epochs."""

    def __call__(
        self,
        examples: Iterable[TrainingExample],
        config: dict,
        seed: int,
        destination: Path,
    ) -> None: ...


@dataclass(frozen=True)
class Case:
    """Evaluator only. truth contains NaNs at original gaps. fold is zero-based."""

    case_id: str
    dataset: str
    image_id: str
    group_id: str
    fold: int
    mask_kind: str
    replicate: int
    seed: int
    truth: np.ndarray
    holdout: np.ndarray
