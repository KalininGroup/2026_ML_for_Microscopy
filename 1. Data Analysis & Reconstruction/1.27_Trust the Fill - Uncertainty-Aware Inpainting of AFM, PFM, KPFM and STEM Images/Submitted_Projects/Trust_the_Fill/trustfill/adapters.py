"""Model boundary. Neither original missingness nor target arrays enter inference."""

import copy
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module

import numpy as np

from .api import Case, Input, Prediction, TrainingExample


def resolve(spec: str):
    module, name = spec.split(":")
    return getattr(import_module(module), name)


def make_input(case: Case, config: dict, seed: int) -> Input:
    mask = np.isnan(case.truth) | case.holdout
    image = np.where(mask, np.nan, case.truth)
    image.flags.writeable = mask.flags.writeable = False
    # Fresh arrays: even views of the model input cannot expose hidden values.
    key = f"{seed}/{case.seed}/{case.case_id}".encode()
    derived = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
    return Input(
        image, mask, case.dataset, case.mask_kind, copy.deepcopy(config), derived
    )


@dataclass
class Examples:
    cases: list[Case]
    config: dict
    seed: int

    def __iter__(self) -> Iterator[TrainingExample]:
        for case in self.cases:
            target = np.where(case.holdout, case.truth, np.nan)
            yield TrainingExample(
                make_input(case, self.config, self.seed), target, case.holdout.copy()
            )


def checked_array(values, x: Input, name: str, *, sigma=False, samples=False):
    arr = np.array(values, dtype=np.float32, copy=True)
    if samples:
        if arr.ndim != 3 or len(arr) < 2 or arr.shape[1:] != x.image.shape:
            raise ValueError(f"{name}: expected (K,H,W) with K >= 2")
    elif arr.shape != x.image.shape:
        raise ValueError(f"{name}: expected {x.image.shape}, got {arr.shape}")
    missing = arr[..., x.mask]
    if not np.isfinite(missing).all() or (
        sigma and ((missing < 0).any() or (name == "std" and (missing == 0).any()))
    ):
        raise ValueError(
            f"{name}: nonfinite value or nonpositive sigma after float32 cast"
        )
    arr[..., ~x.mask] = 0 if sigma else x.image[~x.mask]
    return arr


def checked_prediction(x: Input, p: Prediction) -> Prediction:
    if not isinstance(p, Prediction) or not isinstance(p.metadata, dict):
        raise TypeError("expected Prediction with dict metadata")
    mean = checked_array(p.mean, x, "mean")
    samples, raw = p.samples, p.std_raw
    if samples is not None:
        samples = checked_array(samples, x, "samples", samples=True)
        if raw is None:
            raw = samples.std(axis=0, ddof=1, dtype=np.float64)
    if raw is not None:
        raw = checked_array(raw, x, "std_raw", sigma=True)
    return Prediction(mean, raw, samples, p.metadata)
