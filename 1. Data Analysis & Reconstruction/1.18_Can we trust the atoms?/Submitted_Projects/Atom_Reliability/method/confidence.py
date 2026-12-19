"""Confidence, behind a small interface so that it can be replaced without touching anything else.

To plug in another one: write a callable  Context -> Scores  and assign it to CONFIDENCE (last line).
Rules it must respect: one value per atom, in the order of ctx.xy; never drop an atom; larger = more reliable.
"""
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .signals import signals
from .trees import Trees


@dataclass
class Context:
    raw: np.ndarray             # original image
    cleaned: np.ndarray         # network output
    xy: np.ndarray              # (N, 2) atoms from the official finder, (column, row)
    official: np.ndarray        # (N,) confidence of the official finder
    official_image: float       # image confidence of the official finder
    evidence: np.ndarray        # z map measured on the raw image
    denoise: Callable           # the network, for confidences that need to run it again


@dataclass
class Scores:
    atom: np.ndarray            # (N,) in [0, 1]
    image: float                # finite
    green: np.ndarray           # (N,) bool: True = green, False = red (inspect it)


class LearnedConfidence:
    """p = how likely the atom is real, learned from 20 signals on synthetic scenes with known positions.

    On real images it is too optimistic: there, use it to rank atoms, not as a probability.
    Green needs both: p >= 0.9 and support in the raw image (z >= 1).
    """

    name = "learned-v3"
    p_green, z_green = 0.9, 1.0

    def __init__(self, path=Path(__file__).resolve().parent.parent / "weights" / "confidence.npz"):
        self.path, self.model = path, None

    def __call__(self, ctx):
        if len(ctx.xy) < 3:                                 # too few atoms to judge, as in training
            return Scores(np.zeros(len(ctx.xy)), 0.0, np.zeros(len(ctx.xy), bool))
        self.model = self.model or Trees(self.path)
        rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(ctx.raw).tobytes()))   # same image, same answer
        s = signals(ctx, rng)
        p = self.model.probability(np.column_stack([s[c] for c in self.model.columns]))
        return Scores(p, float(p.mean()), (p >= self.p_green) & (s["z"] >= self.z_green))


CONFIDENCE = LearnedConfidence()
