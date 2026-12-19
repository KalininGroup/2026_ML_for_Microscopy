"""Numerical excerpts from Study 12B slip10.py. See sources.json."""

from dataclasses import dataclass
import numpy as np
from .slope import Rate

@dataclass(frozen=True)
class Gradient:
    value: float
    variance: float
    weights: np.ndarray

@dataclass(frozen=True)
class Reading(Rate):
    gradient: Gradient | None
