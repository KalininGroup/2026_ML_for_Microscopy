"""raw image -> AtomDuo (two Restormers) -> official atom finder (unmodified) -> evidence check on the raw image -> confidence."""
import warnings
from dataclasses import dataclass

import numpy as np
from atoms_challenge.baseline import predict as official_finder

from . import confidence
from .evidence import at, evidence_map
from .network import denoise


@dataclass
class Prediction:
    xy: np.ndarray              # (N, 2) positions in pixels, (column, row)
    confidence: np.ndarray      # (N,) per atom
    image_confidence: float     # one per image
    green: np.ndarray           # (N,) bool: False = red, the raw image gives it little support
    z: np.ndarray               # (N,) raw-image evidence, in noise standard deviations
    cleaned: np.ndarray         # enhanced image
    checkable: bool             # False: no measurable noise in the raw background, every atom is red by default


def predict(image):
    image = np.asarray(image, float)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Expected a finite 2D image")
    cleaned = denoise(image)
    found = official_finder(cleaned)            # default settings, same finder as the baselines
    evidence, checkable = evidence_map(image)
    n = len(found["xy"])
    try:
        scores = confidence.CONFIDENCE(confidence.Context(
            image, cleaned, found["xy"], found["confidence"], found["image_confidence"], evidence, denoise))
        if not (len(scores.atom) == len(scores.green) == n and np.isfinite([*scores.atom, scores.image]).all()):
            raise ValueError("the confidence must give one finite value per atom")
    except Exception as e:                      # never lose an image: keep its atoms, trust none of them
        warnings.warn(f"CONFIDENCE FAILED, all atoms marked red: {e!r}", RuntimeWarning, stacklevel=2)
        scores = confidence.Scores(np.zeros(n), 0.0, np.zeros(n, bool))
    return Prediction(found["xy"], scores.atom, float(scores.image), np.asarray(scores.green, bool),
                      at(evidence, found["xy"]), cleaned, checkable)
