"""Use the prespecified first training seed with the longer schedule."""

from functools import lru_cache
import numpy as np
from .relief import correction, features
from .shape_fit import Detector as Physical
from pathlib import Path


@lru_cache
def fitted():
    path = Path(__file__).resolve().parents[1] / "duration" / "long-2000-331.npz"
    with np.load(path) as a:
        return dict(a)


class Detector(Physical):
    def finalize(self):
        result = super().finalize()
        s = result["surface"]
        x, d = features(s, result["tip_radius_per_line"], self.network.pitch)
        result["surface"] = s - correction(x, d, fitted()).reshape(s.shape)
        return result
