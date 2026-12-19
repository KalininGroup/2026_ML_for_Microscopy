"""Post-scan bounded residual below the eroded AFM envelope."""

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter, uniform_filter
from scipy.special import expit
from .shape_fit import Detector as Physical

ROOT = Path(__file__).resolve().parents[1] / "relief"


def features(surface, radius, pitch, indices=None):
    if (
        surface.shape != (1024, 1024)
        or radius.shape != (1024,)
        or pitch not in (1, 5)
        or not np.isfinite(surface).all()
        or not np.isfinite(radius).all()
        or radius.min() <= 0
    ):
        raise ValueError("Invalid AFM input")

    def take(a):
        return a.ravel() if indices is None else a.ravel()[indices]

    z = take(surface)
    cols = [
        np.full_like(z, pitch),
        take(np.broadcast_to(radius[:, None], surface.shape)),
    ]
    for size in (3, 9, 25, 65):
        lo = take(minimum_filter(surface, size))
        hi = take(maximum_filter(surface, size))
        mean = uniform_filter(surface, size)
        sd = np.sqrt(np.maximum(0, uniform_filter(surface**2, size) - mean**2))
        cols.extend((z - lo, hi - z, z - take(mean), take(sd)))
    depth = np.minimum(20, np.maximum(0, z - lo))
    return np.arcsinh(np.column_stack(cols)).astype("f"), depth


@lru_cache
def weights():
    with np.load(ROOT / "net.npz") as data:
        return dict(data)


def correction(x, depth, w):
    out = np.empty_like(depth)
    for start in range(0, len(x), 32768):
        sl = slice(start, start + 32768)
        h = (x[sl] - w["mean"]) / w["scale"]
        for k in ("0", "2", "4"):
            h = h @ w[k + ".weight"].T + w[k + ".bias"]
            if k != "4":
                h = np.maximum(h, 0)
        out[sl] = depth[sl] * expit(h[:, 0])
    if not np.isfinite(out).all():
        raise ValueError("Invalid correction")
    return out


def residual(surface, radius, pitch):
    x, depth = features(surface, radius, pitch)
    return correction(x, depth, weights()).reshape(surface.shape)


class Detector(Physical):
    def finalize(self):
        result = super().finalize()
        s = result["surface"]
        result["surface"] = s - residual(
            s, result["tip_radius_per_line"], self.network.pitch
        )
        return result
