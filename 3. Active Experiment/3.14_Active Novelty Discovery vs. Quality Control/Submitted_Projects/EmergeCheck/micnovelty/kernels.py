"""Unit-diagonal GP covariance functions for spatial and topographic covariates."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


def _correlation(distance, family):
    if family == "m12":
        return np.exp(-distance)
    if family == "m32":
        t = np.sqrt(3) * distance
        return (1 + t) * np.exp(-t)
    if family == "m52":
        t = np.sqrt(5) * distance
        return (1 + t + t**2 / 3) * np.exp(-t)
    if family == "rbf":
        return np.exp(-.5 * distance**2)
    if family == "rq":
        alpha = .75
        return (1 + distance**2 / (2 * alpha))**(-alpha)
    raise ValueError(f"Unknown kernel family {family!r}")


def matern52(a, b):
    return _correlation(cdist(a, b), "m52")


@dataclass(frozen=True)
class Kernel:
    family: str = "m52"
    spatial_length: float = 1.
    terrain_length: float = 1.
    composition: str = "joint"

    def __post_init__(self):
        if self.family not in {"m12", "m32", "m52", "rbf", "rq"}:
            raise ValueError(f"Unknown kernel family {self.family!r}")
        if self.composition not in {"joint", "sum", "product", "multiscale"}:
            raise ValueError(f"Unknown kernel composition {self.composition!r}")
        lengths = (self.spatial_length, self.terrain_length)
        if not np.isfinite(lengths).all() or min(lengths) <= 0:
            raise ValueError("Kernel length scales must be positive and finite")

    def __call__(self, a, b):
        if self.composition in {"sum", "product"}:
            if a.shape[1] <= 2:
                raise ValueError("Separate terrain covariance requires terrain covariates")
            spatial = _correlation(cdist(a[:, :2], b[:, :2]) / self.spatial_length, self.family)
            terrain = _correlation(cdist(a[:, 2:], b[:, 2:]) / self.terrain_length, "rbf")
            if self.composition == "sum":
                return .65 * spatial + .35 * terrain
            return spatial * terrain

        if self.spatial_length == self.terrain_length:
            distance = cdist(a, b) / self.spatial_length
        else:
            scales = np.r_[np.repeat(self.spatial_length, 2),
                           np.repeat(self.terrain_length, a.shape[1] - 2)]
            distance = cdist(a / scales, b / scales)
        if self.composition == "multiscale":
            return .5 * (_correlation(2. * distance, self.family) + _correlation(.5 * distance, self.family))
        return _correlation(distance, self.family)


BASELINE = "m52_default"
KERNELS = {
    f"{family}_{coverage}": Kernel(family, scale, scale)
    for family in ("m12", "m32", "m52", "rbf", "rq")
    for coverage, scale in (("short", .55), ("default", 1.), ("long", 1.8))
}
KERNELS.update({
    f"{family}_{dominant}": Kernel(family, spatial, terrain)
    for family in ("m32", "m52")
    for dominant, spatial, terrain in (("spatial", .55, 1.8), ("terrain", 1.8, .55))
})
KERNELS.update({
    "spatial_plus_terrain": Kernel("m32", .8, 1., "sum"),
    "spatial_times_terrain": Kernel("m32", 1., 1., "product"),
    "m52_multiscale": Kernel("m52", 1., 1., "multiscale"),
})
