"""Detector pixels -> unit vector in LAB. Pure electron optics: nothing in here knows about the stage.

    q = C k (column - column_beam, -(row - row_beam))          [1/nm]
    s = lambda |q|                                             [dimensionless]
    theta = atan(s)  gnomonic      the read-out is proportional to tan(theta), a flat screen without lenses
            asin(s)  sine          proportional to sin(theta): Abbe sine condition, and the grid of FFT-based simulations
            s        equidistant   proportional to theta

A microscope's "1/nm per pixel" is normally calibrated on low-order reflections, where the three laws agree. They differ
by about s^3/2: 0.02 deg at 5 deg, 0.15 deg at 10 deg, 0.5 deg at 15 deg. The law is therefore a parameter.
C = scale * rotation * mirror (optionally anisotropy) turns detector directions into LAB directions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

H, M0, E, C0 = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
LAWS = ("gnomonic", "sine", "equidistant")


def wavelength_nm(kv: float) -> float:
    """Relativistic electron wavelength."""
    if not 1 <= kv <= 3000:
        raise ValueError(f"implausible accelerating voltage: {kv} kV")
    ev = E * kv * 1e3
    return H / np.sqrt(2 * M0 * ev * (1 + ev / (2 * M0 * C0 ** 2))) * 1e9


@dataclass(frozen=True)
class Camera:
    per_px: float                      # nominal scale, 1/nm per pixel
    kv: float
    rotation: float = 0.0              # rad, detector -> LAB
    mirrored: bool = False             # right-handed detector axes (column, -row) are reflected in LAB
    scale: float = 1.0                 # correction of the nominal scale
    law: str = "gnomonic"
    anisotropy: float = 0.0            # relative difference of the two principal magnifications
    anisotropy_axis: float = 0.0       # rad
    radial_k3: float = 0.0             # radial distortion: r -> r (1 + k3 (r / 256 px)^2)

    def __post_init__(self):
        if self.law not in LAWS:
            raise ValueError(f"projection law must be one of {LAWS}")
        if self.per_px <= 0 or self.scale <= 0:
            raise ValueError("the scale must be positive")

    @property
    def wavelength(self) -> float:
        return wavelength_nm(self.kv)

    @property
    def C(self) -> np.ndarray:
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        a, b = np.cos(self.anisotropy_axis), np.sin(self.anisotropy_axis)
        Q = np.array([[a, -b], [b, a]])
        stretch = Q @ np.diag([1 + self.anisotropy / 2, 1 - self.anisotropy / 2]) @ Q.T
        return self.scale * np.array([[c, -s], [s, c]]) @ np.diag([1.0, -1.0 if self.mirrored else 1.0]) @ stretch

    def vector(self, d_px) -> np.ndarray:
        """d_px = (right, up) from the beam centre, pixels. Shape (..., 2) -> (..., 3)."""
        d = np.asarray(d_px, float)
        d = d * (1 + self.radial_k3 * (np.sum(d * d, axis=-1, keepdims=True) / 256.0 ** 2))
        s = self.wavelength * self.per_px * d @ self.C.T
        r = np.linalg.norm(s, axis=-1, keepdims=True)
        if self.law == "sine" and np.any(r >= 1):
            raise ValueError("outside the sphere of directions")
        th = {"gnomonic": np.arctan, "sine": np.arcsin, "equidistant": lambda v: v}[self.law](r)
        k = np.where(r > 1e-15, np.sin(th) / np.maximum(r, 1e-15), 1.0)
        return np.concatenate([k * s, np.cos(th)], axis=-1)

    def pixels(self, n_lab) -> np.ndarray:
        """Inverse of `vector` (right, up). Directions at 90 deg or more give NaN."""
        n = np.asarray(n_lab, float)
        n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        sn = np.linalg.norm(n[..., :2], axis=-1, keepdims=True)
        th = np.arctan2(sn, n[..., 2:])
        with np.errstate(all="ignore"):
            r = {"gnomonic": np.tan, "sine": np.sin, "equidistant": lambda v: v}[self.law](th)
        s = np.where(sn > 1e-15, r / np.maximum(sn, 1e-15), 1.0) * n[..., :2]
        s = np.where(th < np.pi / 2, s, np.nan)
        d = s @ np.linalg.inv(self.C).T / (self.wavelength * self.per_px)
        if self.radial_k3:
            u = d.copy()
            for _ in range(30):
                u = d / (1 + self.radial_k3 * (np.sum(u * u, axis=-1, keepdims=True) / 256.0 ** 2))
            d = u
        return d

    def with_(self, **kw) -> "Camera":
        return replace(self, **kw)


def displacement(point_xy, beam_xy) -> np.ndarray:
    """(column, row) of point and beam -> (right, up). The only place where the row axis is flipped."""
    p, b = np.asarray(point_xy, float), np.asarray(beam_xy, float)
    return np.stack([p[..., 0] - b[..., 0], -(p[..., 1] - b[..., 1])], axis=-1)
