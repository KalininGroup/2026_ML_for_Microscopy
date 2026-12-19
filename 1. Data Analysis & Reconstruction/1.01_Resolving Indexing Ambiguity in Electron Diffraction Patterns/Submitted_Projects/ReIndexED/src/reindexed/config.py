"""Acquisition parameters and unit cell.

Only the cell metric enters the method: no atomic positions and no space-group
information. Everything geometric is derived from ``Cell``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Experiment:
    wavelength: float = 0.02508          # Angstrom, 200 kV
    calibration: float = 0.00583         # 1/Angstrom per pixel
    precession_deg: float = 1.0          # precession semi-angle
    shape: tuple[int, int] = (512, 512)
    chip_gap: tuple[int, int] = (254, 259)   # rows/columns masked on both axes
    beam_stop_px: float = 14.0           # no spots closer than this to the beam
    excitation_slack: float = 0.012      # 1/Angstrom added to the precession band

    @property
    def k(self) -> float:
        """Radius of the Ewald sphere, 1/lambda."""
        return 1.0 / self.wavelength

    @property
    def precession(self) -> float:
        return np.radians(self.precession_deg)

    @property
    def r0(self) -> float:
        """Radius of the precession circle in reciprocal space, k sin(phi)."""
        return self.k * np.sin(self.precession)

    def gap_mask(self) -> np.ndarray:
        m = np.zeros(self.shape, bool)
        lo, hi = self.chip_gap
        m[:, lo:hi] = True
        m[lo:hi, :] = True
        return m


@dataclass(frozen=True)
class Cell:
    a: float = 11.429
    b: float = 6.597
    c: float = 11.395
    alpha: float = 90.0
    beta: float = 95.750
    gamma: float = 90.0
    _cache: dict = field(default_factory=dict, compare=False, repr=False, hash=False)

    @classmethod
    def from_list(cls, values) -> "Cell":
        v = list(values)
        if len(v) == 4:          # a b c beta (monoclinic)
            return cls(v[0], v[1], v[2], 90.0, v[3], 90.0)
        if len(v) == 6:
            return cls(*v)
        raise ValueError("cell needs 4 (a b c beta) or 6 (a b c alpha beta gamma) numbers")

    @property
    def direct(self) -> np.ndarray:
        """Columns are the direct axes a, b, c in an orthonormal frame (Angstrom)."""
        if "A" not in self._cache:
            al, be, ga = np.radians([self.alpha, self.beta, self.gamma])
            ax = np.array([self.a, 0.0, 0.0])
            bx = np.array([self.b * np.cos(ga), self.b * np.sin(ga), 0.0])
            cx = self.c * np.cos(be)
            cy = self.c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
            cz = np.sqrt(self.c ** 2 - cx ** 2 - cy ** 2)
            self._cache["A"] = np.column_stack([ax, bx, [cx, cy, cz]])
        return self._cache["A"]

    @property
    def reciprocal(self) -> np.ndarray:
        """Columns are a*, b*, c* (1/Angstrom, no 2*pi); g = B @ hkl."""
        if "B" not in self._cache:
            self._cache["B"] = np.linalg.inv(self.direct).T
        return self._cache["B"]

    @property
    def metric(self) -> np.ndarray:
        """Direct metric tensor G = A^T A."""
        A = self.direct
        return A.T @ A

    @property
    def reciprocal_metric(self) -> np.ndarray:
        B = self.reciprocal
        return B.T @ B

    def hkl_table(self, gmax: float) -> tuple[np.ndarray, np.ndarray]:
        """All non-zero hkl with |g| < gmax and their reciprocal vectors (crystal frame)."""
        key = ("hkl", round(gmax, 6))
        if key not in self._cache:
            B = self.reciprocal
            n = np.ceil(gmax * np.linalg.norm(self.direct, axis=0)).astype(int) + 1   # |h| <= g |a|
            rng = [np.arange(-m, m + 1) for m in n]
            H = np.array(np.meshgrid(*rng, indexing="ij")).reshape(3, -1).T
            G = H @ B.T
            m = (np.linalg.norm(G, axis=1) < gmax) & (np.abs(H).sum(1) > 0)
            self._cache[key] = (H[m], G[m])
        return self._cache[key]
