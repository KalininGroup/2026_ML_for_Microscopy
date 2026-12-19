"""Approximate Kikuchi band profiles. This is NOT a full dynamical diffraction simulation.

Each set of parallel planes gives one band. Its profile is computed from many-beam Bloch waves for
one row of reflections ... -g, 0, g, 2g ...: the electron density at the atoms, averaged over a
thick crystal (independent Bloch waves, no absorption). It contains multiple scattering within the
row, which makes low-order bands such as {111} of GaAs about twice as wide as 2 theta_B.

Missing: coupling between different bands (which dominates close to a zone axis), thickness,
absorption, excess/deficient asymmetry, HOLZ lines, background and noise. Bands are simply added.
Band positions are physical; grey levels are only a guide.

Generalised from src/simulator/intensity.py of the project to any crystal.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .crystal import NUMBER, Crystal
from .optics import mass_ratio, wavelength

REACH = 2.5  # degrees from the plane; a profile is set to zero beyond
STEP = 0.01  # degrees, sampling of the profiles
ANGLE = np.arange(-REACH, REACH + STEP / 2, STEP)
D_MIN = 1.0  # angstrom; planes whose first allowed order is narrower are left out
MAX_ROWS = 60  # strongest bands used in one image (GaAs never reaches this)
MARGIN = 1.5  # 1/angstrom, beams this far from the Ewald sphere are still included
LONG_ROW = 0.30  # 1/angstrom; rows with a smaller |g| (d above 3.3 angstrom) need many beams


def systematic_row_profile(crystal: Crystal, base, voltage: float) -> np.ndarray:
    """Relative excess of the electron density at the atoms, against ANGLE, the angle from the plane.

    Solves [-(2 k_t g + g^2) delta_gh + U_(g-h)] C = 2 K gamma C for each angle. Only the angles from 0
    up are solved: -k_t gives the complex conjugate problem with g and -g exchanged, so the profile is
    symmetric.
    """
    g0 = float(crystal.g_length(base))
    kt = np.sin(np.radians(ANGLE[len(ANGLE) // 2:])) / wavelength(voltage)
    # Beams near the Ewald sphere have g between -2 k_t and 0. The side that is never reached is cut for long
    # rows only: up to 8 times faster, and the smoothed profiles change by at most 0.5% of their range.
    below = int(np.ceil((2 * kt.max() + MARGIN) / g0))
    above = int(np.ceil(MARGIN / g0)) if g0 < LONG_ROW else below
    n = np.arange(-below, above + 1)
    m = np.arange(-(below + above), below + above + 1)
    hkl = m[:, None] * np.asarray(base)
    use = (m != 0) & (np.abs(m) * g0 / 2 < 6)  # range of the scattering factor fit
    potential = np.zeros(len(m), complex)
    potential[use] = mass_ratio(voltage) / (np.pi * crystal.volume) * crystal.structure_factors(hkl[use])
    # Diffuse scattering is taken to start at the vibrating atoms, proportional to Z^2.
    source = sum(f * NUMBER[e] ** 2 for e, f in crystal.geometric(hkl).items()) * crystal.damping(hkl)
    index = n[:, None] - n[None, :] + below + above
    diagonal = -(2 * kt[:, None] * n * g0 + (n * g0) ** 2)
    matrix = np.broadcast_to(potential[index], (len(kt), len(n), len(n))).copy()
    matrix[:, np.arange(len(n)), np.arange(len(n))] += diagonal
    _, c = np.linalg.eigh(matrix)
    density = np.einsum("agj,gh,ahj->aj", c.conj(), source[index], c, optimize=True).real
    total = (np.abs(c[:, below, :]) ** 2 * density).sum(axis=1)
    half = total / source[below + above].real - 1
    return np.concatenate([half[:0:-1], half])


class BandLibrary:
    """Profiles of every plane of one crystal at one voltage, computed when first needed."""

    def __init__(self, crystal: Crystal, voltage: float):
        self.crystal, self.voltage = crystal, voltage
        self.rows = crystal.rows(D_MIN)
        self.normals = crystal.normal(self.rows) if self.rows else np.zeros((0, 3))
        self.strength = np.array([float(np.max(np.abs(crystal.structure_factors(crystal.orders(r))) ** 2)) for r in self.rows])
        self._by_row: dict = {}
        self._by_family: dict = {}

    def _family(self, base) -> tuple:
        """Rows with equal spacings and structure factors (symmetry-related planes) share one profile."""
        f = self.crystal.structure_factors(self.crystal.orders(base, 2.0))
        # Phases are compared after removing the part that a shift of the origin would add.
        turn = np.exp(-1j * np.angle(f[0]) * np.arange(1, len(f) + 1)) if abs(f[0]) > 1e-6 else 1.0
        relative = f * turn
        return (round(float(self.crystal.g_length(base)), 6), *np.abs(f).round(4), *np.abs(relative.imag).round(3), *relative.real.round(3))

    def profile(self, i: int) -> np.ndarray:
        if i not in self._by_row:
            key = self._family(self.rows[i])
            if key not in self._by_family:
                p = systematic_row_profile(self.crystal, self.rows[i], self.voltage)
                self._by_family[key] = p - p[[0, -1]].mean()
            self._by_row[i] = self._by_family[key]
        return self._by_row[i]

    def near(self, axis: np.ndarray, field: float, orientation: np.ndarray) -> np.ndarray:
        """Rows whose plane comes within REACH of a cone of half-angle `field` (degrees) about `axis` (lab)."""
        if not self.rows:
            return np.zeros(0, int)
        tilt = np.degrees(np.abs(np.arcsin(np.clip(self.normals @ orientation.T @ axis, -1, 1))))
        found = np.flatnonzero(tilt <= field + REACH)
        if len(found) > MAX_ROWS:
            found = np.sort(found[np.argsort(-self.strength[found], kind="stable")[:MAX_ROWS]])
        return found

    def intensity(self, directions: np.ndarray, orientation: np.ndarray) -> np.ndarray:
        """Sum of all bands for unit lab directions (..., 3); orientation maps crystal to lab axes."""
        out = np.zeros(directions.shape[:-1])
        axis = directions.reshape(-1, 3).mean(axis=0)
        axis /= np.linalg.norm(axis)
        field = np.degrees(np.arccos(np.clip((directions @ axis).min(), -1, 1)))
        for i in self.near(axis, field, orientation):
            angle = np.degrees(np.arcsin(np.clip(directions @ (orientation @ self.normals[i]), -1, 1)))
            near = np.abs(angle) < REACH
            if near.any():
                out[near] += np.interp(angle[near], ANGLE, self.profile(i))
        return out

    def widths(self, blur: float) -> list:
        """[[h, k, l], full width in degrees] of every band computed so far; blur as in flank_width."""
        return [[list(self.rows[i]), flank_width(p, blur)] for i, p in list(self._by_row.items())]


@lru_cache(maxsize=6)
def library(crystal: Crystal, voltage: float) -> BandLibrary:
    return BandLibrary(crystal, voltage)


def flank_width(profile: np.ndarray, blur: float) -> float | None:
    """Full width of a band between its steepest flanks, in degrees. blur: SD of the image smoothing, degrees."""
    slope = np.gradient(gaussian_filter1d(profile, max(blur, STEP) / STEP))
    left, right = int(slope.argmax()), int(slope.argmin())
    return float(ANGLE[right] - ANGLE[left]) if right > left else None
