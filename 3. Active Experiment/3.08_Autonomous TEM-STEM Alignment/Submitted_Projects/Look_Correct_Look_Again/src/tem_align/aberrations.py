"""Axial aberrations of the corrector task: conventions, phase function, score and prior.

Everything here mirrors TEM-view at the pinned commit (``js/physics.js`` ``chiAngle``,
``js/scenarios.js`` ``phaseError`` / ``ronchScore`` / the ``corrector-ronch`` setup) so that
the score can be computed without the simulator. ``scripts/replica_check.py`` compares the
two.

Conventions
-----------
An n-fold term with magnitude ``m`` and angle ``a`` (degrees) is the vector
``m * (cos(n a), sin(n a))``. Knob setting and hidden misalignment add as these vectors, and
defocus and C3 add as scalars: ``true = knob + hidden``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

# Rotational symmetry of each non-round term (Krivanek/Haider notation).
FOLD: dict[str, int] = {"A1": 2, "B2": 1, "A2": 3, "A3": 4}
# Length unit of each term in Å, as the simulator's knobs take them (nm, or µm for C3 and A3).
UNIT_A: dict[str, float] = {"C1": 10.0, "A1": 10.0, "B2": 10.0, "A2": 10.0, "C3": 1e4, "A3": 1e4}
RONCH_PASS = 75


def to_vector(magnitude: float, angle_deg: float, fold: int) -> np.ndarray:
    """(magnitude, angle) of an n-fold term -> its (x, y) vector."""
    phase = np.deg2rad(fold * angle_deg)
    return magnitude * np.array([np.cos(phase), np.sin(phase)])


def to_polar(vector: np.ndarray, fold: int) -> tuple[float, float]:
    """(x, y) vector of an n-fold term -> (magnitude, angle in [0, 360/n) degrees)."""
    x, y = float(vector[0]), float(vector[1])
    angle = np.degrees(np.arctan2(y, x)) / fold
    return float(np.hypot(x, y)), float(angle % (360.0 / fold))


@dataclass(frozen=True)
class Aberrations:
    """Defocus C1 (nm), C3 (µm) and the vectors of A1, B2, A2 (nm) and A3 (µm)."""

    c1_nm: float = 0.0
    c3_um: float = 0.0
    a1_nm: tuple[float, float] = (0.0, 0.0)
    b2_nm: tuple[float, float] = (0.0, 0.0)
    a2_nm: tuple[float, float] = (0.0, 0.0)
    a3_um: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_hidden(cls, mis: dict) -> Aberrations:
        """From the ``hidden["mis"]`` dict that ``reveal()`` returns (development only)."""
        return cls(
            c1_nm=float(mis["df"]),
            c3_um=float(mis["C3"]),
            a1_nm=tuple(map(float, mis["A1"])),
            b2_nm=tuple(map(float, mis["B2"])),
            a2_nm=tuple(map(float, mis["A2"])),
            a3_um=tuple(map(float, mis["A3"])),
        )

    def as_array(self) -> np.ndarray:
        """Flat vector (c1, c3, a1x, a1y, b2x, b2y, a2x, a2y, a3x, a3y) in knob units."""
        return np.array(
            [self.c1_nm, self.c3_um, *self.a1_nm, *self.b2_nm, *self.a2_nm, *self.a3_um]
        )

    @classmethod
    def from_array(cls, values: np.ndarray) -> Aberrations:
        v = [float(x) for x in values]
        if len(v) != 10:
            raise ValueError("expected 10 values: c1, c3 and four (x, y) vectors")
        return cls(v[0], v[1], (v[2], v[3]), (v[4], v[5]), (v[6], v[7]), (v[8], v[9]))

    def __add__(self, other: Aberrations) -> Aberrations:
        return Aberrations.from_array(self.as_array() + other.as_array())

    def __neg__(self) -> Aberrations:
        return Aberrations.from_array(-self.as_array())

    def scaled(self, factor: float) -> Aberrations:
        return Aberrations.from_array(factor * self.as_array())

    def knobs(self) -> tuple[float, dict[str, tuple[float, float] | float]]:
        """Knob settings that produce these values: ``(defocus_nm, aberrations(**kwargs))``."""
        kwargs: dict[str, tuple[float, float] | float] = {"Cs_um": self.c3_um}
        for name, vec in (("A1", self.a1_nm), ("B2", self.b2_nm), ("A2", self.a2_nm), ("A3", self.a3_um)):
            kwargs[name] = to_polar(np.asarray(vec), FOLD[name])
        return self.c1_nm, kwargs


assert [f.name for f in fields(Aberrations)] == ["c1_nm", "c3_um", "a1_nm", "b2_nm", "a2_nm", "a3_um"]


def chi(theta: np.ndarray, phi: np.ndarray, ab: Aberrations, wavelength_pm: float) -> np.ndarray:
    """Aberration phase (rad) at scattering angle ``theta`` (rad) and azimuth ``phi`` (rad).

    chi = 2 pi / lambda * [ theta^2/2 (C1 + A1 cos 2(phi - phi_A1))
                            + theta^3/3 (A2 cos 3(phi - phi_A2) + 3 B2 cos(phi - phi_B2))
                            + theta^4/4 (C3 + A3 cos 4(phi - phi_A3)) ]
    """
    lam = wavelength_pm / 100.0  # Å

    def term(vec: tuple[float, float], name: str) -> np.ndarray:
        n = FOLD[name]
        x, y = (UNIT_A[name] * c for c in vec)
        return x * np.cos(n * phi) + y * np.sin(n * phi)  # = m cos(n (phi - angle))

    t2 = theta * theta
    value = (
        0.5 * t2 * (ab.c1_nm * UNIT_A["C1"] + term(ab.a1_nm, "A1"))
        + (theta * t2 / 3.0) * (term(ab.a2_nm, "A2") + 3.0 * term(ab.b2_nm, "B2"))
        + 0.25 * t2 * t2 * (ab.c3_um * UNIT_A["C3"] + term(ab.a3_um, "A3"))
    )
    return (2.0 * np.pi / lam) * value


def phase_error(ab: Aberrations, wavelength_pm: float, cone_mrad: float = 30.0) -> float:
    """Largest |chi| inside the cone, in units of pi/4, on the simulator's 24 x 72 polar grid."""
    theta = (np.arange(1, 25) / 24.0)[:, None] * cone_mrad * 1e-3
    phi = (np.arange(72) / 72.0)[None, :] * 2.0 * np.pi
    return float(np.abs(chi(theta, phi, ab, wavelength_pm)).max() / (np.pi / 4.0))


def ronch_score(error: float) -> int:
    """The task's 0-100 score: 100 up to a phase error of 1, then a Gaussian falloff."""
    return round(100.0 if error <= 1.0 else 100.0 * float(np.exp(-(((error - 1.0) / 3.0) ** 2))))


def sample_prior(rng: np.random.Generator) -> Aberrations:
    """One hidden misalignment from the task's distribution (js/scenarios.js, pinned commit).

    This reproduces the distribution, not the simulator's seeded values: a simulator seed and
    a NumPy seed give different draws.
    """
    sign = lambda: -1.0 if rng.random() < 0.5 else 1.0  # noqa: E731
    return Aberrations(
        c1_nm=sign() * (2.0 + rng.random() * 38.0),
        c3_um=sign() * (6.0 + rng.random() * 54.0),
        a1_nm=tuple(to_vector(8.0 + rng.random() * 110.0, rng.random() * 180.0, 2)),
        b2_nm=tuple(to_vector(120.0 + rng.random() * 2400.0, rng.random() * 360.0, 1)),
        a2_nm=tuple(to_vector(120.0 + rng.random() * 2400.0, rng.random() * 120.0, 3)),
        a3_um=tuple(to_vector(rng.random() * 15.0, rng.random() * 90.0, 4)),
    )
