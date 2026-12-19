"""Crystals of any cell: reciprocal lattice, electron scattering factors and structure factors.

The cell and the expanded atom list come from a CIF, which the page reads (static/js/cif.js), or
from gaas() below. Generalised from src/simulator/zincblende.py of the project, which knows zinc
blende only; the tests check that both give the same numbers for GaAs and AlGaAs.

Crystal axes are Cartesian with a along x and b in the xy plane, as in static/js/crystal.js.
Reciprocal vectors carry no factor 2 pi: |g| = 1/d.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from itertools import product
from math import gcd

import numpy as np

ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr "
            "Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir "
            "Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr").split()
NUMBER = {symbol: z for z, symbol in enumerate(ELEMENTS, start=1)}

# X-ray scattering factors f_x(s) = c + sum a_i exp(-b_i s^2), s = sin(theta)/lambda = 1/(2d).
# D. Waasmaier & A. Kirfel, Acta Cryst. A51 (1995) 416, neutral atoms: (a1..a5), c, (b1..b5).
# Only the elements of this project are tabulated; every other element uses the formula below.
WAASMAIER_KIRFEL = {
    "Al": ((4.730796, 2.313951, 1.541980, 1.117564, 3.154754), 0.139509,
           (3.628931, 43.051167, 0.095960, 108.932388, 1.555918)),
    "Ga": ((15.758946, 6.841123, 4.121016, 2.714681, 2.395246), -0.847395,
           (3.121754, 0.226057, 12.482196, 66.203621, 0.007238)),
    "As": ((17.025642, 4.503441, 3.715904, 3.937200, 6.790175), -2.984117,
           (2.597739, 0.003012, 14.272119, 50.437996, 0.193015)),
}
MOTT_BETHE = 0.0239337  # m0 e^2 / (8 pi eps0 h^2) in 1/angstrom, for s in 1/angstrom
BOHR = 0.529177  # angstrom
MOLIERE = ((0.10, 6.0), (0.55, 1.2), (0.35, 0.3))  # (weight, decay) of Moliere's Thomas-Fermi screening
S_MIN = 0.05  # below this, Z - f_x is too small for the tabulated fit; s is clamped there
DEBYE_WALLER = 0.6  # B in angstrom^2, the same for every atom. ASSUMED (about right for GaAs at room temperature)
MAX_WORK = 2e7  # reflections times atoms that are tried in one cell; keeps memory below about 300 MB
GAAS_A, ALAS_A = 5.6533, 5.6611  # angstrom, room-temperature literature values


def electron_factor(element: str, s) -> np.ndarray:
    """Electron scattering factor in angstrom for electrons at rest mass, against s = 1/(2d) in 1/angstrom.

    Al, Ga, As: tabulated X-ray factors and the Mott-Bethe formula. Every other element:
    Thomas-Fermi potential in Moliere's approximation, which depends on Z only. Compared with the
    tabulated Al, Ga and As values it is 5 to 41% too high between s = 0.15 and 0.5 and within
    7% above that (see the tests), so it ranks bands but gives no accurate contrast.
    """
    s = np.maximum(np.asarray(s, float), S_MIN)
    z = NUMBER[element]
    if element in WAASMAIER_KIRFEL:
        a, c, b = WAASMAIER_KIRFEL[element]
        xray = c + np.tensordot(a, np.exp(-np.multiply.outer(b, s**2)), 1)
        return MOTT_BETHE * (z - xray) / s**2
    return moliere_factor(z, s)


def moliere_factor(z: int, s) -> np.ndarray:
    radius = 0.8853 * BOHR / z ** (1 / 3)  # Thomas-Fermi screening length, angstrom
    q = 4 * np.pi * np.asarray(s, float)
    return 2 * z / BOHR * sum(w / (q**2 + (decay / radius) ** 2) for w, decay in MOLIERE)


def primitive(hkl) -> tuple[int, int, int]:
    """Shortest integer triple along hkl with the first non-zero index positive."""
    n = gcd(*(int(i) for i in hkl))
    out = tuple(int(i) // n for i in hkl)
    return out if next(i for i in out if i) > 0 else tuple(-i for i in out)


@dataclass(frozen=True)
class Crystal:
    """cell: a, b, c (angstrom), alpha, beta, gamma (degrees). atoms: ((x, y, z), element, occupancy), all
    atoms of the cell, with one entry per element on a shared site. translations: centring vectors
    of the structure (besides 0), e.g. (0, 1/2, 1/2), ... for an F lattice."""

    name: str
    cell: tuple[float, ...]
    atoms: tuple[tuple[tuple[float, float, float], str, float], ...]
    translations: tuple[tuple[float, float, float], ...] = ()
    debye_waller: float = DEBYE_WALLER
    _cache: dict = field(default_factory=dict, compare=False, repr=False)

    @cached_property
    def direct(self) -> np.ndarray:
        """Columns a, b, c in Cartesian crystal axes, angstrom."""
        a, b, c, *angles = self.cell
        ca, cb, cg = (0.0 if abs(x - 90) < 1e-12 else np.cos(np.radians(x)) for x in angles)
        sg = np.sin(np.radians(angles[2]))
        square = 1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg
        if not square > 0:
            raise ValueError("The cell angles do not describe a valid cell.")
        height = np.sqrt(square) / sg
        return np.array([[a, b * cg, c * cb], [0, b * sg, c * (ca - cb * cg) / sg], [0, 0, c * height]])

    @cached_property
    def reciprocal(self) -> np.ndarray:
        """g(hkl) = reciprocal @ hkl, 1/angstrom."""
        return np.linalg.inv(self.direct).T

    @cached_property
    def volume(self) -> float:
        return float(np.linalg.det(self.direct))

    @cached_property
    def elements(self) -> tuple[str, ...]:
        return tuple(sorted({e for _, e, _ in self.atoms}))

    @cached_property
    def approximate_elements(self) -> tuple[str, ...]:
        """Elements whose scattering factors come from the Thomas-Fermi formula."""
        return tuple(e for e in self.elements if e not in WAASMAIER_KIRFEL)

    @cached_property
    def _by_element(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {e: (np.array([r for r, x, _ in self.atoms if x == e], float), np.array([n for _, x, n in self.atoms if x == e], float))
                for e in self.elements}

    def g_length(self, hkl) -> np.ndarray:
        return np.linalg.norm(np.asarray(hkl, float) @ self.reciprocal.T, axis=-1)

    def d_spacing(self, hkl) -> float:
        return float(1 / self.g_length(hkl))

    def normal(self, hkl) -> np.ndarray:
        """Unit plane normal in crystal axes."""
        g = np.asarray(hkl, float) @ self.reciprocal.T
        return g / np.linalg.norm(g, axis=-1, keepdims=True)

    def direction(self, uvw) -> np.ndarray:
        """Unit vector of the lattice direction [uvw] in crystal axes."""
        v = np.asarray(uvw, float) @ self.direct.T
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def geometric(self, hkl) -> dict[str, np.ndarray]:
        """Sum over the cell of occupancy exp(-2 pi i g.r), separately for each element."""
        hkl = np.atleast_2d(np.asarray(hkl, float))
        out = {e: (n * np.exp(-2j * np.pi * (hkl @ r.T))).sum(axis=1) for e, (r, n) in self._by_element.items()}
        if self.translations:  # exact absences: rounded coordinates must not leave a remainder
            phase = hkl @ np.array(self.translations, float).T
            centred = np.all(np.abs(phase - np.round(phase)) < 1e-3, axis=1)
            out = {e: np.where(centred, f, 0) for e, f in out.items()}
        return out

    def damping(self, hkl) -> np.ndarray:
        """Debye-Waller factor exp(-B s^2) of the amplitude."""
        return np.exp(-self.debye_waller * np.atleast_1d(self.g_length(np.atleast_2d(hkl))) ** 2 / 4)

    def structure_factors(self, hkl) -> np.ndarray:
        """Kinematic electron structure factors in angstrom (rest mass, with Debye-Waller factor)."""
        s = np.atleast_1d(self.g_length(np.atleast_2d(hkl))) / 2
        return sum(f * electron_factor(e, s) for e, f in self.geometric(hkl).items()) * self.damping(hkl)

    def allowed(self, hkl) -> np.ndarray:
        """False where every element's sum vanishes, i.e. the reflection is absent for any factors."""
        total = {e: n.sum() for e, (_, n) in self._by_element.items()}
        return np.any([np.abs(f) > 1e-4 * max(1.0, total[e]) for e, f in self.geometric(hkl).items()], axis=0)

    def rows(self, d_min: float) -> list[tuple[int, int, int]]:
        """One base reflection per set of parallel planes: the shortest allowed one, if d >= d_min.

        Planes that share a normal (e.g. (111), (222), (333)) form one band with several orders.
        """
        key = ("rows", d_min)
        if key not in self._cache:
            lengths = np.linalg.norm(self.direct, axis=0)  # |h| <= a / d_min for every h with d >= d_min
            spans = [np.arange(-int(v / d_min + 1e-9), int(v / d_min + 1e-9) + 1) for v in lengths]
            if np.prod([float(len(s)) for s in spans]) * len(self.atoms) > MAX_WORK:
                raise ValueError("Too many reflections for this large cell.")
            hkl = np.stack(np.meshgrid(*spans, indexing="ij"), axis=-1).reshape(-1, 3)
            h, k, l = hkl.T
            hkl = hkl[(h > 0) | ((h == 0) & (k > 0)) | ((h == 0) & (k == 0) & (l > 0))]
            g = self.g_length(hkl)
            near = g <= 1 / d_min + 1e-12
            hkl, g = hkl[near], g[near]
            order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0], g.round(9)))
            hkl = hkl[order]
            ok = self.allowed(hkl) if len(hkl) else np.zeros(0, bool)
            found = {}
            for index in map(tuple, hkl[ok].tolist()):
                found.setdefault(primitive(index), index)  # sorted by |g|, so the first one is the base
            self._cache[key] = list(found.values())
        return self._cache[key]

    def orders(self, base, g_max: float = 1.0) -> np.ndarray:
        """base, 2 base, 3 base, ... up to |g| = g_max (1/angstrom)."""
        count = max(1, int(g_max / self.g_length(base) + 1e-9))
        return np.arange(1, count + 1)[:, None] * np.asarray(base)

    @cached_property
    def rotations(self) -> np.ndarray:
        """Proper rotations of the band pattern, as integer matrices W acting on lattice directions [uvw].

        They preserve the cell metric and every |F|. Only matrices with entries -1, 0, 1 are tried, which
        is enough for conventional cells.
        """
        w = np.array(list(product((-1, 0, 1), repeat=9))).reshape(-1, 3, 3)
        w = w[np.abs(np.linalg.det(w) - 1) < 1e-6]
        metric = self.direct.T @ self.direct
        w = w[np.abs(np.swapaxes(w, 1, 2) @ metric @ w - metric).max(axis=(1, 2)) < 1e-3 * metric.max()]
        rows = np.array(self.rows(1.0))
        if not len(rows):
            return w[[i for i, m in enumerate(w) if np.array_equal(m, np.eye(3))]]
        strength = np.abs(self.structure_factors(rows))
        return np.array([m for m in w if np.abs(np.abs(self.structure_factors(rows @ m)) - strength).max() < 0.01 * strength.max()])

    def main_axes(self, count: int, include) -> list[tuple[int, int, int]]:
        """The zone axes along the shortest lattice vectors, one of each set that gives the same pattern.

        `include` stands for its own set and is always among them.
        """
        include = tuple(int(i) for i in include)
        shifts = np.array(((0.0, 0.0, 0.0), *self.translations))

        def length(uvw) -> float:  # shortest lattice vector along [uvw], which may end on a centring point
            full = float(np.linalg.norm(self.direct @ np.asarray(uvw, float)))
            for m in (4, 3, 2):
                part = np.asarray(uvw, float) / m - shifts
                if (np.abs(part - np.round(part)).max(axis=1) < 5e-3).any():
                    return full / m
            return full

        candidates = [uvw for uvw in product(range(-3, 4), repeat=3) if gcd(*uvw) == 1]
        order = sorted(candidates, key=lambda uvw: (round(length(uvw), 4), -sum(i >= 0 for i in uvw), tuple(-i for i in uvw)))
        seen, out = {tuple(v) for v in self.rotations @ np.array(include)}, [include]
        for uvw in order:
            if len(out) >= count:
                break
            if uvw not in seen:
                seen |= {tuple(v) for v in (self.rotations @ np.array(uvw)).tolist()}
                out.append(uvw)
        return out


F_CENTRING = ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))


def gaas(al_fraction: float = 0.0, a: float | None = None) -> Crystal:
    """Zinc blende Al(x)Ga(1-x)As. Group III atoms at the F-lattice points, As at (1/4, 1/4, 1/4) from them.

    a defaults to a linear interpolation between GaAs and AlAs.
    """
    if not 0 <= al_fraction <= 1:
        raise ValueError("al_fraction must lie between 0 and 1")
    a = GAAS_A + (ALAS_A - GAAS_A) * al_fraction if a is None else a
    atoms = []
    for shift in ((0.0, 0.0, 0.0), *F_CENTRING):
        for element, occupancy in (("Ga", 1 - al_fraction), ("Al", al_fraction)):
            if occupancy > 0:
                atoms.append((shift, element, occupancy))
        atoms.append((tuple(v + 0.25 for v in shift), "As", 1.0))
    return Crystal("GaAs" if al_fraction == 0 else f"Al{al_fraction:g}Ga{1 - al_fraction:g}As", (a, a, a, 90.0, 90.0, 90.0), tuple(atoms), F_CENTRING)
