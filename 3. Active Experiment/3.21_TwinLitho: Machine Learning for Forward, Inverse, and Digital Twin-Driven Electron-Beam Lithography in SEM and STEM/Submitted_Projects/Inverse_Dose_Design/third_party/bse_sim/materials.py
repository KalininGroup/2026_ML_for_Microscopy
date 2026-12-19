"""Materials: elements and compounds, packed into flat arrays for the numba kernel.

A material is a list of (element, atoms per formula unit) plus a density.
Each element contributes to elastic scattering (screened Rutherford) and to
continuous energy loss (Joy-Luo modified Bethe), weighted by its share.
"""
from dataclasses import dataclass

import numpy as np

# Z, atomic mass (g/mol)
ELEMENTS = {
    "C": (6, 12.011),
    "N": (7, 14.007),
    "O": (8, 15.999),
    "Al": (13, 26.982),
    "Si": (14, 28.086),
    "Ti": (22, 47.867),
    "Cu": (29, 63.546),
    "Ge": (32, 72.630),
    "Mo": (42, 95.95),
    "Ta": (73, 180.948),
    "W": (74, 183.84),
    "Pt": (78, 195.084),
    "Au": (79, 196.967),
}


@dataclass(frozen=True)
class Material:
    name: str
    composition: tuple  # ((symbol, atoms per formula unit), ...)
    density: float  # g/cm^3

    @property
    def mean_Z(self):
        """Mass-weighted mean atomic number, handy for labels and quick checks."""
        w = [n * ELEMENTS[s][1] for s, n in self.composition]
        z = [ELEMENTS[s][0] for s, _ in self.composition]
        return float(np.dot(w, z) / np.sum(w))


MATERIALS = {
    "Si": Material("Si", (("Si", 1),), 2.33),
    "SiO2": Material("SiO2", (("Si", 1), ("O", 2)), 2.20),
    "Si3N4": Material("Si3N4", (("Si", 3), ("N", 4)), 3.17),
    "Al": Material("Al", (("Al", 1),), 2.70),
    "Ti": Material("Ti", (("Ti", 1),), 4.51),
    "Cu": Material("Cu", (("Cu", 1),), 8.96),
    "Ge": Material("Ge", (("Ge", 1),), 5.32),
    "Mo": Material("Mo", (("Mo", 1),), 10.28),
    "Ta": Material("Ta", (("Ta", 1),), 16.69),
    "W": Material("W", (("W", 1),), 19.30),
    "Pt": Material("Pt", (("Pt", 1),), 21.45),
    "Au": Material("Au", (("Au", 1),), 19.32),
    "C": Material("C", (("C", 1),), 2.0),  # amorphous carbon / contamination
}

MAX_ELEMENTS = 3

# Per-element multiplier on the screening parameter alpha. The plain screened
# Rutherford model overestimates backscatter from heavy elements; scaling alpha
# brings bulk yields in line with experiment (see scripts/calibrate.py).
# Elements not listed use 1.0.
ALPHA_SCALE = {'Al': 1.332, 'Si': 1.358, 'Ti': 1.86, 'Cu': 1.983, 'Ge': 1.945, 'Mo': 2.358,
               'Ta': 4.449, 'W': 4.254, 'Pt': 4.683, 'Au': 4.653}


# Secondary-electron model (after Lin & Joy, Surf. Interface Anal. 37, 895 (2005),
# doi:10.1002/sia.2107, Table 1): each eV deposited makes 1/epsilon SE, and an SE made
# at depth z escapes with probability 0.5 * exp(-z / lambda).
# (epsilon in eV, lambda in nm). lambda is from that table; epsilon is refitted with
# this simulator so the yield at 20 keV matches the table (scripts/calibrate_se.py).
SE_PARAMS = {
    "C": (40.8, 2.5), "Al": (16.7, 1.7), "Si": (57.4, 2.7), "Ti": (9.7, 0.5),
    "Cu": (15.6, 0.6), "Mo": (27.7, 1.0), "W": (7.1, 0.2), "Au": (15.1, 0.5),
}
# Compounds and elements with no fitted values. NOT calibrated against data:
# insulators have longer SE escape depths than metals; SiO2 is set to a typical value.
SE_PARAMS_MATERIAL = {
    "SiO2": (60.0, 5.0), "Si3N4": (70.0, 4.0), "Ge": (60.0, 1.0), "Ta": (25.0, 0.3),
    "Pt": (35.0, 0.5),
}
SE_CALIBRATED = set(SE_PARAMS)


def se_params(material):
    """(epsilon eV, lambda nm) for a material; compounds use SE_PARAMS_MATERIAL."""
    m = get(material)
    if m.name in SE_PARAMS_MATERIAL:
        return SE_PARAMS_MATERIAL[m.name]
    if len(m.composition) == 1 and m.composition[0][0] in SE_PARAMS:
        return SE_PARAMS[m.composition[0][0]]
    return (50.0, 1.0)


def get(name):
    if isinstance(name, Material):
        return name
    try:
        return MATERIALS[name]
    except KeyError:
        raise KeyError(f"Unknown material {name!r}; known: {sorted(MATERIALS)}") from None


def pack(materials, alpha_scale=None):
    """Pack a list of Materials into arrays used by the Monte Carlo kernel.

    Returns a dict of numpy arrays indexed [material, element-slot].
    """
    n = len(materials)
    nel = np.zeros(n, np.int64)
    Z = np.zeros((n, MAX_ELEMENTS))
    A = np.ones((n, MAX_ELEMENTS))
    count = np.zeros((n, MAX_ELEMENTS))
    rho = np.zeros(n)
    M = np.zeros(n)  # formula mass, g/mol
    ascale = np.ones((n, MAX_ELEMENTS))
    se_eps = np.zeros(n)
    se_lam = np.zeros(n)
    for i, m in enumerate(materials):
        m = get(m)
        if len(m.composition) > MAX_ELEMENTS:
            raise ValueError(f"{m.name}: at most {MAX_ELEMENTS} elements supported")
        nel[i] = len(m.composition)
        se_eps[i], se_lam[i] = se_params(m)
        rho[i] = m.density
        for k, (sym, cnt) in enumerate(m.composition):
            z, a = ELEMENTS[sym]
            Z[i, k], A[i, k], count[i, k] = z, a, cnt
            ascale[i, k] = alpha_scale.get(sym, 1.0) if alpha_scale is not None else ALPHA_SCALE.get(sym, 1.0)
            M[i] += cnt * a
    return dict(nel=nel, Z=Z, A=A, count=count, rho=rho, M=M, ascale=ascale,
                se_eps=se_eps, se_lam=se_lam)
