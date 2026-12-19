"""Crystal from a CIF file: direct and reciprocal bases, reflections, kinematic structure factors, symmetry.

Lengths in nm. Direct direction [uvw] -> B_dir @ uvw. Plane normal (hkl) -> B_rec @ hkl, |B_rec hkl| = 1/d. The two
coincide only for cubic crystals. Structure factors use electron scattering factors (gemmi, IT C 4.3.2) and are KINEMATIC:
they rank bands only roughly, and a vanishing value does not exclude a band, because multiple scattering can excite it.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import gcd
from pathlib import Path

import gemmi
import numpy as np


@dataclass
class Reflection:
    hkl: tuple
    normal: np.ndarray       # unit vector, crystal Cartesian frame
    inv_d: float             # 1/nm
    F: float                 # |F|, relative to the strongest = 1
    forbidden: bool          # kinematically absent


class Crystal:
    def __init__(self, cif: str | Path):
        self.path = Path(cif)
        if not self.path.is_file():
            raise FileNotFoundError(f"CIF file not found: {cif}")
        try:
            doc = gemmi.cif.read_string(self.path.read_text(encoding="utf-8-sig", errors="replace"))
        except ValueError as exc:
            raise ValueError("This is not a readable CIF file.") from exc
        blocks = [b for b in doc if len(b.find_values("_atom_site_fract_x"))]
        if not blocks:
            raise ValueError("This file holds no atom positions of a crystal.")
        self.st = gemmi.make_small_structure_from_block(blocks[0])
        self.st.determine_and_set_spacegroup("S.H2N")               # symmetry operations, else name, else number
        self.sg = self.st.spacegroup or gemmi.find_spacegroup_by_name(self.st.spacegroup_hm)
        if self.sg is None:
            raise ValueError(f"The space group of this file is missing or not recognised: '{self.st.spacegroup_hm}'.")
        self.name = self.path.stem
        self.st.change_occupancies_to_crystallographic()
        self._planes = {}
        self._calc = gemmi.StructureFactorCalculatorE(self.st.cell)

    @cached_property
    def B_dir(self) -> np.ndarray:
        return np.array(self.st.cell.orth.mat.tolist()) / 10.0

    @cached_property
    def B_rec(self) -> np.ndarray:
        return np.linalg.inv(self.B_dir).T

    @property
    def is_cubic(self) -> bool:
        return self.sg.crystal_system_str() == "cubic"

    def direction(self, uvw) -> np.ndarray:
        v = self.B_dir @ np.asarray(uvw, float)
        return v / np.linalg.norm(v)

    @cached_property
    def rotations(self) -> list[np.ndarray]:
        """Proper rotations of the Laue class in the Cartesian frame: orientations that Kikuchi geometry cannot tell apart."""
        out = []
        for op in self.sg.operations().sym_ops:
            W = np.array(op.rot) / op.DEN
            R = self.B_dir @ W @ np.linalg.inv(self.B_dir)
            R = R * np.sign(np.linalg.det(R))          # the Laue class adds the inversion
            if not any(np.allclose(R, q, atol=1e-6) for q in out):
                out.append(R)
        return out

    def F(self, hkl) -> float:
        return abs(self._calc.calculate_sf_from_small_structure(self.st, [int(v) for v in hkl]))

    def reflections(self, inv_d_max: float = 12.0, keep_forbidden: bool = False, min_F: float = 0.0) -> list[Reflection]:
        """One entry per plane stack (+-hkl merged), first order only where it exists; higher orders share the normal."""
        n = np.ceil(inv_d_max * np.linalg.norm(self.B_dir, axis=0)).astype(int)
        out = []
        for h in product(*(range(-k, k + 1) for k in n)):
            if h <= (0, 0, 0):
                continue
            q = self.B_rec @ np.array(h, float)
            s = np.linalg.norm(q)
            if s > inv_d_max:
                continue
            f = self.F(h)
            out.append((h, q / s, s, f))
        top = max(o[3] for o in out)
        return sorted((Reflection(h, n_, s, f / top, f / top < 1e-3) for h, n_, s, f in out
                       if f / top >= max(min_F, 0 if keep_forbidden else 1e-3)), key=lambda r: -r.F)

    def band_planes(self, inv_d_max: float = 12.0, min_F: float = 0.02) -> list[Reflection]:
        """Strongest reflection of each plane normal: its edges are the visible band edges in most patterns.
        Computed once, because a large cell has thousands of reflections."""
        key = (inv_d_max, min_F)
        if key not in self._planes:
            best = {}
            for r in self.reflections(inv_d_max, min_F=min_F):
                g = gcd(*r.hkl)
                best.setdefault(tuple(i // g for i in r.hkl), r)
            self._planes[key] = list(best.values())
        return self._planes[key]

    def zone_family(self, uvw) -> list[tuple]:
        """Symmetry-equivalent directions in the Laue class, as lattice indices, both senses."""
        W = np.linalg.inv(self.B_dir)
        out = set()
        for R in self.rotations:
            v = np.rint(W @ R @ self.B_dir @ np.asarray(uvw, float)).astype(int)
            out |= {tuple(int(i) for i in v), tuple(int(-i) for i in v)}
        return sorted(out)

    def low_index_zones(self, n: int = 3) -> list[tuple]:
        return [z for z in product(range(-n, n + 1), repeat=3) if any(z) and gcd(*map(abs, z)) == 1]


def band_half_width(inv_d: float, wavelength_nm: float) -> float:
    """Bragg angle, rad. The full band width is W = 2 asin(lambda / 2d)."""
    return float(np.arcsin(wavelength_nm * inv_d / 2))
