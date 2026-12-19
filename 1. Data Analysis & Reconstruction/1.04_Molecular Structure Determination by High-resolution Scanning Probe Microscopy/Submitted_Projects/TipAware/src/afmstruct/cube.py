"""Reading of Gaussian cube files of density and electrostatic potential.

Own reader, to keep the values as they are in the file (atomic units) and the grid geometry explicit.
`ppafm.io.loadCUBE` (0.4.1) multiplies the values by 27.2114 (hartree → eV), which only makes sense for potential
cubes, and returns the axes in (z, y, x) order.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

BOHR_A = 0.529177210903
HARTREE_EV = 27.211386245988


@dataclass
class Cube:
    data: np.ndarray        # (nx, ny, nz), unidades atómicas tal como vienen en el archivo
    origin_A: np.ndarray    # (3,) posición del primer vóxel
    step_A: np.ndarray      # (3, 3) vector de paso de cada eje (filas)
    numbers: np.ndarray     # (natom,) números atómicos
    positions_A: np.ndarray  # (natom, 3)

    @property
    def voxel_volume_bohr3(self) -> float:
        return float(abs(np.linalg.det(self.step_A / BOHR_A)))

    def integral(self) -> float:
        """Integral sobre la malla (para una densidad: número de electrones)."""
        return float(self.data.sum() * self.voxel_volume_bohr3)

    def axes_A(self):
        """Coordenadas de cada eje si la malla es ortogonal y alineada con x, y, z."""
        if not np.allclose(self.step_A, np.diag(np.diag(self.step_A))):
            raise ValueError("malla no ortogonal")
        return [self.origin_A[i] + self.step_A[i, i] * np.arange(n) for i, n in enumerate(self.data.shape)]


def read_cube(path: str | Path) -> Cube:
    """Lee un cube con cabecera estándar en bohr (número de vóxeles positivo) y un solo campo escalar."""
    with open(path) as f:
        f.readline(); f.readline()
        h = f.readline().split()
        natom, origin = int(h[0]), np.array(h[1:4], float)
        if natom < 0:
            raise ValueError("cube de orbitales (natom < 0): no admitido")
        n, step = [], []
        for _ in range(3):
            p = f.readline().split()
            if int(p[0]) < 0:
                raise ValueError("cube en ångström (n < 0): no admitido")
            n.append(int(p[0])); step.append(p[1:4])
        atoms = np.array([f.readline().split() for _ in range(natom)], float).reshape(natom, 5)
        data = np.array(f.read().split(), float)
    if data.size != np.prod(n):
        raise ValueError(f"{path}: {data.size} valores, se esperaban {np.prod(n)}")
    return Cube(data=data.reshape(n), origin_A=origin * BOHR_A, step_A=np.array(step, float) * BOHR_A,
                numbers=atoms[:, 0].astype(int), positions_A=atoms[:, 2:5] * BOHR_A)
