"""Lector de cubos: caso sintético de respuesta exacta y, si existe, el cubo real de fenol."""
from pathlib import Path

import numpy as np
import pytest

from afmstruct.cube import BOHR_A, read_cube

FENOL = Path(__file__).parents[1] / "sims/paquete0/cadena_fenol"


def test_read_cube_roundtrip_with_three_digit_exponents(tmp_path):
    """Gaussiana normalizada a 3 electrones; valores escritos con exponente de tres cifras, como Multiwfn."""
    n, step, a = (24, 20, 22), 0.4, 0.6
    org = np.array([-4.8, -4.0, -4.4])
    ax = [org[i] + step * np.arange(n[i]) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    rho = 3.0 * (a / np.pi) ** 1.5 * np.exp(-a * (X**2 + Y**2 + Z**2)) + 1e-150
    lines = ["prueba", "sintetica", f"1 {org[0]} {org[1]} {org[2]}"]
    lines += [f"{n[i]} " + " ".join(str(step if j == i else 0.0) for j in range(3)) for i in range(3)]
    lines += ["6 6.0 0.5 -0.25 1.0"]
    lines += [" ".join(f"{v:.6E}".replace("E-", "E-0").replace("E+", "E+0") for v in rho.ravel()[i:i + 6])
              for i in range(0, rho.size, 6)]
    p = tmp_path / "g.cub"; p.write_text("\n".join(lines) + "\n")
    c = read_cube(p)
    assert c.data.shape == n and np.allclose(c.data, rho, rtol=1e-6)
    assert np.allclose(c.origin_A, org * BOHR_A) and np.isclose(c.step_A[1, 1], step * BOHR_A)
    assert c.numbers.tolist() == [6] and np.allclose(c.positions_A[0], np.array([0.5, -0.25, 1.0]) * BOHR_A)
    assert abs(c.integral() - 3.0) < 0.01
    assert X[np.unravel_index(c.data.argmax(), n)] == pytest.approx(0.0, abs=step)   # el eje 0 es x


@pytest.mark.skipif(not (FENOL / "density.cub").exists(), reason="cubo de fenol no generado")
def test_fenol_density_integrates_to_electron_count():
    c = read_cube(FENOL / "density.cub")
    assert c.numbers.sum() == 50
    assert 47.5 < c.integral() < 50.5          # faltan los picos nucleares que la malla de 0,2 Å no resuelve
