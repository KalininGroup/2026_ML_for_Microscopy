"""Corrector-ronch measurement: offline physics checks + one twin run (training seed, never 1-20)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tem_align", REPO / "submissions" / "tem_align.py")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)


def _chi_geom(p, x, y):
    """Geometric aberration function (Angstrom) in TEM-view's convention, p in knob units."""
    a = p * sub._UNIT
    z = x + 1j * y
    r2 = x * x + y * y
    return (0.5 * a[0] * r2 + 0.5 * (a[1] * (x * x - y * y) + a[2] * 2 * x * y)
            + r2 * (a[3] * x + a[4] * y) + (a[5] * (z ** 3).real + a[6] * (z ** 3).imag) / 3
            + 0.25 * a[7] * r2 * r2 + 0.25 * (a[8] * (z ** 4).real + a[9] * (z ** 4).imag))


def test_hessian_basis_matches_finite_differences():
    rng = np.random.default_rng(0)
    p = rng.normal(size=10) * np.array([20, 50, 50, 1000, 1000, 1000, 1000, 30, 5, 5])
    x = rng.uniform(-0.03, 0.03, 50); y = rng.uniform(-0.03, 0.03, 50)
    h = 1e-5
    f = lambda dx, dy: _chi_geom(p, x + dx, y + dy)
    hxx = (f(h, 0) - 2 * f(0, 0) + f(-h, 0)) / h ** 2
    hyy = (f(0, h) - 2 * f(0, 0) + f(0, -h)) / h ** 2
    hxy = (f(h, h) - f(h, -h) - f(-h, h) + f(-h, -h)) / (4 * h * h)
    got = sub._hess_basis(x, y) @ p
    np.testing.assert_allclose(got, np.concatenate([hxx, hxy, hyy]), rtol=1e-3, atol=1e-2 * np.abs(got).max())


def test_knob_vector_round_trip():
    for n in (1, 2, 3, 4):
        mag, deg = sub._to_knob(3.0, -4.0, n)
        t = math.radians(deg * n)
        assert abs(mag * math.cos(t) - 3.0) < 1e-9 and abs(mag * math.sin(t) + 4.0) < 1e-9


@pytest.mark.twin
def test_corrector_reaches_aligned_on_training_seed():
    if not (REPO / "vendor" / "TEM-view" / "js" / "sim.js").exists():
        pytest.skip("TEM-view twin not vendored (see WP02)")
    sys.path.insert(0, str(REPO / "vendor" / "TEM-view-hackathon-2026" / "kit"))
    import temview_kit as tk

    tem = tk.connect()
    try:
        tem.set(kV=200)
        info = tem.challenge("corrector-ronch", seed=1301)
        sub.align(tem, {"id": "corrector-ronch", "target": info["target"], "task": "", "budget": 150})
        assert tem.score()["score"] >= 75
        tem.end_challenge()
    finally:
        tem.close()
