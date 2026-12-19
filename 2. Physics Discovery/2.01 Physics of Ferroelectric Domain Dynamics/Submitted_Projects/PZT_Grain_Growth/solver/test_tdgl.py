"""Checks of solver/tdgl.c against known results. Run: python solver/test_tdgl.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tdgl_run import run   # noqa: E402

KAPPA, DT = 2.25, 0.04
XI = np.sqrt(KAPPA)          # alpha = L = 1


def wall_position(p):
    """x where the row-averaged profile crosses zero (linear interpolation)."""
    m = p.mean(0)
    i = np.flatnonzero(np.diff(np.sign(m)))[0]
    return i + m[i] / (m[i] - m[i + 1])


def test_wall_velocity():
    """Flat wall, small field: v = 3 xi L E / sqrt(2) (exact for small E in the continuum)."""
    ny, nx = 4, 400
    x = np.arange(nx)
    p0 = np.tile(np.tanh((150 - x) / (np.sqrt(2) * XI)), (ny, 1))   # +1 left, -1 right
    for E in (0.005, 0.02, 0.05):
        steps = 2000
        _, p = run(p0, np.zeros((ny, nx)), np.zeros((ny, nx)), np.full(4, E), steps, DT, kappa=KAPPA, write_p=True)
        pos = [wall_position(q) for q in p]
        v = np.polyfit(np.arange(1, 5) * steps * DT, pos, 1)[0]
        theory = 3 * XI * E / np.sqrt(2)
        print(f"wall velocity E = {E}: {v:.5f} px per time, theory {theory:.5f}, ratio {v / theory:.3f}")
        assert abs(v / theory - 1) < 0.1


def test_coercive_field():
    """Uniform p = -1 switches only above E_c = 2 alpha / (3 sqrt 3) = 0.385."""
    p0 = -np.ones((8, 8))
    z = np.zeros((8, 8))
    for E, flips in ((0.37, False), (0.40, True)):
        s = run(p0, z, z, [E], 20000, DT, kappa=KAPPA)
        print(f"uniform state, E = {E}: switched {bool(s[-1].all())}")
        assert bool(s[-1].all()) == flips and (s[-1].all() or not s[-1].any())


def test_boundary_blocks_wall():
    """Wall in the left grain runs to the boundary and stops; the right grain stays -1."""
    ny, nx = 6, 200
    x = np.arange(nx)
    gb = np.zeros((ny, nx), np.uint8)
    gb[:, 120:123] = 1
    p0 = np.tile(np.where(x < 40, 1.0, -1.0), (ny, 1))
    s = run(p0, gb, np.zeros((ny, nx)), [0.2] * 5, 3000, DT, kappa=KAPPA)
    left, right = s[-1][:, :120].mean(), s[-1][:, 123:].mean()
    print(f"boundary: left grain favored {left:.2f}, right grain favored {right:.2f}")
    assert left == 1 and right == 0
    s = run(p0, np.zeros((ny, nx), np.uint8), np.zeros((ny, nx)), [0.2] * 5, 3000, DT, kappa=KAPPA)
    print(f"same without boundary: favored {s[-1].mean():.2f}")
    assert s[-1].mean() == 1


def test_well_depth():
    """With a = 2 the coercive field doubles (2 alpha a / (3 sqrt 3) = 0.770)."""
    p0, z = -np.ones((8, 8)), np.zeros((8, 8))
    for E, flips in ((0.74, False), (0.80, True)):
        s = run(p0, z, z, [E], 20000, DT, kappa=KAPPA, a=np.full((8, 8), 2.0))
        print(f"a = 2, E = {E}: switched {bool(s[-1].all())}")
        assert bool(s[-1].all()) == flips


def test_field_factor():
    """m = 0.5 halves the field: at E = 0.74 the m = 1 half switches (0.74 > E_c = 0.385),
    the m = 0.5 half does not (0.37 < E_c). A boundary keeps the halves apart."""
    p0, z = -np.ones((8, 16)), np.zeros((8, 16))
    gb = np.zeros((8, 16), np.uint8)
    gb[:, 7:9] = 1
    m = np.ones((8, 16))
    m[:, 9:] = 0.5
    s = run(p0, gb, z, [0.74], 20000, DT, kappa=KAPPA, m=m)
    left, right = s[-1][:, :7].mean(), s[-1][:, 9:].mean()
    print(f"field factor: m = 1 half favored {left:.2f}, m = 0.5 half favored {right:.2f}")
    assert left == 1 and right == 0


def test_thermal_variance():
    """Uncoupled pixels near p = 1: mean square of p - <p> against the Boltzmann average of exp(-f / theta)."""
    z = np.zeros((100, 100))
    q = np.linspace(0.0, 2.0, 20001)
    for theta in (0.01, 0.03):
        _, p = run(np.ones((100, 100)), z, z, np.zeros(20), 500, 0.01, kappa=0.0, write_p=True, theta=theta, seed=1)
        w = np.exp(-(-q ** 2 / 2 + q ** 4 / 4 + 0.25) / theta)
        mean = np.sum(q * w) / np.sum(w)
        var = np.sum((q - mean) ** 2 * w) / np.sum(w)
        x = p[5:][p[5:] > 0]
        print(f"thermal noise, theta = {theta}: variance {x.var():.5f}, Boltzmann {var:.5f}")
        assert abs(x.var() / var - 1) < 0.05


def test_thermal_creep():
    """A wall held by pinning at zero temperature moves on with noise, and no domain forms away from it."""
    from scipy.ndimage import gaussian_filter
    ny, nx = 128, 256
    w = gaussian_filter(np.random.default_rng(0).standard_normal((ny, nx)), 2)
    a = np.exp(0.6 * np.clip(w / w.std(), -3, 3))
    p0 = np.tile(np.where(np.arange(nx) < 60, 1.0, -1.0), (ny, 1))
    z = np.zeros((ny, nx))
    gain = []
    for theta in (0.0, 0.1):
        s = run(p0, z, z, [0.03] * 8, 5000, 0.02, kappa=KAPPA, a=a, theta=theta, seed=2)
        gain.append((s[-1].mean() - s[3].mean()) * nx)
        print(f"pinned wall, theta = {theta}: advance in the last four frames {gain[-1]:.2f} px, far region favored {s[-1][:, 200:].mean():.4f}")
        assert s[-1][:, 200:].mean() < 1e-3
    assert abs(gain[0]) < 0.05 and gain[1] > 0.5


if __name__ == "__main__":
    test_wall_velocity()
    test_coercive_field()
    test_boundary_blocks_wall()
    test_well_depth()
    test_field_factor()
    test_thermal_variance()
    test_thermal_creep()
    print("all checks passed")
