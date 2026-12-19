"""Independent checks of the narrow numerical correction batch."""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from afmflow import core, eds_bridge
from afmflow.io import Grid

@pytest.mark.parametrize('dy', [0.0625, -0.0625])
def test_disk_relief_matches_full_grid(dy):
    g = Grid(0., 0., 0.125, dy, 64, 128)
    y, x = np.mgrid[:g.ny, :g.nx]
    h = (np.abs(y - 64) >= 5).astype(float)
    xc, yc = 32 * g.dx, 64 * g.dy
    disk = ((x * g.dx - xc)**2 + (y * g.dy - yc)**2 <= 0.5**2)
    expected = np.ptp(np.percentile(h[disk], [5, 95]))
    assert expected == 1.
    assert core.disk_relief(h, g, xc, yc, 0.5) == pytest.approx(1000 * expected)
    rz, _, inside = core.measure(dict(x_sem_um=xc, y_sem_um=yc, radius_um=0.5), h, {}, g, 0.01)
    assert inside and rz == pytest.approx(expected / 0.01)

@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf])
def test_nonfinite_samples_excluded_from_count_and_sum(invalid):
    g = Grid(0., 0., 1., 1., 8, 8)
    h = np.full((8, 8), 3.); h[0, 0] = invalid
    m = np.ones_like(h, dtype=bool)
    centres = np.array([0.5, 2.5, 4.5, 6.5])
    eds = dict(x_stage_sem_frame=centres, y_stage_sem_frame=centres)
    height, valid, cov = eds_bridge.afm_to_eds_grid(h, m, g, eds, (4, 4), min_coverage=0.75)
    assert valid.all()
    np.testing.assert_allclose(height, 3.)
    expected = np.ones((4, 4)); expected[0, 0] = 0.75
    np.testing.assert_allclose(cov, expected)
