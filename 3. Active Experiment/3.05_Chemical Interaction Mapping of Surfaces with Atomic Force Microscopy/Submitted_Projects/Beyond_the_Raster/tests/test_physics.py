import numpy as np
import pytest
from scipy.constants import elementary_charge

from afm.physics import weights
from afm.reference import forward_factor
from afm.setup import Instrument

P = Instrument(2080, 28520, 0.4)


@pytest.mark.parametrize("length", [0.47, 1.25, 3.6])
def test_invert_exponential(length):
    # Independent quadrature over phase of one cycle (closest approach z=0).
    theta = np.linspace(0, np.pi, 2001)
    x = P.amplitude * (1 + np.cos(theta))
    force_n = -0.1 * elementary_charge * 1e10 / length * np.exp(-x/length)
    df0 = -P.f0 * np.trapezoid(force_n*np.cos(theta), theta) / (
        np.pi * P.k * P.amplitude * 1e-10)
    np.testing.assert_allclose(df0, -0.1*forward_factor(length, P), rtol=1e-10)
    z = np.linspace(0, 75, 15001)
    h = np.array([0, 0.113, 1.0, 2.0])
    df = df0 * np.exp(-z/length)
    u = -0.1*np.exp(-h/length)
    np.testing.assert_allclose(weights(z, h, P) @ df, u, rtol=0.06)
    np.testing.assert_allclose(weights(z, h, P, force=True) @ df,
                               u*elementary_charge*1e19/length, rtol=0.06)


def test_small_amplitude_and_irregular_mesh():
    p = Instrument(2080, 28520, 0)
    w = weights([0, 0.3, 1.2, 5], [0, 2], p)
    np.testing.assert_allclose(w.sum(axis=1), np.array([25, 9])*p.k/p.f0*1e-20/elementary_charge)
    with pytest.raises(ValueError):
        weights([0, 1, 1], [0], p)
