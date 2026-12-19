import numpy as np
import pytest
from scipy.special import j1

from mic3.audit.measures_probe import fit_power_law, fwhm_halfmax_area


@pytest.mark.parametrize("lam,alpha", [(.04176, .010), (.02508, .025), (.01969, .035)])
def test_sampled_airy(lam, alpha):
    y, x = np.mgrid[-64:64, -64:64]
    u = 2*np.pi*alpha*np.hypot(x, y)*.1/lam
    airy = np.square(np.divide(2*j1(u), u, out=np.ones_like(u), where=u != 0))
    assert fwhm_halfmax_area(airy, .1) == pytest.approx(.5145*lam/alpha, rel=.015)


def test_three_element_power_law():
    z = np.array([6, 14, 79])
    assert fit_power_law(z, z**1.7)["n"] == pytest.approx(1.7)
