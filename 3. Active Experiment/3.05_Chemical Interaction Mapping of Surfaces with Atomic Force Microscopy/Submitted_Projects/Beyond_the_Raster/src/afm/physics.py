"""Sader & Jarvis (2004), Eqs. 9–10, exact panel quadrature for linear Δf."""
import numpy as np
from scipy.constants import elementary_charge


def weights(z, heights, probe, *, force=False):
    """Map Hz on knots z (Å) to eV or nN at arbitrary in-range heights (Å).

    Integrate the singular term analytically, including a partial first
    interval. Beyond the last knot Δf is zero (a jump for the force).
    """
    z = np.asarray(z, float)
    heights = np.atleast_1d(heights)
    if (z.ndim != 1 or len(z) < 2 or not np.all(np.diff(z) > 0)
            or not np.all((z[0] <= heights) & (heights < z[-1]))):
        raise ValueError("Need increasing knots and heights in [zmin,zmax)")
    a = probe.amplitude
    c = a**1.5 / np.sqrt(2)
    s = z[None, :] - heights[:, None]
    lo, hi = np.maximum(s[:, :-1], 0), np.maximum(s[:, 1:], 0)
    dz = np.diff(z)
    w = np.zeros_like(s)
    terms = ([(0, 1), (-0.5, np.sqrt(a/np.pi)/8)] if force else
             [(1, 1), (0.5, np.sqrt(a/np.pi)/4), (-0.5, c)])
    for power, coeff in terms:
        area = coeff * (hi**(power+1) - lo**(power+1)) / (power+1)
        moment = coeff * (hi**(power+2) - lo**(power+2)) / (power+2)
        right = (moment - s[:, :-1]*area) / dz
        w[:, :-1] += area - right
        w[:, 1:] += right
    if force:
        slope = 2*c*(np.sqrt(hi) - np.sqrt(lo))/dz
        w[:, :-1] += slope
        w[:, 1:] -= slope
        w[:, -1] += c/np.sqrt(s[:, -1])
    scale = 0.1 if force else 1e-20/elementary_charge
    return w * (2 * probe.k / probe.f0) * scale
