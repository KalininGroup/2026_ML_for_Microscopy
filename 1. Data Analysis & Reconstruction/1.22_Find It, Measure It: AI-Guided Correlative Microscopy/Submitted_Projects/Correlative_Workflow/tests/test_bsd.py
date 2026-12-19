import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.imaging import band_pass
from find_it_measure_it.core import Channel, Scene
from find_it_measure_it.sensors.bsd import wiener_height_fc, calibrate_G, radial_density, slopes, band_variance
from synthetic_cases import fc, surface

G_TRUE = np.array([[1.29, 0.10], [-0.05, -0.61]])
PX_NM = 27.87
MUS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)


def synthetic_signals(r2, seed):
    """The case c by the direct BSD model: s = G · ∇h + 1 px correlated noise."""
    rng = np.random.default_rng(seed)
    h = surface(rng, "full")
    gy, gx = np.gradient(h, PX_NM)
    clean = np.einsum("ij,jyx->iyx", G_TRUE, np.stack([gx, gy]))
    noise = np.stack([ndi.gaussian_filter(rng.standard_normal(h.shape), 1.0) for _ in range(2)])
    noise *= (clean.std(axis=(1, 2)) * np.sqrt(1 / r2 - 1) / noise.std(axis=(1, 2)))[:, None, None]
    return h, clean + noise


def without_plan(e):
    yy, xx = np.mgrid[: e.shape[0], : e.shape[1]]
    A = np.c_[np.ones(e.size), xx.ravel(), yy.ravel()]
    return e - (A @ np.linalg.lstsq(A, e.ravel(), rcond=None)[0]).reshape(e.shape)


def interior(shape, edge=20):
    m = np.zeros(shape, bool)
    m[edge:-edge, edge:-edge] = True
    return m


def case_wiener(seed=0):
    """Build a synthetic case with SNR=0.5 and return height, signals, G, Wiener height and variance."""
    h, s = synthetic_signals(0.5, seed)
    everywhere = np.ones(h.shape, bool)
    G, resid = calibrate_G(s, h, everywhere, PX_NM)
    hw, V = wiener_height_fc(
        s, everywhere, G, PX_NM, radial_density(resid, everywhere), radial_density((h - h.mean())[None], everywhere)
    )
    return h, s, G, hw, V


def test_slopes_follow_the_convention():
    q = {"bsd_ne": 4.0, "bsd_nw": 1.0, "bsd_se": 2.0, "bsd_sw": 3.0}
    channels = {
        n: Channel(n, np.full((3, 3), v), np.ones((3, 3), bool), (0.03, 0.03), "a.u.", {}) for n, v in q.items()
    }
    channels["bsd_ne"].data[0, 0] = np.nan
    s, m = slopes(Scene("t", channels, {}, []))
    assert s[:, 1, 1] == pytest.approx([0.4, 0.2]) and not m[0, 0] and m[1:, 1:].all()


def test_calibrate_G_recovers_the_matrix():
    _, _, G, _, _ = case_wiener()
    assert np.abs(G - G_TRUE).max() < 0.07  # measured on 16/12: 0.041


def test_wiener_beats_fourier_with_tikhonov():
    h, s, G, hw, _ = case_wiener()
    g = np.linalg.solve(G, s.reshape(2, -1)).reshape(s.shape) * PX_NM  # slope per pixel, as fc expects
    m = interior(h.shape)
    rms = lambda a: np.sqrt(np.mean(without_plan(a - h)[m] ** 2))
    assert rms(hw) <= 0.92 * min(rms(fc(g[0], g[1], mu)) for mu in MUS)  # measured: 0.82


@pytest.mark.parametrize("s1, s2, limit", [(1, 4, (0.7, 1.4)), (4, 12, (0.7, 1.4)), (12, 40, (0.5, 2.0))])
def test_predicted_variance_by_band(s1, s2, limit):
    h, _, _, hw, V = case_wiener()
    e = band_pass(without_plan(hw - h), np.ones(h.shape, bool), s1, s2)
    ratio = np.mean(e[interior(h.shape)] ** 2) / band_variance(V, s1, s2)
    assert limit[0] <= ratio <= limit[1]  # measured: 1.03; 0.91; 0.78


def test_calibrate_G_with_height_outside_the_coverage():
    h, s = synthetic_signals(0.5, 0)
    m = np.ones(h.shape, bool)
    m[:, :40] = False  # AFM does not cover: NaN, no false step in the gradient
    G, resid = calibrate_G(s, np.where(m, h, np.nan), m, PX_NM)
    assert np.abs(G - G_TRUE).max() < 0.07 and np.isfinite(resid).all() and not resid[:, :, :41].any()


def test_mean_removed_inside_the_mask():
    h, s, G, _, _ = case_wiener()
    m = interior(h.shape, edge=40)
    everywhere = np.ones(h.shape, bool)
    Sn, Sh = radial_density(calibrate_G(s, h, everywhere, PX_NM)[1], everywhere), radial_density(h[None], everywhere)
    a, _ = wiener_height_fc(s, m, G, PX_NM, Sn, Sh)
    b, _ = wiener_height_fc(s + 0.3, m, G, PX_NM, Sn, Sh)  # the constant offset of the quadrants is not relief
    assert np.abs(a - b).max() < 1e-9 * np.abs(a).max()
    assert radial_density(h[None] + 5.0, m) == pytest.approx(radial_density(h[None], m))
