import numpy as np
from scipy import ndimage

from molgenesis.validation.compare import compare
from molgenesis.validation.confidence import confidence, surrogate_noise

N = 96
SIGMA = 0.05
ANGLES = np.arange(0, 360, 30.0)


def blobs(points, amp, size=N, width=3.0):
    yy, xx = np.mgrid[:size, :size] - size / 2
    img = np.zeros((size, size))
    for (y, x), a in zip(points, amp):
        img += a * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * width ** 2))
    return img


CORE = [(r * np.sin(t), r * np.cos(t)) for r in (10, 20) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]
WITH = blobs(CORE + [(0, 31)], [1] * 12 + [0.04])   # core plus one faint edge feature
WITHOUT = blobs(CORE, [1] * 12)


def line_noise(rng):
    """Scan-line offsets plus white noise, scaled to SIGMA per pixel."""
    x = 0.6 * rng.normal(0, 1, (N, N)) + rng.normal(0, 1, (N, 1)) * np.ones((1, N))
    return SIGMA * x / x.std()


def test_white_noise_figure_matches_textbook_ratio():
    rng = np.random.default_rng(0)
    exp = 3.0 * WITH + 0.5 + rng.normal(0, SIGMA, WITH.shape)
    a, b = compare(WITH, exp, SIGMA, angles=[0.0], allow_mirror=False), compare(WITHOUT, exp, SIGMA, angles=[0.0], allow_mirror=False)
    c = confidence(a, b, SIGMA)
    expected = exp.size * (b.chi2_red - a.chi2_red) / 2          # log likelihood ratio for independent pixels
    assert abs(c.log_odds_white - expected) < 1e-6 * max(1.0, abs(expected))
    assert 0.5 < c.inflation < 2.0                                # white noise: no correction needed


def test_correlated_noise_lowers_confidence():
    rng = np.random.default_rng(1)
    exp = 3.0 * WITHOUT + 0.5 + line_noise(rng)
    a, b = compare(WITH, exp, SIGMA, angles=ANGLES), compare(WITHOUT, exp, SIGMA, angles=ANGLES)
    c = confidence(a, b, SIGMA)
    assert c.inflation > 3.0                                      # independent-pixel variance is several times too small
    assert abs(c.log_odds) < abs(c.log_odds_white)


def test_surrogate_noise_keeps_line_structure():
    rng = np.random.default_rng(2)
    real = line_noise(rng)
    fake = surrogate_noise(real, rng)
    row_share = lambda x: x.mean(axis=1).var() / x.var()          # share of variance carried by row offsets
    assert abs(fake.std() / real.std() - 1) < 0.15
    assert row_share(fake) > 0.5 * row_share(real) > 0.2
