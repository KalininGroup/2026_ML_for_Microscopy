import numpy as np
from scipy import ndimage

from molgenesis.preprocessing.alignment import align_stack
from molgenesis.preprocessing.noise import estimate_noise
from molgenesis.validation.compare import compare

N = 160


def blobs(points, size=N, width=3.0):
    """Toy 'molecule': Gaussian blobs at atom positions (pixels, relative to centre)."""
    yy, xx = np.mgrid[:size, :size] - size / 2
    img = np.zeros((size, size))
    for y, x in points:
        img += np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * width ** 2))
    return img


CORE = [(r * np.sin(t), r * np.cos(t)) for r in (12, 24) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]
SIDE_GROUP = [(0, 38)]  # one extra feature at the edge


def test_alignment_recovers_drift():
    rng = np.random.default_rng(1)
    true = np.cumsum(rng.uniform(-1.5, 1.5, (8, 2)), axis=0)
    true -= true[0]
    base = blobs(CORE)
    # contrast changes with height, as in a real stack
    frames = [ndimage.shift(base * (1 + 0.1 * i), -s) + rng.normal(0, 0.02, base.shape)
              for i, s in enumerate(true)]
    _, shifts = align_stack(frames)
    assert np.abs(shifts - true).max() < 0.15


def test_noise_estimate():
    rng = np.random.default_rng(2)
    img = blobs(CORE) + 0.05 * np.linspace(-1, 1, N)[None, :]  # tilted background
    sigma = 0.03
    est = estimate_noise(img + rng.normal(0, sigma, img.shape))
    assert abs(est / sigma - 1) < 0.05


def test_compare_prefers_true_side_group():
    rng = np.random.default_rng(3)
    sigma = 0.05
    truth = blobs(CORE + SIDE_GROUP)
    exp = 3.0 * ndimage.shift(ndimage.rotate(truth, 30, reshape=False, order=1), (4, -3)) \
        + 0.5 + rng.normal(0, sigma, truth.shape)
    good = compare(blobs(CORE + SIDE_GROUP), exp, sigma)
    bad = compare(blobs(CORE), exp, sigma)
    assert good.chi2_red < 1.5          # explains the data down to the noise
    assert bad.chi2_red > 2 * good.chi2_red
    assert abs(good.gain - 3.0) < 0.2


def test_edge_sites_finds_corners_and_ranks_brightness():
    from scipy import ndimage
    from skimage.draw import polygon
    from molgenesis.preprocessing.sites import (find_sites, foreground, outline_radius,
                                                site_brightness)
    rng = np.random.default_rng(3)
    yy, xx = np.indices((121, 121))
    corners = [(25, 60), (90, 25), (90, 95)]
    amp = [1.0, 2.0, 3.0]
    body = np.zeros((121, 121))
    body[polygon([c[0] for c in corners], [c[1] for c in corners])] = 1.0
    body = ndimage.gaussian_filter(body, 2)
    stack = []
    for h in range(4):
        f = 0.15 * rng.standard_normal((121, 121)) + 0.8 * body
        for (cy, cx), a in zip(corners, amp):
            f += a * (1 + 0.2 * h) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 3.0 ** 2))
        stack.append(f)
    stack = np.stack(stack)
    centre, R = outline_radius(foreground(stack))
    angles, _ = find_sites(R, n_sites=3)
    assert len(angles) == 3
    sites, core, noise, _ = site_brightness(stack, centre, R, angles)
    cy, cx = centre
    corner_angle = [np.arctan2(c[0] - cy, c[1] - cx) for c in corners]
    # match each found site to its nearest true corner, then brightness order must follow amp
    match = [int(np.argmin(np.abs((corner_angle - a + np.pi) % (2 * np.pi) - np.pi))) for a in angles]
    assert sorted(match) == [0, 1, 2]
    assert list(np.argsort(sites[0])) == list(np.argsort(np.array(amp)[match]))
    assert (sites[-1] > sites[0]).all()


def test_bright_sites_on_round_outline():
    from molgenesis.preprocessing.sites import find_bright_sites, foreground, outline_radius
    rng = np.random.default_rng(5)
    yy, xx = np.indices((121, 121))
    centre = (60, 60)
    spots = [(30, 60), (80, 35), (80, 85)]
    body = np.exp(-((yy - 60) ** 2 + (xx - 60) ** 2) / (2 * 30 ** 2))
    stack = []
    for h in range(3):
        f = 0.1 * rng.standard_normal((121, 121)) + body
        for (cy, cx) in spots:
            f += 1.5 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 4 ** 2))
        stack.append(f)
    stack = np.stack(stack)
    c, R = outline_radius(foreground(stack))
    angles, _ = find_bright_sites(stack, c, R, 3)
    true = [np.arctan2(s[0] - c[0], s[1] - c[1]) for s in spots]
    for t in true:
        assert np.min(np.abs((angles - t + np.pi) % (2 * np.pi) - np.pi)) < np.radians(10)


def test_frame_number_uses_scan_number():
    from molgenesis.preprocessing.loading import frame_number
    assert frame_number("Au111-COR-TOAT182-Xp-McBSP-FreqXLogr8.png") == 182
    assert frame_number("Au111-TOAT-CL-2BR411-Xp-McBSP-FreqXLogr.png") == 411
