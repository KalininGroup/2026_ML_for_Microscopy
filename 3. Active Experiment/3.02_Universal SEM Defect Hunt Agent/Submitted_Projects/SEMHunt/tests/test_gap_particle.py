"""The particle in a comb gap, in a synthetic answer frame."""
import numpy as np
from scipy import ndimage as ndi

from semhunt.scope import Frame
from semhunt.solvers import gap_particle as gp

PIX = 0.0135


def frame_with_rim_kink(kink: bool) -> tuple[Frame, tuple[float, float]]:
    """Two finger rims with a dark gap between them, a 0.5 um particle in the gap and, optionally, a kink of the lower
    rim 0.45 um from the particle: a few rim pixels in rows that are otherwise dark."""
    rng = np.random.default_rng(3)
    H, W = 768, 1024
    img = np.full((H, W), 6000.0)
    img[343:347] = 40000.0
    img[412:416] = 40000.0
    if kink:
        img[408:412, 505:519] = 40000.0
    vv, uu = np.mgrid[0:H, 0:W]
    r = np.hypot(uu - 506.0, vv - 378.0)
    img[r <= 18.5] = 16000.0
    img[(r > 15.0) & (r <= 18.5)] = 24000.0
    img = ndi.gaussian_filter(img, 1.0) + rng.normal(0.0, 600.0, (H, W))
    f = Frame(img.astype(np.float32), 0.0, 0.0, PIX, 9187.0)
    return f, tuple(float(q) for q in f.xz(506.0, 378.0))


def test_the_particle_is_measured_when_a_rim_kink_beside_it_is_brighter():
    for kink in (False, True):
        f, (x, z) = frame_with_rim_kink(kink)
        p = gp._measure(f, float(f.xz(512.0, 384.0)[0]), float(f.xz(512.0, 384.0)[1]), 1.6)
        assert p is not None and p["outline"] == 1.0
        assert np.hypot(p["x"] - x, p["z"] - z) < 0.03, (kink, p)
        assert 0.4 < p["d"] < 0.6, (kink, p)
