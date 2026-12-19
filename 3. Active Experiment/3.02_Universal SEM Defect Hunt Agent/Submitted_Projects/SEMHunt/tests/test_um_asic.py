"""The estimators of solvers/um_asic.py on synthetic frames: no simulator needed."""
import math

import numpy as np
from scipy import ndimage as ndi

from semhunt.solvers import um_asic as U


def _grating_frame(width_px: float, pitch_px: float, blur_px: float, angle_deg: float = 2.0, shape=(768, 1024), noise=300.0, seed=0):
    """Lines along the rows, turned by ``angle_deg``, blurred by a disc and sampled at pixel centers."""
    rng = np.random.default_rng(seed)
    H, W = shape
    over = 4                                                    # the scene on a finer grid, then block means
    v = (np.arange(H * over) + 0.5) / over - 0.5
    u = (np.arange(W * over) + 0.5) / over - 0.5
    c = (v[:, None] - math.tan(math.radians(angle_deg)) * (u[None, :] - (W / 2 - 0.5))) * math.cos(math.radians(angle_deg))
    scene = 17000.0 + 9000.0 * (((c - 3.3) % pitch_px) < width_px)
    scene = ndi.gaussian_filter(scene, blur_px * over)
    img = scene.reshape(H, over, W, over).mean(axis=(1, 3))
    return img + rng.normal(0.0, noise, img.shape)


def test_width_and_pitch_of_a_slanted_grating_are_continuous():
    # widths that are no multiple of a pixel or of the quarter-pixel bins
    for width, pitch in ((11.37, 27.9), (14.81, 31.3), (23.5, 40.2)):
        img = _grating_frame(width, pitch, blur_px=0.6)
        slope, gain = U.slant_of(img, math.radians(2.0))
        assert slope > 0 and gain > 5
        prof, _ = U.across(img, slope)
        pix = 0.0124
        g = U.grating(prof, pix / math.sqrt(1 + slope * slope) / 4.0, pix, (0.5 * width * pix, 2 * width * pix))
        assert g is not None and g["n"] >= 10
        assert abs(g["w"] / pix - width) < 0.03, (width, g["w"] / pix)
        assert abs(g["pitch"] / pix - pitch) < 0.01, (pitch, g["pitch"] / pix)


def test_lines_along_the_columns_are_read_from_the_transposed_frame():
    img = _grating_frame(12.6, 30.4, blur_px=0.6).T

    class F:
        pass
    f = F()
    f.img, f.pix = np.ascontiguousarray(img), 0.02
    g = U.lines_in(f, "z", (0.14, 0.40))
    assert g is not None and abs(g["w"] / f.pix - 12.6) < 0.03


def test_step_balance_places_a_step_on_sloping_ground():
    rng = np.random.default_rng(1)
    x = np.arange(-6.0, 6.0, 0.03)
    for e in (-0.21, 0.0, 0.137):
        t = x - e
        ground = 25000 + 300 * t
        y = np.where(t < 0, ground, ground + 9000 + 900 * t)
        y = ndi.gaussian_filter1d(y, 0.08 / 0.03) + rng.normal(0, 150, len(x))
        fit = U.step_balance(x, y, 0.1)
        assert fit is not None and abs(fit["e"] - e) < 0.02, (e, fit)


def test_pad_edges_of_a_buried_square():
    """A square with a bright border under 'passivation' and a brighter, mottled opening 4 um inside it."""
    rng = np.random.default_rng(2)
    H, W, pix, side = 768, 1024, 0.125, 71.3
    ang = math.radians(2.0)
    v, u = np.mgrid[0:H, 0:W].astype(float)
    du, dv = (u - (W / 2 - 0.5)) * pix, (v - (H / 2 - 0.5)) * pix
    # edges along the rows slant with +tan, edges along the columns with -tan (as the instrument's turned scan gives)
    a = (dv - math.tan(ang) * du) * math.cos(ang)
    b = (du + math.tan(ang) * dv) * math.cos(ang)
    r = np.maximum(np.abs(a), np.abs(b))
    img = 25000.0 + 10000.0 * (r < side / 2) + 8000.0 * (r < side / 2 - 4.0)
    img = ndi.gaussian_filter(img, 0.8) + rng.normal(0, 1200, img.shape)
    t = math.tan(ang)
    E = U.pad_edges(img, pix, t, -t, W / 2 - 0.5, H / 2 - 0.5, side - 1.6)
    for axis in ("x", "z"):
        assert abs(E[axis]["hi"]["e"] - E[axis]["lo"]["e"] - side) < 0.05, E[axis]
        assert max(np.ptp(E[axis][k]["each"]) for k in ("lo", "hi")) < 0.2
    # the other slant does not line the stretches of an edge up
    E2 = U.pad_edges(img, pix, -t, t, W / 2 - 0.5, H / 2 - 0.5, side - 1.6)
    spread = [np.ptp(E2[a_][k]["each"]) for a_ in ("x", "z") for k in ("lo", "hi") if k in E2[a_] and len(E2[a_][k]["each"]) > 1]
    assert not spread or np.mean(spread) > 1.0


def test_solve_table_holds_the_five_keys():
    assert set(U.SOLVE) == {"asic-pad", "asic-m1-width", "asic-m2-width", "asic-m3-width", "asic-m4-width"}
