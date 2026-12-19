"""The etched patch as the darkest square of the lens (``_metalens.find_dark_square``, ``fit_dark_square``):
synthetic frames with zone rings as dark as the page draws them (0.36 of the way from the patch to the lens)."""
import math

import numpy as np
from scipy import ndimage as ndi

from semhunt.scope import Frame
from semhunt.solvers import _metalens as ml

PATCH, TROUGH, LENS, BG = 27600.0, 29400.0, 32700.0, 25800.0


def _scene(pix, center_xz, side, ang_deg, lens_xz=(0.0, 0.0), lens_r=180.0, blur_px=0.8, noise=1000.0, seed=0, ring=6.0):
    """A frame (1024 x 768) centered on (0, 0) with the raster rotated by ang_deg: lens with rings, patch, noise."""
    rng = np.random.default_rng(seed)
    H, W = 768, 1024
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    du, dv = (uu - (W / 2 - 0.5)) * pix, (vv - (H / 2 - 0.5)) * pix
    a = math.radians(ang_deg)
    x, z = math.cos(a) * du + math.sin(a) * dv, -math.sin(a) * du + math.cos(a) * dv      # specimen coordinates
    r = np.hypot(x - lens_xz[0], z - lens_xz[1])
    img = np.where(r < lens_r, LENS - (LENS - TROUGH) * (0.5 + 0.5 * np.cos(2 * np.pi * r / ring)) * np.exp(-r / 60.0), BG)
    inside = (np.abs(x - center_xz[0]) < side / 2) & (np.abs(z - center_xz[1]) < side / 2)
    img = np.where(inside, PATCH, img)
    img = ndi.gaussian_filter(img, blur_px) + rng.normal(0, noise, img.shape)
    return Frame(img.astype(np.float32), 0.0, 0.0, pix, 1000.0)


def _back(f, ft, ang_deg):
    a = math.radians(ang_deg)
    du, dv = ft["u"] - f.cu, ft["v"] - f.cv
    return (math.cos(a) * du + math.sin(a) * dv) * f.pix, (-math.sin(a) * du + math.cos(a) * dv) * f.pix


def test_patch_among_wide_rings_is_found_in_the_lens_frame():
    f = _scene(0.5, (22.3, 31.7), 45.0, 0.0, lens_r=178.0, blur_px=1.0, noise=1300.0)
    c = ml.find_dark_square(f, {"x": 0.0, "z": 0.0, "r": 178.0})
    assert c and abs(c[0]["x"] - 22.3) < 0.5 and abs(c[0]["z"] - 31.7) < 0.5 and 42.0 < c[0]["side"] < 46.0


def test_no_square_no_candidate():
    f = _scene(0.5, (400.0, 400.0), 45.0, 0.0, lens_r=178.0)       # the patch is outside the frame
    assert ml.find_dark_square(f, {"x": 0.0, "z": 0.0, "r": 178.0}) == []


def test_center_and_side_in_a_rotated_close_up():
    for k, (cx, cz, side, lens) in enumerate([(1.37, -2.11, 45.0, (-17.0, -25.0)), (-0.4, 0.9, 30.0, (30.0, 0.0)), (2.2, 2.9, 50.0, (0.0, 40.0))]):
        f = _scene(0.1205, (cx, cz), side, 22.5, lens_xz=lens, seed=k)
        ft = ml.fit_dark_square(f, math.radians(22.5))
        assert ft is not None and ft["snapped"] and abs(ft["side_um"] - side) < 1e-6
        x, z = _back(f, ft, 22.5)
        assert math.hypot(x - cx, z - cz) < 0.03, (k, x - cx, z - cz)


def test_an_edge_hidden_by_dust_does_not_pull_the_center():
    f = _scene(0.1205, (0.6, -0.8), 40.0, 22.5, lens_xz=(60.0, 10.0), seed=5)
    # a bright blob over the middle of one edge (specimen x = center + side / 2)
    a = math.radians(22.5)
    x, z = 0.6 + 20.0, -0.8
    u, v = f.cu + (math.cos(a) * x - math.sin(a) * z) / f.pix, f.cv + (math.sin(a) * x + math.cos(a) * z) / f.pix
    vv, uu = np.mgrid[0:768, 0:1024]
    f.img[np.hypot(uu - u, vv - v) < 45] = LENS
    ft = ml.fit_dark_square(f, a)
    assert ft is not None
    x, z = _back(f, ft, 22.5)
    assert math.hypot(x - 0.6, z + 0.8) < 0.05


def test_nothing_dark_no_fit():
    f = _scene(0.1205, (400.0, 0.0), 40.0, 22.5, lens_xz=(60.0, 10.0))
    assert ml.fit_dark_square(f, math.radians(22.5)) is None
