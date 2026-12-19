import numpy as np
import pytest
from scipy import ndimage

from corrscope import register

pytestmark = pytest.mark.smoke


def surface(n=240, seed=0):
    return ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), 6) * 50


def quadrants_from(z, noise=0.0, seed=1):
    gy, gx = np.gradient(z)
    rng = np.random.default_rng(seed)
    dirs = {"a": (1, 1), "b": (-1, 1), "c": (-1, -1), "d": (1, -1)}
    return {k: 1.0 + 0.2 * (ux * gx + uy * gy) + noise * rng.normal(size=z.shape) for k, (ux, uy) in dirs.items()}


def test_search_recovers_a_known_shift_and_the_quadrant_directions():
    z = surface()
    q = quadrants_from(z, noise=0.01)
    afm = register.shift_map(z, 8, -12)          # AFM map displaced by (8, -12) pixels
    afm[:30], afm[-30:], afm[:, :30], afm[:, -30:] = np.nan, np.nan, np.nan, np.nan
    out = register.slope_shift_search(afm, q, step=4, max_shift=8)
    assert out["best_shift_dy_dx_px"] == [-8, 12]  # the correction undoes the displacement
    assert out["r2_at_best"] > 5 * max(out["median_r2"], 0.01)
    assert abs(out["quadrant_response_angle_deg"]["a"] - 45) < 10


def test_place_maps_a_sub_frame_onto_the_right_pixels():
    afm = np.arange(100.0).reshape(10, 10)
    sem_extent = {"xStart": 0, "xEnd": 40, "yStart": 0, "yEnd": 40}
    afm_extent = {"xStart": 10, "xEnd": 30, "yStart": 20, "yEnd": 40}
    out = register.place(afm, afm_extent, (40, 40), sem_extent)
    assert np.isnan(out[5, 20]) and np.isnan(out[30, 5])
    assert np.isfinite(out[30, 20])
    assert out[38, 28] > out[22, 12]


def test_regression_search_recovers_a_shift_between_two_channels():
    z = surface(n=120, seed=2)
    gy, gx = np.gradient(z)
    other = 2.0 * gx - gy + 0.05 * np.random.default_rng(3).normal(size=z.shape)  # a channel that sees slope
    moved = [register.shift_map(g, 5, -7) for g in (gx, gy)]                       # NaN where shifted in
    out = register.regression_shift_search(moved, [other], max_shift=10)
    assert out["best_shift_dy_dx"] == [-5, 7]
    assert out["r2_at_best"] > 0.9 and out["highest_r2_elsewhere"] < out["r2_at_best"]


def test_regression_search_finds_nothing_in_unrelated_channels():
    rng = np.random.default_rng(4)
    out = register.regression_shift_search([rng.normal(size=(80, 80))], [rng.normal(size=(80, 80))], max_shift=4)
    assert out["r2_at_best"] < 0.02


def test_scale_by_block_finds_a_scale_that_differs_between_parts():
    z = surface()
    pred = 1.5 * z
    pred[:, 120:] = 3.0 * z[:, 120:]                 # the right half is twice as tall again
    valid = np.ones(z.shape, dtype=bool)
    valid[:120, :120] = False                        # one block without data is left out
    rows = register.scale_by_block(pred, z, valid, blocks=2)
    assert [(r["block_row"], r["block_col"]) for r in rows] == [(0, 1), (1, 0), (1, 1)]
    assert [r["best_scale_afm_per_pred"] for r in rows] == [0.3333, 0.6667, 0.3333]
    assert all(r["pearson_r"] == 1.0 for r in rows)


def test_similarity_search_recovers_a_known_rotation_and_scale():
    z = surface(n=240, seed=5)
    q = quadrants_from(z, noise=0.01)
    afm = register.similarity(z, -2.0, 1 / 1.04)       # the AFM map as a turned and shrunk copy of the truth
    afm[:30], afm[-30:], afm[:, :30], afm[:, -30:] = np.nan, np.nan, np.nan, np.nan
    out = register.slope_similarity_search(afm, q, angles=[-2.0, 0.0, 2.0, 4.0], scales=[0.96, 1.0, 1.04, 1.08],
                                           centre=(119.5, 119.5), step=4, max_shift=2)
    assert (out["best_angle_deg"], out["best_scale"]) == (2.0, 1.04) and not out["best_on_border"]
    assert out["r2_at_best"] > out["r2_translation_only"] + 0.05


def test_similarity_search_finds_no_change_where_there_is_none_and_keeps_the_centre():
    z = surface(n=240, seed=6)
    afm = z.copy()
    afm[:30], afm[-30:], afm[:, :30], afm[:, -30:] = np.nan, np.nan, np.nan, np.nan
    out = register.slope_similarity_search(afm, quadrants_from(z, noise=0.01), angles=[-2.0, 0.0, 2.0], scales=[0.96, 1.0, 1.04],
                                           step=4, max_shift=2)
    assert (out["best_angle_deg"], out["best_scale"], out["best_shift_dy_dx_px"]) == (0.0, 1.0, [0, 0])
    assert out["r2_at_best"] == out["r2_translation_only"]
    turned = register.similarity(z, 3.0, 1.05, centre=(100.0, 80.0))
    assert abs(turned[100, 80] - z[100, 80]) < 1e-9 and np.isnan(register.similarity(afm, 3.0, 1.0)[31, 31])
