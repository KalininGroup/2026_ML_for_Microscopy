"""CPU checks of ours.fuse on synthetic maps: the NCC index convention, recovery and sign of
known shifts, the rejection rules (edge, beyond the window, unrelated, constant, non-finite),
the three fusion modes against hand-built values, and float16 inputs."""

import warnings

import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("cv2")  # OpenCV is not in pyproject's dependencies; ours.fuse needs it
from ours import fuse

H = W = 192
O = 48  # canvas margin, so windows can be shifted by up to +-48 px
M = fuse.MAX_SHIFT


def canvas(seed, sigma=4.0):
    """Smooth random blobs in (0, 1), like a probability map."""
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.normal(size=(H + 2 * O, W + 2 * O)), sigma)
    return 1 / (1 + np.exp(-3 * f / f.std()))


def window(c, dy, dx):
    """The view whose pixel (y, x) shows the reference pixel (y + dy, x + dx)."""
    return c[O + dy:O + dy + H, O + dx:O + dx + W]


def noisy(a, seed, sigma=0.1):
    return np.clip(a + np.random.default_rng(seed).normal(0, sigma, a.shape), 0, 1)


def on_reference_grid(added, dy, dx):
    """Hand-built alignment with index arrays (independent of fuse.shift_onto)."""
    h, w = added.shape
    yy, xx = np.mgrid[:h, :w]
    sy, sx = yy - dy, xx - dx
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    values = np.asarray(added, np.float64)[np.clip(sy, 0, h - 1), np.clip(sx, 0, w - 1)]
    return np.where(valid, values, 0.0), valid


# ------------------------------------------------------------- estimate_shift


def test_ncc_surface_index_convention():
    """surface[iy, ix] = Pearson correlation of the template (added minus a max_shift border)
    with the reference window starting at (iy, ix)."""
    rng = np.random.default_rng(3)
    ref = ndimage.gaussian_filter(rng.normal(size=(40, 40)), 2)
    added = ndimage.gaussian_filter(rng.normal(size=(40, 40)), 2)
    m = 4
    surface = fuse.ncc_surface(ref, added, max_shift=m)
    assert surface.shape == (2 * m + 1, 2 * m + 1)
    template = added[m:-m, m:-m]
    for iy in range(2 * m + 1):
        for ix in range(2 * m + 1):
            win = ref[iy:iy + template.shape[0], ix:ix + template.shape[1]]
            r = np.corrcoef(win.ravel(), template.ravel())[0, 1]
            assert surface[iy, ix] == pytest.approx(r, abs=1e-5)


@pytest.mark.parametrize("shift", [(0, 0), (5, -3), (-17, 11), (31, -31), (-31, 0), (0, 31)])
def test_recovers_known_shift_and_sign(shift):
    c = canvas(0)
    ref = window(c, 0, 0)
    s = fuse.estimate_shift(ref, noisy(window(c, *shift), seed=1))
    assert (s.dy, s.dx) == shift and s.ok and s.reason == "ok"
    assert 0.3 <= s.peak <= 1.0 and isinstance(s.dy, int) and isinstance(s.peak, float)
    # applying the returned shift puts the (noise-free) added map exactly on the reference
    aligned, covered = fuse.shift_onto(window(c, *shift), s.dy, s.dx)
    assert covered.sum() == (H - abs(shift[0])) * (W - abs(shift[1]))
    assert np.array_equal(aligned[covered], ref.astype(np.float32)[covered])
    assert np.all(aligned[~covered] == 0)


@pytest.mark.parametrize("shift", [(M, 0), (0, -M), (-M, M)])
def test_shift_on_the_window_edge_is_rejected(shift):
    c = canvas(0)
    s = fuse.estimate_shift(window(c, 0, 0), noisy(window(c, *shift), seed=1))
    assert (s.dy, s.dx) == shift and s.peak > 0.9  # found, but on the edge
    assert not s.ok and "edge" in s.reason


@pytest.mark.parametrize("shift", [(40, 5), (3, -45)])
def test_shift_beyond_the_window_is_rejected(shift):
    c = canvas(0)
    s = fuse.estimate_shift(window(c, 0, 0), noisy(window(c, *shift), seed=1))
    assert not s.ok


def test_unrelated_maps_are_rejected():
    for seed in range(5):
        a, b = window(canvas(2 * seed, sigma=2), 0, 0), window(canvas(2 * seed + 1, sigma=2), 0, 0)
        s = fuse.estimate_shift(a, b)
        assert s.peak < 0.3 and not s.ok and "peak" in s.reason


def test_constant_or_nonfinite_map_is_rejected_without_warning_or_nan():
    ref = window(canvas(0), 0, 0)
    flat = np.full((H, W), 0.25)
    interior_flat = ref.copy()
    interior_flat[M:-M, M:-M] = 0.7  # varies only outside the template
    with_nan, with_inf = ref.copy(), ref.copy()
    with_nan[10, 10] = np.nan
    with_inf[50, 60] = np.inf
    cases = [(ref, flat), (flat, ref), (flat, flat), (ref, interior_flat),
             (ref.astype(np.float16), flat.astype(np.float16)), (with_nan, ref), (ref, with_inf)]
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        for a, b in cases:
            s = fuse.estimate_shift(a, b)
            assert not s.ok and s.peak == 0.0 and np.isfinite(s.peak) and (s.dy, s.dx) == (0, 0)
            assert s.reason in ("constant map (zero variance)", "non-finite value in a map")


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        fuse.estimate_shift(np.zeros((100, 100)), np.zeros((100, 90)))
    with pytest.raises(ValueError):
        fuse.estimate_shift(np.zeros((60, 60)), np.zeros((60, 60)))  # 2 * 32 >= 60


# ----------------------------------------------------------------- fuse_views


def three_views(dtype):
    c = canvas(5)
    return {
        "bse_low": noisy(window(c, 0, 0), seed=1, sigma=0.05).astype(dtype),
        "se_low": (0.8 * noisy(window(c, 5, -3), seed=2, sigma=0.05) + 0.1).astype(dtype),
        "bse_high": noisy(window(c, -7, 12), seed=3, sigma=0.05).astype(dtype),
    }


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_pixel_mode_is_the_covering_views_mean(dtype):
    maps = three_views(dtype)
    f = fuse.fuse_views(maps)
    assert f.mode == "pixel" and f.views == ("bse_low", "se_low", "bse_high")
    assert {v: (s.dy, s.dx, s.ok) for v, s in f.shifts.items()} == {
        "se_low": (5, -3, True), "bse_high": (-7, 12, True)}
    ref = np.asarray(maps["bse_low"], np.float64)
    se, se_cov = on_reference_grid(maps["se_low"], 5, -3)
    bh, bh_cov = on_reference_grid(maps["bse_high"], -7, 12)
    expected = (ref + se + bh) / (1 + se_cov.astype(int) + bh_cov)
    assert f.fused_map.shape == (H, W)
    assert np.allclose(f.fused_map, expected, rtol=0, atol=1e-12)
    # spot checks written out by hand: the added maps' own pixels, shifted back
    s, b = (np.asarray(maps[v], np.float64) for v in ("se_low", "bse_high"))
    assert f.fused_map[100, 100] == pytest.approx((ref[100, 100] + s[95, 103] + b[107, 88]) / 3, abs=1e-12)
    assert f.fused_map[0, 0] == pytest.approx(ref[0, 0], abs=1e-12)  # neither added view covers it
    assert f.fused_map[2, 100] == pytest.approx((ref[2, 100] + b[9, 88]) / 2, abs=1e-12)  # se_low needs y >= 5
    assert f.fused_map[100, 5] == pytest.approx((ref[100, 5] + s[95, 8]) / 2, abs=1e-12)  # bse_high needs x >= 12
    assert f.fused_map[H - 1, 100] == pytest.approx((ref[H - 1, 100] + s[H - 6, 103]) / 2, abs=1e-12)
    assert f.fraction == pytest.approx(float(np.mean(expected > 0.5)), abs=1e-15)
    for v, p in maps.items():
        assert f.per_view_fractions[v] == float(np.mean(np.asarray(p, np.float32) > 0.5))


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_fraction_mean_when_any_one_pair_fails(dtype):
    maps = three_views(dtype)
    maps["se_high"] = window(canvas(99, sigma=2), 0, 0).astype(dtype)  # unrelated
    f = fuse.fuse_views(maps)
    assert f.mode == "fraction_mean" and f.fused_map is None
    assert [f.shifts[v].ok for v in ("se_low", "bse_high", "se_high")] == [True, True, False]
    fractions = [float(np.mean(np.asarray(maps[v], np.float32) > 0.5)) for v in f.views]
    assert f.fraction == np.mean(fractions)
    assert f.per_view_fractions == dict(zip(f.views, fractions))
    # an edge failure alone also switches the whole estimate to the fraction mean
    c = canvas(0)
    edge = fuse.fuse_views({"bse_low": window(c, 0, 0), "bse_high": noisy(window(c, M, 0), seed=1)})
    assert edge.mode == "fraction_mean" and edge.fused_map is None and not edge.shifts["bse_high"].ok
    assert edge.fraction == np.mean(list(edge.per_view_fractions.values()))


def test_single_view_is_mean_above_threshold():
    p = window(canvas(7), 0, 0).astype(np.float16)
    f = fuse.fuse_views({"bse_low": p})
    assert f.mode == "single" and f.shifts == {} and f.views == ("bse_low",)
    assert f.fraction == float(np.mean(p.astype(np.float32) > 0.5))
    assert np.array_equal(f.fused_map, p.astype(np.float64))
    assert f.fraction == float(np.mean(f.fused_map > 0.5))


def test_reference_first_and_required():
    maps = three_views(np.float32)
    f = fuse.fuse_views({"se_low": maps["se_low"], "bse_low": maps["bse_low"]})
    assert f.views == ("bse_low", "se_low") and (f.shifts["se_low"].dy, f.shifts["se_low"].dx) == (5, -3)
    with pytest.raises(ValueError):
        fuse.fuse_views({"se_low": maps["se_low"]})
    with pytest.raises(ValueError):
        fuse.fuse_views({"bse_low": maps["bse_low"], "se_low": maps["se_low"][:-1]})


def test_align_views_stack_and_coverage():
    maps = three_views(np.float16)
    maps["se_high"] = window(canvas(99, sigma=2), 0, 0).astype(np.float16)  # unrelated
    a = fuse.align_views(maps)
    assert a.views == ("bse_low", "se_low", "bse_high", "se_high") and not a.all_ok
    assert a.stack.shape == a.covered.shape == (4, H, W) and a.stack.dtype == np.float32
    assert np.array_equal(a.stack[0], maps["bse_low"].astype(np.float32)) and a.covered[0].all()
    for i, (view, (dy, dx)) in enumerate((("se_low", (5, -3)), ("bse_high", (-7, 12))), 1):
        expected, valid = on_reference_grid(maps[view], dy, dx)
        assert np.array_equal(a.covered[i], valid)
        assert np.array_equal(a.stack[i].astype(np.float64), expected)
    # the failed pair's shift is not applied: unshifted, full coverage
    assert np.array_equal(a.stack[3], maps["se_high"].astype(np.float32)) and a.covered[3].all()
    assert fuse.align_views({v: maps[v] for v in ("bse_low", "se_low", "bse_high")}).all_ok
