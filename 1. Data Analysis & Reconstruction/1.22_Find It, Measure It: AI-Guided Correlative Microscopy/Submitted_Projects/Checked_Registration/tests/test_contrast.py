import numpy as np
import pytest
from scipy import ndimage

from corrscope import contrast

pytestmark = pytest.mark.smoke


def fields(n=160, seed=0):
    rng = np.random.default_rng(seed)
    height = ndimage.gaussian_filter(rng.normal(size=(n, n)), 5) * 40
    comp = (ndimage.gaussian_filter(rng.normal(size=(n, n)), 8) > 0).astype(float)
    return rng, height, comp


def test_partition_tells_a_composition_channel_from_a_relief_channel():
    rng, height, comp = fields()
    rel = contrast.relief_features(height)
    relief = [rel["slope_x"], rel["slope_y"]]
    comp_like = 2.0 * comp + 0.1 * rng.normal(size=comp.shape)
    relief_like = 3.0 * rel["slope_x"] - 2.0 * rel["slope_y"] + 0.01 * rng.normal(size=comp.shape)
    a = contrast.partition(comp_like, [comp], relief)
    b = contrast.partition(relief_like, [comp], relief)
    assert a["only_composition"] > 0.8 and abs(a["only_relief"]) < 0.05
    assert b["only_relief"] > 0.8 and abs(b["only_composition"]) < 0.05


def test_partition_reports_too_few_pixels_instead_of_a_number():
    rng, height, comp = fields(n=40)
    target = rng.normal(size=comp.shape)
    target[5:] = np.nan  # the channels share only 5 rows
    out = contrast.partition(target, [comp], [height])
    assert "r2_both" not in out and out["pixels"] < 500


def test_noise_is_not_explained_on_held_out_blocks():
    rng, height, comp = fields(seed=3)
    rel = contrast.relief_features(height)
    out = contrast.partition(rng.normal(size=comp.shape), [comp], list(rel.values()))
    assert out["r2_both"] < 0.02


def test_layouts_agree_on_a_stationary_field_and_report_their_range():
    rng, height, comp = fields(seed=5)
    rel = contrast.relief_features(height)
    target = comp + 2.0 * rel["slope_x"] / np.nanstd(rel["slope_x"]) + 0.1 * rng.normal(size=comp.shape)
    out = contrast.partition_layouts(target, [comp], [rel["slope_x"], rel["slope_y"]], layouts=(2, 4))
    lo, hi = out["only_relief_range"]
    assert lo <= out["only_relief"] <= hi and hi - lo < 0.1
    assert out["only_relief"] > out["only_composition"] > 0.02
