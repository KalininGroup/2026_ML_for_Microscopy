import numpy as np
import pytest
from scipy import ndimage as ndi

from find_it_measure_it.config import load_config
from find_it_measure_it.features import features_stage
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.geometry import (
    compare_by_band,
    choose,
    geometry_stage,
    choice_fraction,
    pearson_from_sums,
    block_sums,
    checkerboard,
)
from find_it_measure_it.registration import registration_stage


def field_name(seed, shape=(256, 256), sigma=6.0):
    """Return a smooth random field with zero mean and unit standard deviation."""
    a = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), sigma)
    return a / a.std()


def test_checkerboard_splits_in_half():
    b = checkerboard((64, 64), n=8)
    assert b.max() == 63 and ((b // 8 + b % 8) % 2 == 0).mean() == 0.5


def test_height_equal_to_afm_gives_ratio_one():
    afm, m = field_name(1), np.ones((256, 256), bool)
    for f in compare_by_band(afm, afm, afm, m, checkerboard(m.shape), px_um=0.0279):
        assert f["applies"] and f["r"] == pytest.approx(1.0) and f["ratio"] == pytest.approx(1.0)
        assert f["ratio_interval"] == pytest.approx((1.0, 1.0)) and f["frac_r_positive"] == 1.0


def test_band_below_one_pixel_is_not_applicable():
    afm, m = field_name(1), np.ones((256, 256), bool)
    f = compare_by_band(afm, afm, afm, m, checkerboard(m.shape), px_um=0.04)
    assert [x["applies"] for x in f] == [False, True, True]


def test_tie_goes_to_the_saved_height():
    bands = lambda ratios: [{"applies": True, "ratio": r} for r in ratios]
    assert choose(bands([0.25, 0.5]), bands([0.125, 0.625])) == "saved"  # means 0.375 and 0.375, exact in binary
    assert choose(bands([0.5, 0.5]), bands([0.125, 0.625])) == "ours"


def test_evaluates_on_odd_checkerboard_blocks():
    shape = (512, 512)
    afm, m = field_name(1, shape), np.ones(shape, bool)
    yy, xx = np.indices(shape) // 64  # 8 blocks of 64 px per side
    h = np.where((yy + xx) % 2 == 0, -afm, afm)  # anticorrelated on even blocks, used only for fitting
    f = compare_by_band(h, afm, afm, m, checkerboard(shape), px_um=0.0279)
    assert f[0]["r"] > 0.5  # in a column of blocks, half are even: there r is close to 0


def test_pearson_from_sums_counts_repeated_blocks():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((64, 64))
    y = x + rng.standard_normal((64, 64))
    b, m = checkerboard((64, 64), n=4), np.ones((64, 64), bool)
    draw = np.array([0, 0, 0, 5, 9])  # with replacement: block 0 counts three times
    joined = lambda a: np.concatenate([a[b == i] for i in draw])
    S = np.bincount(draw, minlength=16) @ block_sums(x, y, b, m)
    assert pearson_from_sums(S) == pytest.approx(np.corrcoef(joined(x), joined(y))[0, 1])


def test_choice_fraction_from_the_draws():
    band = lambda boots: [{"applies": False}, {"applies": True, "ratio": float(np.mean(boots)), "ratio_boot": boots}]
    ours, saved = band([0.5, 0.5, 0.5, 0.25]), band([0.25, 0.25, 0.25, 0.5])
    assert choose(ours, saved) == "ours" and choice_fraction(ours, saved, "ours") == 0.75


@pytest.mark.slow
def test_brass_measures_both_heights_against_the_afm(data, tmp_path):
    ctx = Context("brass", load_config("brass"), data, tmp_path)
    for stage in (load_stage, registration_stage, features_stage, geometry_stage):
        stage(ctx)
    geo = ctx.results["geometry"]
    G, f = np.array(geo["G"]), geo["bands"]
    # Expected from prior work (µm per px of the SEM): xx = 1.29 for ∂h/∂x,
    # ew = −0.61 for ∂h/∂y; here in nm per nm.
    assert G[0, 0] > 0 > G[1, 1] and abs(G[0, 1]) < 0.3 * G[0, 0] and abs(G[1, 0]) < 0.3 * -G[1, 1]
    assert 0.31 <= geo["singular_values"][1] / geo["singular_values"][0] <= 0.65
    # findings: 0.46 (CI 0.32 to 0.65)
    assert [x["ceiling"] for x in f] == pytest.approx([0.942, 0.969, 0.981], abs=0.04)  # from a previous analysis
    # 0.58 with the earlier registration (0.56 to 0.59 among its variants); the rigid and a
    # later evaluation, by the same code, give 0.44 from the findings.
    assert f[1]["r_saved"] == pytest.approx(0.58, abs=0.03)
    is_even = lambda key: [{"applies": x["applies"], "ratio": x[key]} for x in f]
    assert geo["chosen"] == choose(is_even("ratio_ours"), is_even("ratio_saved"))
    assert all(np.isfinite(x["uncertainty_nm"]) and x["uncertainty_nm"] > 0 for x in f)
    assert geo["chosen"] == "ours" or geo["scale_nm_per_unit"] > 0
    assert len(geo["ledger"]) == 4 and geo["not_applicable"] == {}
    assert geo["ledger"][0].conclusion == f"the {geo['chosen']} height tracks the AFM between 0.0279 and 0.111 µm"
    ma, mj = geo["height_mask"], geo["fit_mask"]
    assert np.isfinite(geo["height_nm"][ma]).all() and not (mj & ~ma).any()  # M lies within the published field
    assert ma.sum() > 1.2 * mj.sum()
    # The AFM field covers about 74% of the SEM field; the published height goes beyond it.


@pytest.mark.slow
def test_polymer_without_the_fine_band(data, tmp_path):
    reg = pytest.importorskip(
        "find_it_measure_it.polymer_registration",
        reason="the polymer registration is from a previous task",
    )
    ctx = Context("polymer", load_config("polymer"), data, tmp_path)
    for stage in (load_stage, reg.polymer_registration_stage, features_stage, geometry_stage):
        stage(ctx)
    f = ctx.results["geometry"]["bands"]
    assert [x["applies"] for x in f] == [False, True, True]
    assert all(np.isfinite([x["r_ours"], x["r_saved"], x["ceiling"]]).all() for x in f if x["applies"])
    # 0.0279 µm on the 0.04 µm grid of the saved height
    assert ctx.results["geometry"]["not_applicable"] == {"band 0.0279 to 0.111 µm": "σ1 of 0.70 px, below 1 px"}
