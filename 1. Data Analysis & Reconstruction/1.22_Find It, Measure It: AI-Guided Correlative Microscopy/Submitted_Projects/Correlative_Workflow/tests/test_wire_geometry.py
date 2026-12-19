import dataclasses

import numpy as np
import pytest

from find_it_measure_it.classes import D_THRESHOLD
from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.geometry import N_BOOT, checkerboard
from find_it_measure_it.wire_geometry import (
    height_on_grid,
    high_by_mixture,
    wire_geometry_stage,
    relief_by_class,
    missing_bsd,
    class_sums,
    totals_per_draw,
)
from find_it_measure_it.wire_materials import wire_materials_stage
from find_it_measure_it.core import Channel, Scene, Transform


def scene_with(*names):
    channel = lambda n: Channel(n, np.zeros((2, 2)), np.ones((2, 2), bool), (0.06, 0.06), "a.u.", {})
    return Scene("t", {n: channel(n) for n in names}, {}, [])


def test_missing_bsd_from_the_channels():
    assert missing_bsd(scene_with("se_60", "eds_nb_60", "afm_60")) == "the wire has no BSD"
    assert missing_bsd(scene_with("se", "bsd_ne", "afm_trace")) is None


def test_relief_by_class_recovers_the_steps():
    rng = np.random.default_rng(0)
    rotation = np.zeros((240, 240), int)
    rotation[:, 80:160], rotation[:, 160:] = 1, 2
    noise = rng.normal(0.0, 20.0, rotation.shape)
    blocks = checkerboard(rotation.shape)
    mean = class_sums(np.array([0.0, 150.0, 100.0])[rotation] + noise, rotation, 3, blocks)
    # the drawn registration lowers the contrast
    biased = class_sums(np.array([0.0, 90.0, 60.0])[rotation] + noise, rotation, 3, blocks)
    sums = np.stack([mean] + [biased] * N_BOOT)
    r = relief_by_class(*totals_per_draw(sums, np.random.default_rng(1)), ["Cu", "Nb-rich", "Sn-rich"])
    assert set(r) == {"Nb-rich", "Sn-rich"}
    for class_name, step_height in (("Nb-rich", 150.0), ("Sn-rich", 100.0)):
        v = r[class_name]
        assert v["delta_nm"] == pytest.approx(step_height, abs=1.0)  # 20 nm of noise over 19,200 px per class
        lo, hi = v["interval_nm"]  # only the blocks, in the mean transform
        assert lo <= v["delta_nm"] <= hi and hi - lo < 2.0  # 200 seeds: median width of 0.62 nm, maximum of 0.91
        lo_r, hi_r = v["registration_interval_nm"]  # the joint draws
        # 200 seeds: at most 0.94 nm off 0.6 × step
        assert hi_r < lo and lo_r == pytest.approx(0.6 * step_height, abs=2.0)
        assert v["frac_positive"] == 1.0 and v["valid_draws"] == N_BOOT


def test_high_by_mixture_only_with_two_classes():
    rng = np.random.default_rng(2)
    high_mask = rng.random(20000) < 0.4
    h = np.where(high_mask, rng.normal(150.0, 30.0, 20000), rng.normal(0.0, 30.0, 20000)).reshape(100, 200)
    m = np.ones(h.shape, bool)
    a, mixture_fit = high_by_mixture(h, m)
    assert mixture_fit.D > D_THRESHOLD and abs(a.mean() - 0.4) < 0.03 and h[a].mean() > 100  # expected Ashman D: 5
    a, mixture_fit = high_by_mixture(rng.normal(0.0, 30.0, (100, 200)), m)
    assert a is None and mixture_fit.D <= D_THRESHOLD


def test_height_on_grid_in_nm_without_the_level():
    stripe = ((np.mgrid[:300, :300][1] // 25) % 2).astype(bool)  # 1 µm stripes at 0.04 µm/px
    afm = Channel("afm_60", 0.5 + 0.05 * stripe, np.ones((300, 300), bool), (0.04, 0.04), "µm", {})
    grid = Channel("eds_nb_60", np.zeros((300, 300)), np.ones((300, 300), bool), (0.04, 0.04), "a.u.", {})
    A = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])  # the AFM starts 2 µm (50 px) below on the grid
    h = height_on_grid(afm, Transform("eds_nb_60", "afm_60", A, np.zeros((6, 6)), {}), grid)
    assert np.isnan(h[:50]).all() and np.isfinite(h[50:]).all()
    high_mask = np.zeros((300, 300), bool)
    high_mask[50:] = stripe[:250]
    step_height = np.nanmedian(h[high_mask]) - np.nanmedian(h[~high_mask & np.isfinite(h)])
    assert step_height == pytest.approx(50.0, abs=2.0) and abs(np.nanmean(h)) < 1.0  # measured: 49.7 nm and mean 0.0


@pytest.fixture(scope="module")
def wire_ctx(data, tmp_path_factory):
    from find_it_measure_it.wire_registration import wire_registration_stage  # wire registration stage

    ctx = Context("wire", load_config("wire"), data, tmp_path_factory.mktemp("wire"))
    for stage in (load_stage, wire_registration_stage, wire_materials_stage, wire_geometry_stage):
        stage(ctx)
    return ctx


@pytest.mark.slow
def test_wire_relief_by_class_and_dice(wire_ctx):
    geo = wire_ctx.results["geometry"]
    assert geo["not_applicable"]["geometry from BSD"] == "the wire has no BSD"
    rel = geo["relief_by_class"]
    for class_name in ("Nb-rich", "Sn-rich", "Ta", "mixed"):
        lo, hi = rel[class_name]["interval_nm"]  # the block one, in the mean transform
        assert lo <= rel[class_name]["delta_nm"] <= hi  # measured: more than 6 nm from the limits, seeds 0 to 4
    nb = rel["Nb-rich"]
    assert 110 <= nb["delta_nm"] <= 180  # measured: +143.5 via the Nb bridge; +144.1 via SE and the SE → Nb bridge
    # measured: lower limit from 101.7 to 110.5 for seeds 0 to 4 (105.8 in the published run); fraction 1.000
    assert nb["registration_interval_nm"][0] > 90 and nb["frac_positive"] >= 0.95
    for class_name in ("Sn-rich", "Ta", "mixed"):
        assert rel[class_name]["delta_nm"] > 60  # measured: +136.7; +138.4; +110.9
    d = geo["dice"]
    # measured: D 2.34; 0.800 against 0.536
    assert d["D"] > D_THRESHOLD and d["value"] >= 0.70 and d["value"] - d["chance"] >= 0.15
    assert d["interval"][0] <= d["value"] <= d["interval"][1]  # measured: more than 0.01 from the block limits
    # measured: floor from 0.723 to 0.731 for seeds 0 to 4; fraction 1.000
    assert d["registration_interval"][0] > d["chance"] and d["frac_above_chance"] >= 0.95
    ledger = {e.conclusion: e for e in geo["ledger"]}
    # the ledger interval is the block one: for the mixture, the joint draws interval does not contain the value
    assert all(e.interval[0] <= e.value <= e.interval[1] for e in geo["ledger"])
    assert wire_ctx.results["registration"]["position"]["holds"]  # the two paths at 0.028 µm
    assert ledger["relief Nb-rich − Cu on the wire"].state == "established"


@pytest.mark.slow
def test_wire_without_the_position_conclusions_stay_hypothesis(wire_ctx):
    reg = wire_ctx.results["registration"]
    ctx = dataclasses.replace(
        wire_ctx, results={**wire_ctx.results, "registration": {**reg, "position": {**reg["position"], "holds": False}}}
    )
    wire_geometry_stage(ctx)
    assert {e.state for e in ctx.results["geometry"]["ledger"]} == {"hypothesis"}  # hypothesis 4
