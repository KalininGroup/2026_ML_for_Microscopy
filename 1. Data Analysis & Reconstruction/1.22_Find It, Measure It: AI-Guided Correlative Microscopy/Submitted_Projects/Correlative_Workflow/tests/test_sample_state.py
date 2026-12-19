"""Sample state: per-channel fusion, registration draws, height with variance, and the BSD × EDS Dice."""

import numpy as np
import pytest
from scipy.special import expit, logit

from find_it_measure_it.config import load_config
from find_it_measure_it.sample_state import N_DRAWS, contribution, sample_state_stage, fuse, posteriors
from find_it_measure_it.features import features_stage
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.core import Channel, Scene, Evidence, Transform, state_from_fraction
from find_it_measure_it.registration import draw_transforms

WEIGHTS = {"soft": 0.3, "stiff": 0.7}
FX2, FX3 = "0.111 to 0.334 µm", "0.334 to 1.115 µm"
NO_MECHANICS = "the sample configuration has no mechanical channel"  # the reason shown in the report


def field_name(seed, shape=(6, 8)):
    rng = np.random.default_rng(seed)
    return {c: rng.normal(0.0, 3.0, shape) for c in WEIGHTS}


def channel(name, data, px):
    return Channel(name, np.asarray(data, float), np.ones(np.shape(data)[:2], bool), (px, px), "a.u.", {})


def test_two_channels_add_their_log_ratios():
    a, b = field_name(0), field_name(1)
    p = fuse([a, b], WEIGHTS)
    lr = (a["stiff"] - a["soft"]) + (b["stiff"] - b["soft"])
    assert p["stiff"] == pytest.approx(expit(lr + logit(0.7)), abs=1e-12)
    assert p["soft"] + p["stiff"] == pytest.approx(np.ones((6, 8)), abs=1e-12)


def test_uninformative_channel_does_not_change_the_posterior():
    a = field_name(0)
    equal = np.random.default_rng(2).normal(size=(6, 8))
    everywhere = np.ones((6, 8), bool)
    for neutral in (None, {c: equal for c in WEIGHTS}):  # no likelihood, or the same in both classes
        p, q = fuse([a, neutral], WEIGHTS), fuse([a], WEIGHTS)
        assert all(np.allclose(p[c], q[c], rtol=0, atol=1e-12) for c in WEIGHTS)
        assert contribution(neutral, everywhere) == 0.0
    assert contribution(a, everywhere) == pytest.approx(np.abs(a["stiff"] - a["soft"]).mean())


def test_stage_records_the_blind_channel_as_uninformative(tmp_path):
    # the miniature polymer: classes on FIRE, no bridge; the blind EDS comes from the materials ledger
    # with contribution 0
    rng = np.random.default_rng(3)
    shape = (64, 64)
    top = rng.normal(0.0, 0.01, shape)  # µm
    everywhere, px, retrace = np.ones(shape, bool), (0.044, 0.044), top + rng.normal(0, 0.002, shape)
    scene = Scene(
        "polymer",
        {
            "fire_stiffness": channel("fire_stiffness", np.ones(shape), 0.044),
            "fire_adhesion": channel("fire_adhesion", np.ones(shape), 0.044),
            "fire_topography": Channel("fire_topography", top, everywhere, px, "µm", {}),
            "fire_topography_retrace": Channel("fire_topography_retrace", retrace, everywhere, px, "µm", {}),
            "eds_cube": channel("eds_cube", np.ones((4, 4, 3)), 0.444),
        },
        {},
        [],
    )
    logv = field_name(4, shape)
    ctx = Context("polymer", load_config("polymer"), tmp_path, tmp_path)
    ctx.scene = scene
    ctx.results["materials"] = {
        "channel": "fire_stiffness",
        "classes": list(WEIGHTS),
        "labels": np.zeros(shape, int),
        "logv": logv,
        "weights": WEIGHTS,
        "ledger": [
            Evidence("stiffness classes on FIRE", 2, None, {"fire_stiffness": 1.0}, 0.044, "t", "probable"),
            Evidence("blind EDS on polymer", 0.0025, None, {"eds_cube": 0.0}, 0.444, "Si K", "established"),
        ],
    }
    sample_state_stage(ctx)
    estimates = ctx.results["state"]
    assert (
        estimates["channels"]["eds_cube"]["role"] == "uninformative"
        and estimates["n_draws"] == 0
        and estimates["bridges"] == {}
    )
    blind = next(e for e in estimates["ledger"] if e.conclusion == "eds_cube uninformative")
    assert (blind.value, blind.contributions, blind.state) == (
        "uninformative",
        {"eds_cube": 0.0},
        "established",
    )
    q = fuse([logv], WEIGHTS)
    assert all(np.allclose(estimates["prob"][c], q[c], rtol=0, atol=1e-12) for c in WEIGHTS)
    fusion = estimates["ledger"][0]
    assert fusion.contributions == {
        "fire_stiffness": pytest.approx(np.abs(logv["stiff"] - logv["soft"]).mean()),
        "eds_cube": 0.0,
    }
    assert estimates["ceiling"] == "probable" and estimates["pixel_states"]["established"] == 0
    # no bridge, the ceiling
    assert ctx.state.prob is estimates["prob"] and ctx.state.shape == shape


def edge(sigma_um):
    """Two classes in the 1 µm "EDS", with the boundary 9.5 µm from the 0.25 µm grid (column 38), and the average
    probability of the N_DRAWS draws of a translation with sigma_um deviation on each axis."""
    eds = np.zeros((40, 40), bool)
    eds[:, 20:] = True  # class 1 starts at column 20: 19.5 µm from the EDS
    logv = {"c0": np.where(eds, -20.0, 0.0), "c1": np.where(eds, 0.0, -20.0)}
    weights = {"c0": 0.5, "c1": 0.5}
    cov = np.zeros((6, 6))
    cov[2, 2] = cov[5, 5] = sigma_um**2
    t = Transform("grid", "eds", np.array([[1.0, 0.0, -10.0], [0.0, 1.0, -10.0]]), cov, {})
    grid = channel("grid", np.zeros((80, 80)), 0.25)
    As = draw_transforms(t, N_DRAWS, np.random.default_rng(0))
    p1 = np.mean([p["c1"] for p in posteriors(logv, weights, channel("eds", eds, 1.0), t, grid, As)], axis=0)
    return np.maximum(p1, 1 - p1)


def test_wider_registration_lowers_the_state():
    narrow, wide = edge(0.02), edge(2.0)
    established = lambda f: np.mean(np.vectorize(state_from_fraction)(f) == "established")
    # by calculation, columns with |d| ≥ 1.645 σ: 79 and 53 out of 80; measured with the 64 draws: 79 and 55
    assert established(narrow) >= 0.95 and established(wide) <= established(narrow) - 0.2
    assert state_from_fraction(narrow[40, 40]) == "established" != state_from_fraction(wide[40, 40])  # d = 0.5 µm
    assert state_from_fraction(wide[40, 0]) == "established"  # 9.5 µm from the boundary, 4.75 σ: Φ ≈ 1 − 1e-6
    assert state_from_fraction(wide[40, 38]) == "undecidable"
    # at the boundary: 0.5, 3.2 binomial deviations from 0.70


def run(sample, data, folder, stages):
    ctx = Context(sample, load_config(sample), data, folder)
    for stage in stages:
        stage(ctx)
    return ctx


def state_fractions(estimates):
    n = sum(estimates["uncapped_pixel_states"].values())
    return {e: v / n for e, v in estimates["uncapped_pixel_states"].items()}


def test_polymer_blind_eds_and_fire_height(data, tmp_path):
    from find_it_measure_it.polymer_materials import polymer_materials_stage

    ctx = run("polymer", data, tmp_path, (load_stage, polymer_materials_stage, features_stage, sample_state_stage))
    estimates = ctx.results["state"]
    assert estimates["bridges"] == {} and estimates["n_draws"] == 0 and estimates["ceiling"] == "probable"
    assert estimates["channels"]["eds_cube"]["role"] == "uninformative"
    assert next(e for e in estimates["ledger"] if e.conclusion == "eds_cube uninformative").state == "established"
    assert estimates["channels"]["fire_stiffness"]["contribution"] == pytest.approx(6.806, abs=0.001)
    assert state_fractions(estimates) == pytest.approx(
        {"undecidable": 0.0042, "probable": 0.0277, "established": 0.9681},
        abs=0.001,
    )
    assert estimates["pixel_states"]["established"] == 0  # the "probable" ceiling
    outside = [r for r in estimates["regions"] if "not_applicable" in r]
    assert len(outside) == 8 and {(r["kind"], r["channel"]) for r in outside} == {("scratch", "afm_trace")}  # bridge
    inside = [r for r in estimates["regions"] if "class_name" in r]
    assert len(inside) == 59 and {(r["class_name"], r["frac"], r["state"]) for r in inside} == {
        ("soft", 1.0, "probable")
    }
    assert estimates["probe_noise_nm"] == pytest.approx(
        {FX2: 0.587, FX3: 0.489}, abs=0.001
    )  # the FIRE pair, r = 0.9998
    assert list(estimates["height_variance"]) == [FX2, FX3] and "band 0.0279 to 0.111 µm" in estimates["not_applicable"]
    assert all(np.isfinite(v).all() for v in estimates["height_variance"].values())
    assert set(ctx.state.mechanics) == {"stiffness", "adhesion"} and ctx.state.shape == (500, 500)
    assert set(estimates["mechanics"]) == {"stiffness", "adhesion"} and "mechanics" not in estimates["not_applicable"]


@pytest.mark.slow
def test_wire_relative_classes_and_scratches_through_the_afm_bridge(data, tmp_path):
    from find_it_measure_it.wire_materials import wire_materials_stage
    from find_it_measure_it.wire_registration import wire_registration_stage

    ctx = run(
        "wire",
        data,
        tmp_path,
        (load_stage, wire_registration_stage, wire_materials_stage, features_stage, sample_state_stage),
    )
    estimates = ctx.results["state"]
    assert estimates["bridges"] == {"afm_60": ("eds_nb_60", "afm_60")} and estimates["n_draws"] == 0
    assert estimates["channels"]["eds_nb_60"]["role"] == "define" and estimates["ceiling"] == "established"
    assert state_fractions(estimates)["established"] == 1.0
    # 1/0 label, no bridge between class and grid
    filaments = [r for r in estimates["regions"] if r["kind"] == "filament"]
    assert len(filaments) == 73 and {(r["class_name"], r["frac"], r["n_draws"]) for r in filaments} == {
        ("Nb-rich", 1.0, 0)
    }
    scratches = [r for r in estimates["regions"] if r["kind"] == "scratch"]
    assert len(scratches) == 17 and all(r["n_draws"] == 64 for r in scratches)
    assert sorted(r["state"] for r in scratches).count("established") == 9
    assert min(r["frac"] for r in scratches) == pytest.approx(0.734, abs=0.001)
    assert estimates["probe_noise_nm"] == {FX2: None, FX3: None}
    # no retrace: only the registration variance
    dp = {
        k: np.median(np.sqrt(v[estimates["height_source"] == 1])) * 1000
        for k, v in estimates["height_variance"].items()
    }
    assert dp == pytest.approx({FX2: 17.6, FX3: 20.1}, abs=0.1)
    assert np.mean(estimates["height_source"] == 1) == pytest.approx(0.111, abs=0.001)
    # adopted rigid (commit 23a223d)
    assert estimates["mechanics"] is None and estimates["not_applicable"]["mechanics"] == NO_MECHANICS
    height = next(e for e in estimates["ledger"] if e.conclusion == "state height")
    assert set(height.contributions) == {"afm_60"}
    # without BSD, the height comes only from the probe


@pytest.mark.slow
def test_brass_uninformative_bsd_dice_and_height(data, tmp_path):
    from find_it_measure_it.geometry import geometry_stage
    from find_it_measure_it.brass_materials import brass_materials_stage
    from find_it_measure_it.registration import registration_stage
    from find_it_measure_it.relief import relief_stage

    ctx = run(
        "brass",
        data,
        tmp_path,
        (
            load_stage,
            registration_stage,
            brass_materials_stage,
            features_stage,
            relief_stage,
            geometry_stage,
            sample_state_stage,
        ),
    )
    estimates = ctx.results["state"]
    assert estimates["bridges"] == {
        "afm_trace": ("saved_height", "afm_trace"),
        "eds_cube": ("bsd_composition", "eds_cube"),
    }
    assert (
        estimates["n_draws"] == 64
        and estimates["ceiling"] == "probable"
        and estimates["pixel_states"]["established"] == 0
    )
    assert state_fractions(estimates) == pytest.approx(
        {"undecidable": 0.283, "probable": 0.603, "established": 0.114},
        abs=0.001,
    )
    assert np.mean(estimates["coverage"] == 1) == pytest.approx(0.894, abs=0.001)
    bsd = estimates["channels"]["bsd_composition"]
    assert bsd["role"] == "uninformative" and bsd["state"] == "established"
    d = estimates["dice"]
    assert d["separation"] == pytest.approx(1.06, abs=0.01) and d["frac_not_separated"] == 1.0  # hypothesis 2
    assert (d["D_bsd"], d["bright_weight"]) == pytest.approx((1.59, 0.956), abs=0.01)
    assert (d["value"], d["chance"], d["frac_above"]) == pytest.approx((0.696, 0.683, 1.0), abs=0.001)
    assert d["mirrored"] == pytest.approx((0.612, 0.620), abs=0.001)  # the control falls below chance
    ev = next(e for e in estimates["ledger"] if e.conclusion.endswith("(Dice)"))
    # the ceiling of the state
    assert ev.state == "undecidable" and "underestimates the null" in ev.test and "D = 1.59" in ev.test
    r = {x["index"]: x for x in estimates["regions"]}
    assert (r[11]["kind"], r[11]["class_name"], r[11]["frac"]) == ("region", "Zn-rich", 1.0)  # originates on the EDS
    assert (r[0]["class_name"], r[0]["frac"]) == ("Cu-rich", pytest.approx(0.906, abs=0.001))  # the SE pit
    assert estimates["probe_noise_nm"] == pytest.approx({"0.0279 to 0.111 µm": None, FX2: 0.766, FX3: 0.554}, abs=0.001)
    f = estimates["height_source"]
    assert (np.mean(f == 1), np.mean(f == 2)) == pytest.approx((0.712, 0.281), abs=0.001)
    dp = {
        k: np.median(np.sqrt(v[f == 1])) * 1000
        for k, v in estimates["height_variance"].items()
        if np.isfinite(v[f == 1]).any()
    }
    assert dp == pytest.approx({FX2: 1.19, FX3: 0.645}, abs=0.01)
    assert estimates["mechanics"] is None and estimates["not_applicable"]["mechanics"] == NO_MECHANICS
    height = next(e for e in estimates["ledger"] if e.conclusion == "state height")
    assert set(height.contributions) == {"afm_trace", "saved_height"}  # the geometry publishes the saved height
