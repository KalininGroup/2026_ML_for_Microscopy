from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage as ndi

from registration_helpers import (
    A_rotation,
    smooth_channel,
    empty_channel,
    scene_with,
    mixed_scene,
    mean_band_corr,
    rms_error_um,
    transformed_synthetic,
)
from find_it_measure_it.pipeline import Context, load_stage
from find_it_measure_it.config import load_config
from find_it_measure_it.ingestion import load
from find_it_measure_it.core import Channel, Scene, Transform
from find_it_measure_it.registration import (
    ROTATIONS_DEG,
    registration_state,
    registration_stage,
    registration_evidence,
    on_grid,
    parameters,
    bridge_to_frame,
    resample,
    register_pair,
)
from probe_affine_registration import SCALES_BY_SAMPLE, r_in_search_band

# the lists from studies/probe_rigor.py
BRASS_SCALES = [0.99, 1.0, 1.01, 1.02]
ROTATIONS = [-1.0, -0.5, 0.0, 0.5, 1.0]


def test_recovers_synthetic_transform(data):
    scene = load("brass", data)
    base = scene.channels["saved_height"]
    moving = transformed_synthetic(base, dy_px=3.7, dx_px=-5.2, rotation_deg=0.8, scale=1.004, noise=0.05, seed=0)
    t = register_pair(
        scene_with(scene, moving),
        "saved_height",
        "moving",
        "height",
        [0.996, 1.0, 1.004],
        np.arange(-3, 3.01, 0.2),
        np.random.default_rng(0),
    )
    dy, dx, rotation, scale = parameters(t)
    assert abs(dy - 3.7 * 0.0279) < 0.3 * 0.0279 and abs(dx + 5.2 * 0.0279) < 0.3 * 0.0279
    assert abs(rotation - 0.8) < 0.1 and abs(scale - 1.004) < 0.001


def test_swapped_pair_is_never_established(data):
    t = register_pair(
        mixed_scene(load("brass", data), load("polymer", data)),
        "saved_height",
        "afm_trace_polymer",
        "height",
        [1.0],
        np.arange(-3, 3.01, 0.5),
        np.random.default_rng(0),
    )
    assert registration_state(t) != "established"


@pytest.mark.slow
def test_brass_afm_bsd_as_in_the_findings(data):
    scene = load("brass", data)
    t = register_pair(
        scene,
        "saved_height",
        "afm_trace",
        "height",
        BRASS_SCALES,
        ROTATIONS,
        np.random.default_rng(0),
        confirming="afm_retrace",
    )
    assert min(t.diag["z_halves"]) >= 10 and t.diag["half_difference_um"] <= 0.5
    assert registration_state(t) == "established"
    assert mean_band_corr(scene, t, rigid=True) == pytest.approx(0.44, abs=0.02)
    assert mean_band_corr(scene, t, rigid=False) == pytest.approx(0.48, abs=0.02)


def test_resample_round_trip():
    f = smooth_channel(shape=(300, 300), px_um=0.05, seed=0)  # white noise with an 8 px Gaussian filter
    grid = empty_channel(shape=(280, 280), px_um=0.05)
    t = Transform("grid", "f", A_rotation(degrees=2.0, dy_um=0.7, dx_um=-0.4), np.eye(6) * 1e-6, {})
    g = resample(f, t, grid)
    h = resample(replace(grid, data=g, mask=np.isfinite(g)), t.inverse(), f)
    inside = np.isfinite(h)
    inside[:20] = inside[-20:] = False
    inside[:, :20] = inside[:, -20:] = False
    assert inside.sum() > 0.5 * inside.size and np.abs(h - f.data)[inside].max() < 0.05 * f.data.std()


def _synthetic_scene(
    moving_sign: int, seed: int = 0, rotation_deg: float = 0.8, scale=1.0, noise: float = 0.05
) -> Scene:
    """Smooth 300 × 300 px field at 0.05 µm and a transformed copy, with the given sign: element vs height."""
    f = replace(smooth_channel(shape=(300, 300), px_um=0.05, seed=seed), name="fixed")
    m = transformed_synthetic(
        f, dy_px=3.7, dx_px=-5.2, rotation_deg=rotation_deg, scale=scale, noise=noise, seed=seed + 1
    )
    return Scene("synthetic", {"fixed": f, "moving": replace(m, data=moving_sign * m.data)}, {}, [])


def test_negative_sign_finds_the_anticorrelated_pair():
    args = (
        _synthetic_scene(-1),
        "fixed",
        "moving",
        "element",
        [1.0],
        list(np.arange(-3, 3.01, 0.2)),
        np.random.default_rng(0),
    )
    t, t_wrong_sign = register_pair(*args, sign=-1), register_pair(*args)
    dy, dx, rotation, _ = parameters(t)
    assert t.diag["sign"] == -1 and t.diag["z"] > t_wrong_sign.diag["z"]
    assert abs(dy - 3.7 * 0.05) < 0.3 * 0.05 and abs(dx + 5.2 * 0.05) < 0.3 * 0.05 and abs(rotation - 0.8) < 0.1


def test_working_grid_chosen_by_the_caller():
    t = register_pair(
        _synthetic_scene(1),
        "fixed",
        "moving",
        "element",
        [1.0],
        list(np.arange(-3, 3.01, 0.2)),
        np.random.default_rng(0),
        working_k=2,
    )
    dy, dx, rotation, _ = parameters(t)
    # without confirmation: one pixel of the working grid
    assert t.diag["working_k"] == 2 and t.diag["margin_um"] == pytest.approx(0.1)
    assert abs(dy - 3.7 * 0.05) < 0.3 * 0.1 and abs(dx + 5.2 * 0.05) < 0.3 * 0.1 and abs(rotation - 0.8) < 0.2
    assert all(b["lines"][1] <= 300 and b["columns"][1] <= 300 for b in t.diag["blocks"])  # in original fixed pixels


# the rigid search of the two cases below: isotropic scale and rotation; the truth of the rigid case falls on its points
SYNTHETIC_SCALES, SYNTHETIC_ROTATIONS = [0.99, 1.0, 1.01, 1.02], [-0.5, 0.0, 0.5]


def test_true_affine_is_adopted():
    """Scale of 2% only in x, which the rigid search does not represent (it goes to 1.01): the block affine raises the
    out-of-fit correlation and brings the moving closer to the true."""
    scene = _synthetic_scene(1, rotation_deg=0.0, scale=(1.0, 1.02))
    t = register_pair(
        scene, "fixed", "moving", "element", SYNTHETIC_SCALES, SYNTHETIC_ROTATIONS, np.random.default_rng(0)
    )
    assert t.diag["affine_adopted"] is True and t.diag["r_outside"]["affine"] > t.diag["r_outside"]["rigid"]
    assert np.array_equal(t.A, t.diag["A_affine"])
    assert rms_error_um(t.A, scene.channels["moving"]) < 0.5 * rms_error_um(t.diag["A_rigid"], scene.channels["moving"])


def test_noisy_rigid_stays_rigid():
    """Rigid at the search points, with noise the size of the signal: the block-fitted affine only follows the noise and
    does not raise the out-of-fit correlation. A tie also goes to the rigid. Nothing is drawn: two runs give the same
    result, bit for bit."""
    args = (
        _synthetic_scene(1, rotation_deg=0.5, noise=1.0),
        "fixed",
        "moving",
        "element",
        SYNTHETIC_SCALES,
        SYNTHETIC_ROTATIONS,
        np.random.default_rng(0),
    )
    t, again = register_pair(*args), register_pair(*args)
    assert t.diag["affine_adopted"] is False and t.diag["r_outside"]["affine"] <= t.diag["r_outside"]["rigid"]
    assert np.array_equal(t.A, t.diag["A_rigid"])
    assert again.diag["r_outside"] == t.diag["r_outside"] and np.array_equal(again.A, t.A)


def test_evidence_carries_the_choice_and_the_scores():
    diag = {
        "physics": "height",
        "z": 15.9,
        "z_runner_up": 8.1,
        "half_difference_um": 0.129,
        "block_agreement": 1.0,
        "width_um": 0.3,
        "single_estimate": False,
        "sign": 1,
        "r_outside": {"rigid": 0.395, "affine": 0.44},
        "affine_adopted": True,
    }
    t = Transform("saved_height", "afm_trace", np.c_[np.eye(2), np.zeros(2)], np.zeros((6, 6)), diag)
    test = registration_evidence(t).test
    assert "affine adopted by out-of-fit correlation: 0.440 affine against 0.395 rigid" in test
    assert "z 15.9 (runner-up 8.1)" in test and "agreement 1.00" in test and "halves at 0.13 µm" in test
    assert "rigid adopted" in registration_evidence(replace(t, diag={**diag, "affine_adopted": False})).test


@pytest.mark.slow
def test_brass_adopts_the_affine(data):
    """In brass, the block affine fitted on one parity raises the correlation on the other."""
    t = register_pair(
        load("brass", data),
        "saved_height",
        "afm_trace",
        "height",
        SCALES_BY_SAMPLE["brass"],
        ROTATIONS_DEG,
        np.random.default_rng(0),
        confirming="afm_retrace",
    )
    assert t.diag["affine_adopted"] is True and t.diag["r_outside"]["affine"] > t.diag["r_outside"]["rigid"]


@pytest.mark.slow
def test_polymer_keeps_the_rigid(data):
    """In the polymer, the block affine lowers the out-of-fit correlation (in the search band: 0.681 rigid and
    0.604 affine), so the rigid is kept."""
    scene = load("polymer", data)
    t = register_pair(
        scene,
        "saved_height",
        "afm_trace",
        "height",
        SCALES_BY_SAMPLE["polymer"],
        ROTATIONS_DEG,
        np.random.default_rng(0),
        confirming="afm_retrace",
    )
    assert t.diag["affine_adopted"] is False and np.array_equal(t.A, t.diag["A_rigid"])
    assert r_in_search_band(scene, t) == pytest.approx(0.68, abs=0.01)


def test_registration_evidence():
    diag = {
        "physics": "height",
        "z": 15.9,
        "z_runner_up": 8.1,
        "half_difference_um": 0.129,
        "block_agreement": 1.0,
        "width_um": 0.3,
        "single_estimate": False,
        "sign": 1,
    }
    t = Transform("saved_height", "afm_trace", np.c_[np.eye(2), np.zeros(2)], np.zeros((6, 6)), diag)
    e = registration_evidence(t)
    assert (e.conclusion, e.value, e.scale_um, e.state) == (
        "registration of afm_trace on saved_height",
        15.9,
        0.3,
        "established",
    )
    single = replace(
        t,
        diag={**diag, "half_difference_um": None, "z_halves": None, "single_estimate": True, "block_agreement": 0.5625},
    )
    e = registration_evidence(single)
    assert e.state == "undecidable" and "single estimate" in e.test and "halves" not in e.test


@pytest.mark.slow
def test_registration_stage_stores_bridges_and_ledger(data, tmp_path):
    ctx = Context("brass", load_config("brass"), data, tmp_path)
    load_stage(ctx)
    registration_stage(ctx)
    reg = ctx.results["registration"]
    assert [e.conclusion for e in reg["ledger"]] == [
        f"registration of {p['moving']} on {p['fixed']}" for p in reg["bridges"]
    ]
    assert [e.state for e in reg["ledger"]] == [p["state"] for p in reg["bridges"]] == ["established", "undecidable"]
    assert reg["not_applicable"] == {}  # the single report interface: ledger and not_applicable


def test_on_grid_by_frame_by_bridge_and_without_bridge():
    a = ndi.gaussian_filter(np.random.default_rng(0).standard_normal((64, 64)), 2)
    channel = lambda name, d: Channel(name, d, np.ones(d.shape, bool), (0.5, 0.5), "a.u.", {})
    A = np.array([[1.0, 0.0, 1.5], [0.0, 1.0, -1.0]])  # µm from moving to frame: 3 px down, 2 to the left
    scene = Scene(
        "t",
        {"g": channel("g", a), "q": channel("q", 2 * a), "m": channel("m", a)},
        {("q", "m"): Transform("q", "m", A, np.zeros((6, 6)), {})},
        [],
    )
    assert np.array_equal(on_grid(scene, ["g", "q"], scene.channels["q"]), 2 * a)  # in the frame: the data itself
    v = on_grid(scene, ["g", "q"], scene.channels["m"])
    assert np.allclose(v[3:, :-2], a[:-3, 2:]) and np.isnan(v[:3]).all() and np.isnan(v[:, -2:]).all()
    assert on_grid(scene, ["g"], scene.channels["m"]) is None  # no bridge to the frame
    other = Transform("g", "m", A, np.zeros((6, 6)), {})
    with_both = replace(scene, transforms={**scene.transforms, ("g", "m"): other})
    assert (
        bridge_to_frame(with_both, ["g", "q"], "m")[0] == "g" and bridge_to_frame(with_both, ["q", "g"], "m")[0] == "q"
    )


def test_on_grid_smooths_the_finer_channel():
    # channel of 0.5 µm on a 2 µm grid: σ = 2 px of the channel, weighted by the mask
    fine = lambda name, d, m: Channel(name, d, m, (0.5, 0.5), "a.u.", {})
    chessboard = np.indices((64, 64)).sum(0) % 2 * 2.0 - 1.0  # ±1: without smoothing, the grid falls only on -1
    hole = np.ones((64, 64), bool)
    hole[28:36, 28:36] = False
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scene = Scene(
        "t",
        {
            "g": Channel("g", np.zeros((16, 16)), np.ones((16, 16), bool), (2.0, 2.0), "a.u.", {}),
            "x": fine("x", chessboard, np.ones((64, 64), bool)),
            "c": fine("c", np.where(hole, 3.0, 100.0), hole),
        },
        {("g", n): Transform("g", n, identity, np.zeros((6, 6)), {}) for n in ("x", "c")},
        [],
    )
    assert np.abs(on_grid(scene, ["g"], scene.channels["x"])[2:-2, 2:-2]).max() < 1e-3  # far from the reflected border
    v = on_grid(scene, ["g"], scene.channels["c"])
    assert np.isnan(v[7:9, 7:9]).all() and np.allclose(v[np.isfinite(v)], 3.0)  # the hole does not pull to 0
