import importlib
import inspect
import io
import tokenize

import numpy as np
import pytest

from holo_challenge.core import measurement, reconstruct
from holo_challenge.synthetic import simulate
from holotrust.decide import FROZEN, analyse_pair, decide, nonstationarity, replay
from holotrust.noise import noise_mask, noise_variance, pair_budget
from holotrust.twin import FAULTS, FIXABLE, scene_plan, simulate_scene


def test_noise_floor_recovers_poisson_gain_and_scaled_gain():
    o, r, _ = simulate(3, counts=50, visibility=0.35, pairs=1)
    g1 = noise_variance(o[0], (0, 28), 8) / o[0].mean()
    assert g1 == pytest.approx(1.0, abs=0.12)
    # A linear detector with gain 20 multiplies variance/mean by 20.
    g20 = noise_variance(20 * o[0], (0, 28), 8) / (20 * o[0].mean())
    assert g20 == pytest.approx(20.0, rel=0.12)


def test_noise_mask_excludes_signal_regions():
    m = noise_mask((128, 128), (0, 28), 8)
    assert not m[0, 0] and not m[0, 28] and not m[0, -28]
    assert m.sum() > 200


def test_single_pair_budget_matches_repeat_scatter():
    o, r, _ = simulate(11, counts=50, visibility=0.35, pairs=48)
    ms = [measurement(reconstruct(a, b).phase) for a, b in zip(o, r)]
    pred = np.mean([pair_budget(a, b, n_boot=24, seed=i).sigma_measurement for i, (a, b) in enumerate(zip(o[:3], r[:3]))])
    assert 0.7 < np.std(ms, ddof=1) / pred < 1.4


def test_no_fringes_is_invalid_and_not_accepted():
    o, r, _ = simulate(5, counts=50, visibility=0.0, pairs=4)
    recs = [analyse_pair(a, b, seed=i) for i, (a, b) in enumerate(zip(o, r))]
    d = decide(recs)
    assert d["decision"] == "invalid" and d["reason"] == "no_reliable_fringes"


def test_low_dose_stops_early_with_budget_forecast():
    o, r, _, _ = simulate_scene(31338, counts=5, visibility=0.35)
    recs = [analyse_pair(a, b, seed=i) for i, (a, b) in enumerate(zip(o, r))]
    final, history = replay(recs)
    assert final["decision"] == "invalid" and final["reason"] == "budget_unreachable"
    assert final["pairs"] == 2 and history[0]["forecast_pairs"] > 16


def test_specimen_change_is_flagged_and_stationary_scene_is_not():
    for fault, flagged in (("specimen_change", True), ("none", False)):
        o, r, _, _ = simulate_scene(20101, counts=200, visibility=0.35, fault=fault)
        recs = [analyse_pair(a, b, seed=i) for i, (a, b) in enumerate(zip(o, r))]
        ns = nonstationarity([x.value for x in recs], [x.sigma for x in recs])
        assert (min(ns["p_trend"], ns["p_step"]) < FROZEN["p_nonstationary"]) is flagged


def test_bad_frames_are_down_weighted():
    o, r, _, info = simulate_scene(777, counts=50, visibility=0.35, fault="bad_frames")
    recs = [analyse_pair(a, b, seed=i) for i, (a, b) in enumerate(zip(o, r))]
    bad = info["bad_frames"]
    good = [i for i in range(16) if i not in bad]
    assert min(recs[i].sigma for i in bad) > 1.5 * np.median([recs[i].sigma for i in good])


def test_decision_code_never_receives_truth():
    # The policy functions take only observed records; no truth parameter.
    for fn in (decide, replay, analyse_pair, nonstationarity):
        assert "truth" not in inspect.signature(fn).parameters
    # No code identifier in the decision or noise modules mentions truth.
    for name in ("holotrust.decide", "holotrust.noise"):
        src = inspect.getsource(importlib.import_module(name))
        names = {t.string for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.NAME}
        assert not any("truth" in n for n in names)


def test_twin_splits_are_disjoint_and_labels_complete():
    v = {p["seed"] for p in scene_plan("validation", 140)}
    t = {p["seed"] for p in scene_plan("test", 350)}
    assert not v & t
    assert set(FIXABLE) == set(FAULTS)


def test_twin_truth_is_first_frame_state():
    _, _, truth_none, _ = simulate_scene(9, counts=50, visibility=0.35, fault="none")
    _, _, truth_drift, _ = simulate_scene(9, counts=50, visibility=0.35, fault="specimen_drift")
    assert np.allclose(truth_none, truth_drift)


def test_weak_reference_lowers_reported_snr_and_is_rejected():
    rng = np.random.default_rng(0)
    y, x = np.indices((128, 128)) / 128
    car = 2 * np.pi * 28 * x
    good = rng.poisson(200 * (1 + 0.35 * np.cos(car))).astype(float)
    weak = rng.poisson(200 * (1 + 0.01 * np.cos(car))).astype(float)
    b = pair_budget(good, weak)
    assert b.sideband_snr_obj > 10 and b.sideband_snr_ref < 2
    assert b.sideband_snr == pytest.approx(b.sideband_snr_ref)
    recs = [analyse_pair(good, weak, seed=i) for i in range(4)]
    assert decide(recs)["decision"] == "invalid"


@pytest.mark.parametrize(
    "obj",
    [
        "noiseless",
        "constant",
        "nan",
    ],
)
def test_degenerate_input_is_invalid_never_nonfinite_accept(obj):
    y, x = np.indices((128, 128)) / 128
    car = 2 * np.pi * 28 * x
    ref = 50 * (1 + 0.4 * np.cos(car))
    o = {
        "noiseless": 50 * (1 + 0.4 * np.cos(car + 0.3 * np.sin(2 * np.pi * x))),
        "constant": np.full((128, 128), 50.0),
        "nan": np.full((128, 128), np.nan),
    }[obj]
    r = ref if obj != "constant" else np.full((128, 128), 50.0)
    recs = [analyse_pair(o, r, seed=i) for i in range(4)]
    d = decide(recs)
    assert d["decision"] == "invalid" and d["reason"] in ("invalid_input", "no_reliable_fringes")
    if d["reason"] == "invalid_input":
        assert d["estimate_rad"] is None and d["forecast_pairs"] is None
    else:
        assert np.isfinite(d["estimate_rad"])


def test_mismatched_shapes_are_invalid_input():
    recs = [analyse_pair(np.ones((128, 128)), np.ones((64, 64)))] * 4
    assert decide(recs)["reason"] == "invalid_input"


def test_assess_reports_both_snrs_and_null_forecast_for_invalid():
    from holotrust.assess import assess

    o, r, _ = simulate(2, counts=50, visibility=0.35, pairs=1)
    rep, _, _ = assess(o[0], r[0], carrier=(0, 28), radius=8)
    assert rep["status"] == "ok" and "sideband_snr_reference" in rep
    rep, phase, _ = assess(np.full((128, 128), 5.0), np.full((128, 128), 5.0), carrier=(0, 28), radius=8)
    assert rep["status"] == "invalid_input" and rep["pairs_forecast_for_tolerance"] is None and phase is None


def test_independent_reference_check_flags_persistent_bias_only():
    from holotrust.refcheck import reference_check
    from holotrust.twin import simulate_fresh_references

    out = {}
    for fault in ("reference_bias", "none"):
        _, refs, _, _ = simulate_scene(20202, counts=200, visibility=0.5, fault=fault)
        fresh = simulate_fresh_references(20202, counts=200, visibility=0.5, fault=fault)
        out[fault] = reference_check(refs, fresh)
    assert out["reference_bias"]["flag"] and not out["none"]["flag"]
    assert out["none"]["extra_frames"] == 4
