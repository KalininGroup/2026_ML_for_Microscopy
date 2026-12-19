"""Scoring rules, holdout seeds, harness rows, baselines."""

import math

import pytest

from microscopy import config, scoring
from microscopy.harness.cases import build_cases, is_holdout
from microscopy.harness.metrics import calibration, est_live_s, summarize
from microscopy.harness.runner import run_case
from microscopy.instrument.fake import FakeInstrument


def test_scoring_matches_challenge_formula():
    cid = "um-mems-width"
    assert scoring.quality(0.0, 0.02) == 1.0 and scoring.quality(0.02, 0.02) == 0.5 and scoring.quality(0.03, 0.02) == 0
    assert scoring.score(cid, 1.0, 0.0) == pytest.approx(1000.0)
    assert scoring.score(cid, 1.0, 500.0) == pytest.approx(1000 * math.exp(-1))
    assert scoring.score(cid, 1.0, 100.0, alarms=1) == pytest.approx(1000 * math.exp(-0.2) - 50)
    assert scoring.score(cid, 0.0, 10.0) == 0.0  # wrong = 0, no -100 with one attempt
    assert scoring.marginal_value_of_waiting(cid, 100, 10, 0.5, 0.5) < 0  # waiting without learning costs points


def test_holdout_seeds_skipped_by_default():
    cases, skipped = build_cases("fake", seeds=[1, 5, 10], challenge_ids=["um-asic-pad"])
    assert skipped == [5, 10] and [c.seed for c in cases] == [1]
    cases, skipped = build_cases("fake", seeds=[1, 5], challenge_ids=["um-asic-pad"], include_holdout=True)
    assert not skipped and len(cases) == 2 and is_holdout(5)


@pytest.mark.parametrize("module", ["align", "locate", "measure", "all"])
def test_harness_row_has_module_metrics(tmp_path, module):
    (case,), _ = build_cases("fake", seeds=[1], challenge_ids=["um-asic-pad"])
    row = run_case(case, module, tmp_path)
    assert row["error"] is None, row.get("traceback")
    assert {"wall_s", "est_live_s", "requests", "writes", "images", "dose_C", "touch_alarms"} <= set(row)
    assert sum(row["calls"].values()) == row["requests"]
    assert row["est_live_s"] == pytest.approx(est_live_s(row["calls"]), abs=0.01)
    expect = {"align": "focus_err_m", "locate": "pos_err_m", "measure": "rel_err", "all": "score_if_submitted"}[module]
    assert expect in row
    assert (tmp_path / "cases" / case.name / module / "trace.jsonl").exists()


def test_measure_baseline_passes_bond_pad(tmp_path):
    (case,), _ = build_cases("fake", seeds=[1], challenge_ids=["um-asic-pad"])
    row = run_case(case, "measure", tmp_path)
    assert row["correct"] and row["score_if_submitted"] > 0


def test_harness_blocks_locked_autos():
    inst = FakeInstrument.for_challenge("um-asic-pad", scored=False)
    inst.blocked_actions = {"autoFocus"}
    with pytest.raises(PermissionError):
        inst.act("autoFocus")


def test_calibration_and_summary():
    rows = [{"module": "all", "challenge_id": "um-asic-pad", "confidence": c, "correct": ok,
             "score_if_submitted": s} for c, ok, s in [(0.9, True, 800.0), (0.9, False, 0.0), (0.1, False, 0.0)]]
    cal = calibration(rows)
    assert cal["n"] == 3 and cal["accuracy"] == pytest.approx(1 / 3)
    s = summarize(rows)["modules"]["all"]
    assert s["expected_total_score"] == pytest.approx(800 / 3)


def test_signed_error_per_challenge():
    """Signed (not absolute) error per challenge, so a bias like the fake scene drawing features too wide shows up."""
    rows = [{"module": "measure", "challenge_id": "um-mems-width", "rel_err": e, "confidence": 0.5, "correct": False,
             "score_if_submitted": 0.0}
            for e in (0.10, 0.12)]
    rows += [{"module": "measure", "challenge_id": "um-asic-pad", "rel_err": float("nan"), "correct": None}]
    se = summarize(rows)["modules"]["measure"]["signed_error_per_challenge"]
    assert se["um-mems-width"]["n"] == 2 and se["um-mems-width"]["mean"] == pytest.approx(0.11)
    assert se["um-mems-width"]["min"] == pytest.approx(0.10) and se["um-mems-width"]["max"] == pytest.approx(0.12)
    assert se["um-asic-pad"]["n"] == 0 and math.isnan(se["um-asic-pad"]["mean"])


def test_every_challenge_has_a_measure_fov():
    from microscopy import challenges
    from microscopy.measure import FOV_M

    assert set(FOV_M) == set(challenges.challenge_ids())


def test_committed_mini_fixtures_run_in_the_harness(tmp_path):
    from microscopy import config

    root = config.ROOT / "fixtures" / "mini"
    if not root.exists():
        pytest.skip("fixtures/mini not present")
    cases, _ = build_cases("fixtures", specimens=["asic"], challenge_ids=["um-asic-pad"], fixtures_root=root)
    assert cases
    row = run_case(cases[0], "align", tmp_path)
    assert row["error"] is None, row.get("traceback")


def test_time_model_prices_each_call_kind():
    lat = config.LIVE_S_PER_CALL
    assert est_live_s({"acquire": 2, "set": 3, "wait": 1}) == pytest.approx(2 * lat["acquire"] + 3 * lat["set"] + lat["wait"])
    assert est_live_s({"something_new": 1}) == pytest.approx(lat["readouts"])  # unknown kinds cost a read
    assert lat["acquire"] > lat["set"] > lat["readouts"]  # an image costs far more than a read
