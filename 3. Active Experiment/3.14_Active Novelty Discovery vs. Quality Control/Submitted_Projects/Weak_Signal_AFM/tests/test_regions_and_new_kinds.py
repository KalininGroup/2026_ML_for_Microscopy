"""Two tests of our own claims: the map inside the new regions, and artifact kinds the shape check was not written for."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import regions_and_new_kinds as study
import report_threshold
import simpler_methods
from novelty import ARTIFACT_KINDS
from twin import ArrayTwin

VOLTS = np.linspace(0, 1.25, 128)
CURVE = np.expm1(VOLTS / 0.3) / np.expm1(1.25 / 0.3) + 0.01


def test_the_new_kinds_are_not_the_four_we_built_the_shape_check_for():
    assert len(study.NEW_KINDS) == 5 and not set(study.NEW_KINDS) & set(ARTIFACT_KINDS)


@pytest.mark.parametrize("seed", range(5))
def test_each_new_kind_does_what_its_name_says(seed):
    bad = {kind: study.corrupt_new(CURVE, kind, np.random.default_rng(seed)) for kind in study.NEW_KINDS}
    for curve in bad.values():
        assert curve.shape == CURVE.shape and not np.allclose(curve, CURVE)
    for kind in ("contact lost midway", "gain step"):  # the first fifth is always untouched
        assert np.array_equal(bad[kind][:25], CURVE[:25])
    assert abs(bad["contact lost midway"][-10:].mean()) < 0.1 * CURVE[-10:].mean()
    assert 0.1 <= bad["gain step"][-1] / CURVE[-1] <= 0.5
    flips = bad["telegraph"] / CURVE
    assert len(np.unique(flips.round(9))) == 2 and 0.3 <= flips.min() <= 0.7 and flips.max() == pytest.approx(1)
    assert 0.05 < np.abs(bad["hum"] - CURVE).max() <= 0.3 * CURVE.max() + 1e-12
    assert np.allclose(np.diff(bad["leak"] - CURVE, 2), 0, atol=1e-12) and bad["leak"][-1] >= 1.5 * CURVE[-1]


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown artifact"):
        study.corrupt_new(CURVE, "spike", np.random.default_rng(0))


def test_the_twin_adds_and_logs_only_new_kinds():
    plain = ArrayTwin(np.ones((20, 20)), np.ones((20, 20))[..., None] * CURVE, VOLTS)
    twin = study.NewKindTwin(plain, rate=1.0, seed=1)
    for col in range(20):
        twin.measure(5, col)
    assert {kind for *_, kind in twin.log} <= set(study.NEW_KINDS) and len(twin.log) == 20
    clean = study.NewKindTwin(plain, rate=0.0, seed=1)
    assert np.array_equal(clean.measure(5, 5), CURVE) and clean.log == [(5, 5, None)]


def test_errors_inside_and_outside_use_the_spread_of_the_whole_map():
    truth, inside = np.array([0.0, 2.0, 0.0, 2.0]), np.array([True, True, False, False])
    errors = study.errors(truth + [3.0, 3.0, 1.0, 1.0], truth, inside)
    assert errors == pytest.approx({"map_error": np.sqrt(5), "error_inside": 3.0, "error_outside": 1.0})


def test_a_confirmed_reading_keeps_its_full_weight():
    x = np.linspace(0, 1, 20)[:, None]
    y = np.sin(3 * x[:, 0]); y[10] += 5
    kept = study.robust_fit(x, y, np.arange(20) == 10)
    assert kept.weights[10] == 1 and study.robust_fit(x, y, np.zeros(20, bool)).weights[10] < 0.5


@pytest.fixture(scope="module")
def spread_100():
    return {(row["question"], row["method"]): row for row in study.trial(("spread", 100))}


def test_one_scan_holds_every_question_and_method(spread_100):
    assert list(spread_100) == list(study.CASES)


def test_a_weighted_final_map_does_not_change_what_was_measured(spread_100):
    for question in study.TWINS:
        ours, both = spread_100[question, "four checks"], spread_100[question, "checks + Student-t"]
        assert (ours["injected"], ours["confirmed"], ours["region_readings"]) == (both["injected"], both["confirmed"], both["region_readings"])


def saved(question, method):
    return {(r["strategy"], r["seed"]): r for r in study.load() if (r["question"], r["method"]) == (question, method) and int(r["seed"]) < 200}


def test_the_saved_scans_are_the_published_ones():
    """Same seeds, so the numbers of the README and of simpler-methods.md have to come out again."""
    sweep = {(r["strategy"], r["seed"]): r for r in report_threshold.load() if float(r["z"]) == 3.0 and int(r["seed"]) >= 100}
    older = {(r["strategy"], r["seed"]): r for r in simpler_methods.load()
             if r["method"] == "Student-t" and int(r["seed"]) >= 100}
    for method, known in (("four checks", sweep), ("Student-t", older)):
        rows = saved("four kinds", method)
        assert rows.keys() == known.keys() and len(rows) == 400
        assert max(abs(float(rows[key]["map_error"]) - float(known[key]["map_error"])) for key in known) < 1e-5
        assert all(rows[key]["caught"] == known[key]["caught"] for key in known)


def test_the_kinds_table_adds_up_to_the_total():
    rows = [row for row in study.load() if int(row["seed"]) in study.SAME_SEEDS]
    line = next(line for line in study.kinds_table(rows).splitlines() if line.startswith("| four checks |"))
    counts = [[int(n) for n in cell.split(" of ")] for cell in line.strip("| ").split(" | ")[1:]]
    assert len(counts) == 5 and [sum(column) for column in zip(*counts)] == [443, 1160]
