"""Three hard questions: the closest earlier method, a bad reading with a normal shape, and repeats that vary."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mexpsimu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_threshold
import robustness
from novelty import check_shape
from twin import ArrayTwin

VOLTS = np.linspace(0, 1.25, 128)
SHAPE = np.expm1(VOLTS / 0.3) / np.expm1(1.25 / 0.3)


def log_end(curve):
    return float(np.log10(max(curve[-10:].mean(), 1e-13)))


class WeakCalls(ArrayTwin):
    """A smooth sample. The measurements with the given numbers (1 is the first) read a thousand times too low."""

    def __init__(self, weak):
        rows, cols = np.mgrid[0:20, 0:20]
        height = 1 + 0.2 * np.sin(rows / 5) * np.cos(cols / 6)
        super().__init__(height, height[..., None] * SHAPE, VOLTS)
        self.weak = set(weak)

    def measure(self, row, col):
        curve = super().measure(row, col)
        return curve * (1e-3 if self.n_measured in self.weak else 1)


def test_a_weak_reading_has_a_normal_shape_and_is_logged():
    twin = robustness.WeakReadingTwin(WeakCalls([]), rate=1.0, seed=3)
    curve, clean = twin.measure(10, 10), WeakCalls([]).measure(10, 10)
    ratio = curve[-1] / clean[-1]
    assert 0.05 <= ratio <= 0.3 and np.allclose(curve, ratio * clean)
    assert check_shape(curve) is None and twin.log == [(10, 10, "weak reading")]
    assert robustness.WeakReadingTwin(WeakCalls([]), rate=0.0).measure(10, 10)[-1] == clean[-1]


def test_a_surprise_that_the_next_point_does_not_share_is_thrown_away():
    run = robustness.surprise_rule(WeakCalls([12]), log_end, "spread", n_seed=10, budget=10, seed=0, z=3.0)
    assert run.roles[11] == "chosen" and run.roles[12] == "neighbour"
    assert np.abs(run.measured[12] - run.measured[11]).sum() == 1  # the pixel right next to it
    assert run.decisions[11] == "artifact" and not run.used[11]
    assert run.decisions[12] == "normal" and run.used[12]


def test_a_surprise_that_the_next_point_shares_is_kept_and_followed():
    run = robustness.surprise_rule(WeakCalls([12, 13]), log_end, "spread", n_seed=10, budget=10, seed=0, z=3.0)
    assert run.decisions[11:13] == ["novelty", "novelty"] and run.used[11] and run.used[12]
    assert run.roles[13] == "neighbour"  # keep measuring here until nothing surprises


def test_the_rule_spends_the_same_budget_and_scores_the_final_map():
    run = robustness.surprise_rule(WeakCalls([]), log_end, "random", n_seed=10, budget=15, seed=1, z=3.0)
    assert len(run.measured) == len(run.roles) == len(run.decisions) == 25
    assert run.rmse == pytest.approx(np.sqrt(np.mean((run.prediction - run.truth) ** 2)))


def test_lone_points_are_those_whose_neighbours_did_not_agree():
    run = SimpleNamespace(decisions=["normal", "one pixel", "one pixel", "artifact", "artifact", "unconfirmed", "unconfirmed"],
                          reasons=["", "repeats; neighbours differ", "repeat", "did not repeat", "spike", "second reading was an artifact",
                                   "no budget left to measure again"])
    # real, real, real, real, real, added artifact, real
    assert robustness.lone_points(run, [None] * 5 + ["lost contact", None]) == {"lone_real": 3, "lone_lost": 1}


@pytest.fixture(scope="module")
def spread_100():
    return {(row["question"], row["method"]): row for row in robustness.trial(("spread", 100))}


def test_one_scan_holds_every_question_and_method(spread_100):
    assert list(spread_100) == list(robustness.CASES)
    assert len({row["injected"] for (question, _), row in spread_100.items() if question == "weak readings"}) == 1


def test_the_four_checks_are_the_ones_of_the_readme(spread_100):
    known = next(r for r in report_threshold.load() if (r["z"], r["strategy"], r["seed"]) == ("3.0", "spread", "100"))
    row = spread_100["four kinds", "four checks"]
    assert row["map_error"] == pytest.approx(float(known["map_error"]), rel=1e-3)
    assert (row["injected"], row["caught"], row["false_alarms"]) == (int(known["injected"]), int(known["caught"]), int(known["false_alarms"]))


def test_the_saved_scans_are_those_of_the_threshold_sweep():
    sweep = {(r["strategy"], r["seed"]): r for r in report_threshold.load() if float(r["z"]) == 3.0}
    saved = {(r["strategy"], r["seed"]): r for r in robustness.load() if (r["question"], r["method"]) == ("four kinds", "four checks")}
    assert saved.keys() == sweep.keys()
    assert max(abs(float(saved[key]["map_error"]) - float(sweep[key]["map_error"])) for key in sweep) < 1e-6
