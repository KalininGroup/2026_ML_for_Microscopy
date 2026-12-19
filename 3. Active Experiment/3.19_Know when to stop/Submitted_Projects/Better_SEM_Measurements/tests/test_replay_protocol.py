import json
import os
from pathlib import Path

import numpy as np
import pytest

from reliable_sem.core import Dataset, Replay
from rf_sem.evaluate import (ForestFits, decision_rows, evaluate_runs, predict_fold,
                             projected_cost, write_csv)
from rf_sem.forest import Estimate
from rf_sem.policy import HIGH_BSE, HIGH_SE, LOW, cutoff_for_zero_wrong, sequential


CONFIG = Path(__file__).resolve().parents[1] / "config_frozen.json"


def make_region(specimen, index, shape=(16, 16)):
    return {
        "specimen": specimen,
        "roi": f"{specimen}_{index}",
        "crop_yxhw": [0, 0, *shape],
        "views": {LOW: {"dwell_s": (0.3 if index % 2 == 0 else 0.5) * 1e-6},
                  HIGH_BSE: {"dwell_s": 1e-5}, HIGH_SE: {"dwell_s": 1e-5},
                  "se_low": {"dwell_s": 0.5e-6}},
    }


class ToyDataset:
    def __init__(self):
        self.regions = [make_region(specimen, index) for specimen in "ABC" for index in range(4)]
        self.images, self.labels = {}, {}
        rng = np.random.default_rng(50)
        for index, region in enumerate(self.regions):
            roi = region["roi"]
            signal = rng.random((16, 16))
            self.labels[roi] = signal > 0.72 + 0.01 * index
            for view in region["views"]:
                self.images[roi, view] = signal + 0.25 * rng.random(signal.shape)

    def image(self, roi, view):
        return self.images[roi, view]

    def label(self, roi):
        return self.labels[roi]

    folds = Dataset.folds


class ReplaceReference:
    """Replace held-out labels in memory and record any attempted early label read."""

    def __init__(self, dataset, regions, replace):
        self.dataset = dataset
        self.image = dataset.image
        self.held_out = {r["roi"]: tuple(r["crop_yxhw"][-2:]) for r in regions}
        self.replace = replace
        self.scoring = False

    def label(self, roi):
        if roi not in self.held_out:
            return self.dataset.label(roi)
        assert self.scoring, f"outer label opened during prediction: {roi}"
        if not self.replace:
            return self.dataset.label(roi)
        return np.random.default_rng(42 + sorted(self.held_out).index(roi)).random(
            self.held_out[roi]
        ) >= 0.5


def check_seed_costs(rows):
    totals = {}
    for row in rows:
        key = row["upgrade_fraction_cap"], row["policy"], row["seed"]
        totals[key] = totals.get(key, 0.0) + row["cost_proxy_roi"]
    for (tier, name, seed), value in totals.items():
        if seed is not None:
            baseline = "rf_sequential" if name.startswith("rf_") else "starter_gate"
            assert value == pytest.approx(totals[tier, baseline, None], rel=1e-12)


def assert_label_invariance(dataset, config, tmp_path, jobs):
    normal_fits, replaced_fits = (ForestFits(config, jobs), ForestFits(config, jobs))
    for held_out, train, test in dataset.folds():
        normal = ReplaceReference(dataset, test, replace=False)
        replaced = ReplaceReference(dataset, test, replace=True)
        normal_runs, normal_cutoffs = predict_fold(normal, held_out, train, test, normal_fits)
        replaced_runs, replaced_cutoffs = predict_fold(replaced, held_out, train, test, replaced_fits)
        assert normal_cutoffs == replaced_cutoffs
        first, second = tmp_path / "normal.csv", tmp_path / "replaced.csv"
        write_csv(first, decision_rows(normal_runs))
        write_csv(second, decision_rows(replaced_runs))
        assert first.read_bytes() == second.read_bytes()
        compared = set()
        for a, b in zip(normal_runs, replaced_runs, strict=True):
            for original, changed in zip(a.decisions, b.decisions, strict=True):
                x, y = original.estimate.mask, changed.estimate.mask
                key = id(x), id(y)
                if key not in compared:
                    np.testing.assert_array_equal(x, y)
                    compared.add(key)
        check_seed_costs(decision_rows(normal_runs))
        normal.scoring = replaced.scoring = True
        score_a = list(evaluate_runs(normal_runs, normal.label, config["tolerance_pp"]))
        score_b = list(evaluate_runs(replaced_runs, replaced.label, config["tolerance_pp"]))
        assert any(a["reference_fraction"] != b["reference_fraction"]
                   for a, b in zip(score_a, score_b, strict=True))


def test_replacing_outer_references_keeps_predictions_decisions_and_requests_byte_identical(tmp_path):
    config = json.loads(CONFIG.read_text())
    config["forest"].update(n_estimators=5, max_depth=5, min_samples_leaf=2)
    config["pixel_sampling"]["per_training_image"] = 128
    assert_label_invariance(ToyDataset(), config, tmp_path, jobs=1)


@pytest.mark.real_data
def test_real_outer_references_can_be_randomized_without_changing_the_blind_trace(tmp_path):
    data = os.environ.get("SEM_TEST_DATA")
    if data is None:
        pytest.skip("set SEM_TEST_DATA to the stage-1 processed data directory")
    assert_label_invariance(Dataset(data), json.loads(CONFIG.read_text()), tmp_path, jobs=4)


@pytest.mark.parametrize("index, low_dwell_us", [(0, 0.3), (1, 0.5)])
def test_cost_matches_starter_replay_and_charges_both_high_views(index, low_dwell_us):
    shape = (32, 24)
    pixels = np.prod(shape)
    region = make_region("A", index, shape)
    views = (LOW, HIGH_BSE, HIGH_SE)
    loader = lambda roi, view: np.zeros(shape)
    replay = Replay(region, loader, budget=projected_cost(region, *views))
    for view, expected_us in zip(views, (low_dwell_us, low_dwell_us + 10, low_dwell_us + 20), strict=True):
        observed = replay.request(view)
        assert observed.accumulated_cost == pytest.approx(expected_us * pixels)
        assert replay.request(view) is observed
        assert replay.cost == pytest.approx(expected_us * pixels)
    with pytest.raises(ValueError, match="budget"):
        replay.request("se_low")
    assert replay.requested == list(views)
    assert replay.cost == projected_cost(region, *views)


def test_sequential_requests_use_only_the_current_roi_and_available_slots():
    regions = [make_region("A", index) for index in range(3)]
    calls = []

    def load(roi, view):
        calls.append((roi, view))
        return np.zeros((16, 16))

    class Observations:
        def low(self, roi, replay):
            replay.request(LOW)
            return Estimate(0.1, None), 1 if roi == "A_0" else 6

        def high_pair(self, roi, replay):
            replay.request(HIGH_BSE)
            replay.request(HIGH_SE)
            return Estimate(0.2, None), 1

    decisions = sequential(regions, load, Observations(), {"low": 3, "high_pair": 3}, slots=1)
    assert calls == [("A_0", LOW), ("A_1", LOW), ("A_1", HIGH_BSE), ("A_1", HIGH_SE), ("A_2", LOW)]
    assert [d.actions for d in decisions] == [("accept",), ("upgrade", "accept"), ("hold",)]
    for region, decision in zip(regions, decisions, strict=True):
        assert decision.cost == projected_cost(region, *decision.requested)


def test_calibration_keeps_risk_ties_together_and_rejects_empty_prefix():
    risks = [1, 2, 2, 3]
    assert cutoff_for_zero_wrong(risks, [5, 4, 5.1, 1], 5) == 1
    assert cutoff_for_zero_wrong(risks, [5.1, 4, 1, 1], 5) is None
    assert cutoff_for_zero_wrong(risks, [5, 4, 1, 1], 5) == 3
