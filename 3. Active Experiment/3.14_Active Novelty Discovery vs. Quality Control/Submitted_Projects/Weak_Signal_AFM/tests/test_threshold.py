"""The threshold sweep's scoring: what counts as found, as confirmed, and as an extra measurement."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_threshold
import threshold_sweep


def mask_at(*points):
    mask = np.zeros((6, 6), bool)
    for point in points:
        mask[point] = True
    return mask


MASKS = {"left": mask_at((1, 1), (1, 2)), "right": mask_at((4, 4))}


def checked_run(steps):
    """steps: (pixel, role, decision, injected artifact or None) per measurement, in order."""
    pixels, roles, decisions, artifacts = zip(*steps)
    return SimpleNamespace(measured=np.array(pixels), roles=list(roles), decisions=list(decisions), rmse=0.5,
                           used=np.array([d != "artifact" for d in decisions]), truth=np.array([0.0, 2.0])), list(artifacts)


def test_score_counts_a_region_once_and_an_odd_point_without_its_neighbours():
    run, artifacts = checked_run([((1, 1), "chosen", "novelty", None), ((1, 2), "neighbour", "novelty", None),
                                  ((0, 0), "chosen", "normal", None), ((3, 0), "follow-up", "novelty", None)])
    row = threshold_sweep.score(run, artifacts, MASKS)
    assert (row["measured_left"], row["confirmed_left"]) == (1, 1)
    assert (row["measured_right"], row["confirmed_right"]) == (0, 0)
    assert (row["novel_inside"], row["novel_outside"], row["novel_artifact"]) == (1, 1, 0)


def test_score_does_not_credit_an_injected_artifact_as_a_discovery():
    run, artifacts = checked_run([((4, 4), "chosen", "novelty", "spike"), ((0, 0), "chosen", "artifact", "spike"),
                                  ((0, 1), "chosen", "artifact", None)])
    row = threshold_sweep.score(run, artifacts, MASKS)
    assert (row["measured_right"], row["confirmed_right"]) == (1, 0)
    assert (row["novel_inside"], row["novel_outside"], row["novel_artifact"]) == (0, 0, 1)
    assert (row["injected"], row["caught"], row["false_alarms"]) == (2, 1, 1)


def test_score_counts_neighbours_and_repeats_as_extra_but_follow_ups_apart():
    run, artifacts = checked_run([((0, 0), "seed", "normal", None), ((0, 1), "neighbour", "normal", None),
                                  ((0, 2), "neighbour", "normal", None), ((0, 0), "repeat", "one pixel", None),
                                  ((3, 3), "follow-up", "normal", None)])
    row = threshold_sweep.score(run, artifacts, MASKS)
    assert (row["neighbours"], row["repeats"], row["follow_ups"]) == (2, 1, 1)
    assert row["map_error"] == pytest.approx(0.5)  # error 0.5 over a spread of 1


def result(z, seed, confirmed, error, strategy="random"):
    row = dict.fromkeys(report_threshold.COUNTS, 0)
    row.update(z=z, strategy=strategy, seed=seed, map_error=error, plain_error=1.0, confirmed_conducting=confirmed, neighbours=3)
    return {key: str(value) for key, value in row.items()}  # as read back from the CSV


def test_summary_adds_counts_and_pairs_map_errors_by_run():
    rows = [result(2.0, 0, 1, 0.8), result(2.0, 1, 1, 0.6), result(3.0, 0, 0, 0.9), result(3.0, 1, 1, 1.1)]
    low, default = report_threshold.summarise(rows)
    assert (low["z"], default["z"]) == (2.0, 3.0)
    assert (low["runs"], low["confirmed_conducting"], low["neighbours"]) == (2, 2, 6)
    assert low["change"] == pytest.approx(-0.3) and low["change_se"] == pytest.approx(0.1) and low["better_in"] == 2
    assert default["change"] == pytest.approx(0.0) and default["better_in"] == 1


def test_summary_refuses_thresholds_that_were_not_run_on_the_same_seeds():
    with pytest.raises(ValueError, match="same runs"):
        report_threshold.summarise([result(2.0, 0, 1, 0.8), result(3.0, 1, 0, 0.9)])


def test_standard_error_treats_strategies_that_share_a_seed_as_one_observation():
    rows = [result(3.0, seed, 0, error, strategy) for seed, error in ((0, 0.8), (1, 0.6)) for strategy in ("random", "spread")]
    (row,) = report_threshold.summarise(rows)
    assert row["runs"] == 4
    assert row["change_se"] == pytest.approx(0.1)  # two seeds at -0.2 and -0.4, not four independent runs


def test_each_threshold_is_compared_with_the_default_on_the_same_seeds():
    rows = [result(2.0, 0, 1, 0.8), result(2.0, 1, 1, 0.6), result(3.0, 0, 0, 0.9), result(3.0, 1, 1, 0.9)]
    low, default = report_threshold.summarise(rows)
    assert low["error_vs_default"] == pytest.approx((-0.2, 0.1))
    assert low["confirmed_vs_default"] == pytest.approx((0.5, 0.5))
    assert default["error_vs_default"] == (0.0, 0.0) and default["confirmed_vs_default"] == (0.0, 0.0)
