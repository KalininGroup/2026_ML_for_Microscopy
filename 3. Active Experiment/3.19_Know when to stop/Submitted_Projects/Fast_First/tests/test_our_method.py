"""Tests for our own method (the scripts/measure_* and scripts/trust_* files).

They run on small made-up photos, so the real dataset is not needed.
The most important one is test_hidden_answers_do_not_change_our_decisions:
it checks that our test is fair, so the hidden specimen's answers cannot leak in.
"""

from itertools import combinations

import numpy as np
import pytest
from reliable_sem.core import Dataset
from reliable_sem.demo import make_demo

import measure_dark_smooth as dark_smooth
import measure_darkness
from trust_budget_curve import most_worrying
from trust_nudge import nudge_test
from trust_rule import (
    choose_limits,
    choose_measurement_settings,
    describe_region,
    random_upgrade_error,
    wants_slow_photo,
)


def decide_for_hidden_specimen(regions, hidden):
    """Do what scripts/save_trust_results.py does for one hidden specimen."""
    fast_scores, slow_scores = {}, {}
    for region in regions:
        name = region["roi"]
        fast_scores[name] = dark_smooth.make_scores(measure_darkness.load_photo(name, "bse_low"))
        slow_scores[name] = dark_smooth.make_scores(measure_darkness.load_photo(name, "bse_high"))

    training = [r for r in regions if r["specimen"] != hidden]
    testing = [r for r in regions if r["specimen"] == hidden]
    settings = choose_measurement_settings(training, fast_scores, slow_scores)
    training_infos = [describe_region(r, settings, fast_scores, slow_scores) for r in training]
    limits = choose_limits(training_infos)
    infos = [describe_region(r, settings, fast_scores, slow_scores) for r in testing]

    # Everything we decide or report, without the errors (those may use the answers).
    decisions = [settings, limits, most_worrying(infos, 1)]
    for info in infos:
        decisions.append((info["name"], info["fast_guess"], info["slow_guess"],
                          info["nudge"], info["disagree"], wants_slow_photo(info, *limits)))
    errors = [info["fast_error"] for info in infos]
    return decisions, errors


@pytest.mark.parametrize("hidden", ["synthetic_0", "synthetic_1", "synthetic_2"])
def test_hidden_answers_do_not_change_our_decisions(tmp_path, monkeypatch, hidden):
    make_demo(tmp_path, side=64)
    monkeypatch.setattr(measure_darkness, "DATA", tmp_path)
    regions = Dataset(tmp_path).regions
    decisions_before, errors_before = decide_for_hidden_specimen(regions, hidden)

    # Turn the hidden specimen's answers upside down: carbide becomes metal and back.
    for region in regions:
        if region["specimen"] == hidden:
            answer_file = tmp_path / "labels" / f"{region['roi']}.npy"
            np.save(answer_file, ~np.load(answer_file))
    decisions_after, errors_after = decide_for_hidden_specimen(regions, hidden)

    assert decisions_after == decisions_before  # no setting, guess or decision moved
    assert errors_after != errors_before  # but the score did, so the swap really happened


def test_ranks_keep_the_order_and_go_from_0_to_1():
    ranks = dark_smooth.to_ranks(np.array([[30.0, 10.0], [20.0, 40.0]]))
    assert ranks == pytest.approx(np.array([[2 / 3, 0], [1 / 3, 1]]))


def test_nudge_is_calm_on_a_clear_split_and_worried_on_a_smooth_ramp():
    two_tones = np.full((100, 100), 200.0)
    two_tones[:, :30] = 50.0  # 30% dark
    guess, calm = nudge_test(two_tones, 1)
    assert guess == pytest.approx(30, abs=1)

    ramp = np.tile(np.linspace(0, 255, 100), (100, 1))  # no valley between dark and light
    _, worried = nudge_test(ramp, 1)
    assert calm < 2 < worried


def test_two_clues_find_a_dark_smooth_patch_in_grainy_metal():
    rng = np.random.default_rng(0)
    photo = 160 + rng.normal(0, 25, (200, 200))  # bright, grainy metal
    photo[:, :80] = 80 + rng.normal(0, 2, (200, 80))  # dark, smooth carbide: 40%
    scores = dark_smooth.make_scores(photo)
    assert dark_smooth.measure_carbide_percent(scores, 4, 0.5) == pytest.approx(40, abs=5)


def make_info(name, nudge, disagree, fast_error, slow_error):
    return {"name": name, "nudge": nudge, "disagree": disagree,
            "fast_error": fast_error, "slow_error": slow_error}


def test_limits_stay_within_the_budget():
    # The slow photo is perfect everywhere, so without a budget we would buy all 4.
    infos = [make_info("a", 30, 0, 40, 0), make_info("b", 0, 40, 30, 0),
             make_info("c", 12, 12, 20, 0), make_info("d", 8, 8, 10, 0)]
    n_limit, d_limit = choose_limits(infos, max_slow_share=0.5)
    bought = [info["name"] for info in infos if wants_slow_photo(info, n_limit, d_limit)]
    assert bought == ["a", "b"]  # half of the regions, and the two with the biggest gain


def test_worry_is_the_bigger_of_the_two_lights():
    infos = [make_info("a", 10, 1, 0, 0), make_info("b", 2, 30, 0, 0), make_info("c", 20, 3, 0, 0)]
    assert most_worrying(infos, 2) == ["b", "c"]


def test_random_comparison_is_the_exact_average_over_all_picks():
    infos = [make_info("a", 0, 0, 48, 2), make_info("b", 0, 0, 0, 11),
             make_info("c", 0, 0, 7, 5), make_info("d", 0, 0, 10, 3)]
    for slow_count in range(5):
        errors = []
        for picked in combinations(range(4), slow_count):
            kept = [info["slow_error"] if i in picked else info["fast_error"]
                    for i, info in enumerate(infos)]
            errors.append(np.mean(kept))
        assert random_upgrade_error(infos, slow_count) == pytest.approx(np.mean(errors))
