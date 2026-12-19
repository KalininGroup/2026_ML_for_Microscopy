from last.stopping import reserve_setting, select_action, uses_reserve


def test_stop_is_masked_only_before_full_budget_reserve():
    labels = [0, 1, 2]
    scores = [0.8, 0.1, 0.1]
    assert select_action(labels, scores, "L", 23, 25) == 0
    assert select_action(labels, scores, "L+E", 23, 25) == 0
    assert select_action(labels, scores, "L+E+F", 23, 25) == 1
    assert select_action(labels, scores, "L+E+F", 24, 25) == 0
    assert scores == [0.8, 0.1, 0.1]


def test_reserve_uses_different_stop_conditions_at_cap_minus_one():
    assert not uses_reserve("L", 1, 24, 25)
    assert not uses_reserve("L+E", 0, 24, 25)
    assert uses_reserve("L+E", 1, 24, 25)
    assert uses_reserve("L+E+F", 0, 24, 25)
    assert not uses_reserve("L+E+F", 1, 25, 25)


def test_reserve_ties_keep_first_acquisition_and_can_stay():
    first = (0, 0, 0)
    second = (1, 0, 0)
    scores = {first: 2.0, second: 3.0}
    assert reserve_setting(scores) == second
    scores[first] = 3.0
    assert reserve_setting(scores) == first
