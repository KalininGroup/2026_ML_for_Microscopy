import itertools

import pytest

np = pytest.importorskip("numpy")
observations = pytest.importorskip("last.observations")
MOVES = observations.MOVES
Episode = observations.Episode
observe = observations.observe
oracle_action = observations.oracle_action


def test_oracle_corrects_first_largest_axis_by_at_most_two_steps():
    assert oracle_action((0, 0, 0)) == 0
    for position in itertools.product(range(-6, 7), repeat=3):
        if not any(position):
            continue
        errors = [abs(coordinate) for coordinate in position]
        axis = errors.index(max(errors))
        expected = [0, 0, 0]
        expected[axis] = -np.sign(position[axis]) * min(2, errors[axis])
        assert MOVES[oracle_action(position)] == tuple(expected), position


@pytest.mark.parametrize(
    ("position", "action"),
    [((2, -2, 0), 1), ((0, 1, -1), 6), ((-1, 0, 1), 3), ((0, 0, -2), 12)],
)
def test_oracle_ties_and_action_ids(position, action):
    assert oracle_action(position) == action


def episode_with_two_moves(best_channel_tie: bool):
    episode = Episode(np.array([1.0, 10.0, 0.0]), 25)
    episode.acquired((1, 0, 0), np.array([3.0, 20.0, 0.0]))
    latest = 3.0 if best_channel_tie else 2.0
    episode.acquired((1, 1, 0), np.array([latest, 30.0, 0.0]))
    return episode


def test_observation_layout_is_frozen():
    episode = episode_with_two_moves(best_channel_tie=False)
    vector = observe(episode, [0, 1], np.zeros(2), np.ones(2))
    neighbors = np.zeros((12, 3))
    neighbors[2] = [1, 1, -10]  # offset (0, -1, 0) reaches the acquired (1, 0, 0)
    history = np.zeros((5, 5))
    history[0] = [1, -10, 0, -1, 0]
    history[1] = [-1, -20, -1, -1, 0]
    expected = np.concatenate(
        [
            [2, 30],
            [1, 20],
            neighbors.ravel(),
            history.ravel(),
            [1, -10],
            [0, -1, 0],
            [3],
        ]
    )
    assert vector.dtype == np.float64
    assert vector.tolist() == expected.tolist()


def test_best_frame_ties_keep_first_acquisition():
    episode = episode_with_two_moves(best_channel_tie=True)
    vector = observe(episode, [0, 1], np.zeros(2), np.ones(2))
    assert vector[-6:].tolist() == [0, -10, 0, -1, 0, 3]
