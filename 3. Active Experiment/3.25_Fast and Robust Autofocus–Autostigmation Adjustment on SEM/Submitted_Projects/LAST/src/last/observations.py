"""Observation vector and imitation oracle for the learned LAST search policy.

The model sees only frames this episode actually acquired: features of the current frame,
differences to acquired neighbours and recent frames, their episode-relative commanded offsets,
the best acquired frame so far and the number of distinct settings visited. Never the target,
volume id, bounds or unseen frames. Scan charges and the cap are applied by the controller
(`last.stopping`), not passed to the model. Actions follow the upstream full13 set: STOP and
moves of 1 or 2 steps along focus, stigmator X or stigmator Y. Every move is one paid scan.
"""

from __future__ import annotations

import numpy as np

from .protocol import Position, add

MOVES = [
    None,
    (-2, 0, 0),
    (-1, 0, 0),
    (1, 0, 0),
    (2, 0, 0),
    (0, -2, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 2, 0),
    (0, 0, -2),
    (0, 0, -1),
    (0, 0, 1),
    (0, 0, 2),
]
AXIS_ACTIONS = {0: (1, 2, 3, 4), 1: (5, 6, 7, 8), 2: (9, 10, 11, 12)}
NEIGHBOR_OFFSETS = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
    (-2, 0, 0),
    (2, 0, 0),
    (0, -2, 0),
    (0, 2, 0),
    (0, 0, -2),
    (0, 0, 2),
]
HISTORY_LENGTH = 5


def oracle_action(position: Position) -> int:
    """Upstream baselines/imitation.py oracle, with the target at the origin.

    Correct the axis with the largest error first (the earliest axis on ties), by two steps
    when at least two away.
    """
    correction = [-coordinate for coordinate in position]
    if not any(correction):
        return 0
    axis = int(np.argmax(np.abs(correction)))
    distance = correction[axis]
    neg_two, neg_one, pos_one, pos_two = AXIS_ACTIONS[axis]
    if distance > 0:
        return pos_two if distance >= 2 else pos_one
    return neg_two if distance <= -2 else neg_one


def load_table(path):
    z = np.load(path)
    return (
        {tuple(int(v) for v in p): f for p, f in zip(z["pos"], z["feats"])},
        [int(h) for h in z["half"]],
        z,
    )


class Episode:
    """Policy-side memory of what was acquired, keyed by offset relative to the start.

    ``u`` is the current acquired offset, ``steps`` the scans charged so far, ``seen`` maps each
    acquired offset to its features (insertion order is acquisition order), ``past`` lists every
    acquisition in order and ``f0`` holds the first frame's features.
    """

    def __init__(self, f0: np.ndarray, cap: int) -> None:
        self.u = (0, 0, 0)
        self.cap = cap
        self.steps = 1
        self.seen = {(0, 0, 0): f0}
        self.past = [((0, 0, 0), f0)]
        self.f0 = f0
        self.pstop = {}

    def acquired(self, u: Position, f: np.ndarray) -> None:
        self.u = u
        self.steps += 1
        self.seen[u] = f
        self.past.append((u, f))


def observe(
    episode: Episode, channels: list[int], mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Concatenate the model input in its frozen layout.

    Blocks, in order: standardized current features; change since the first frame; for each
    neighbour offset an acquired flag and feature difference (zeros when not acquired); the last
    five earlier acquisitions, newest first, as feature difference and relative offset (zeros
    when fewer); the best acquired frame by channel 0 as feature difference and relative offset;
    and the number of distinct acquired settings.
    """
    position = episode.u
    current = episode.seen[position][channels]
    n = len(channels)
    parts = [(current - mean) / std, current - episode.f0[channels]]
    neighbors = np.zeros((len(NEIGHBOR_OFFSETS), 1 + n))
    for row, offset in enumerate(NEIGHBOR_OFFSETS):
        neighbor = episode.seen.get(add(position, offset))
        if neighbor is not None:
            neighbors[row, 0] = 1
            neighbors[row, 1:] = neighbor[channels] - current
    parts.append(neighbors.ravel())
    history = np.zeros((HISTORY_LENGTH, n + 3))
    earlier = reversed(episode.past[-HISTORY_LENGTH - 1 : -1])
    for row, (setting, features) in enumerate(earlier):
        history[row, :n] = features[channels] - current
        history[row, n:] = [s - c for s, c in zip(setting, position)]
    parts.append(history.ravel())
    best_setting, best_features = max(episode.seen.items(), key=lambda item: item[1][0])
    parts.append(best_features[channels] - current)
    parts.append(np.array([b - c for b, c in zip(best_setting, position)], float))
    parts.append(np.array([len(episode.seen)], float))
    return np.concatenate(parts)
