"""Adapter for the BEACON baseline from the playground's pinned SEM-FASTGym."""
import sys
from functools import lru_cache

import numpy as np
from threadpoolctl import threadpool_limits

import rl_agent

# Fixed choices from the benchmark grid. Radius two stays inside the simulator margin.
PARAMS = dict(r=2, init_size=5, iterations=15, ucb=2.0, noise_level=0.01)
CAP = 1 + 2 + PARAMS["init_size"] + PARAMS["iterations"] + 1
SEED = 11


@lru_cache(maxsize=1)
def controller(data):
    # Install the same lightweight sem_fastgym package used by the RL adapter first.
    rl_agent.simulator(data)
    sys.path.insert(0, str(rl_agent.REPO))
    try:
        from baselines.methods import beacon
    finally:
        sys.path.pop(0)
    return beacon


def normvar(image):
    pixels = image.astype(np.float64)
    return float(pixels.var() / max(pixels.mean(), 1e-9) ** 2)


@lru_cache(maxsize=4096)
def score(data, volume, offset):
    return normvar(rl_agent.frame(data, volume, offset))


class Episode:
    """Expose only relative positions and requested measurements to the optimizer."""
    def __init__(self, measure):
        self.pos = (0, 0, 0)
        self.measure = measure
        self.trace = []

    def move(self, pos):
        self.pos = tuple(map(int, pos))

    def value(self, name, pos):
        if name != "measure__normvar":
            raise ValueError(name)
        # SEM-FASTGym Episode.acquire reuses the initial frame on its first read.
        if self.trace and self.start_unread and tuple(pos) == (0, 0, 0):
            self.start_unread = False
            return self.initial
        n = len(self.trace)
        if n == 0:
            note = "Starting image"
        elif n <= 2:
            note = "Calibrate the score range at both corners and the starting point"
        elif n <= 2 + PARAMS["init_size"]:
            note = "Sample a random setting to initialize the Gaussian process"
        else:
            note = "Choose the highest predicted score plus twice its uncertainty"
        at = tuple(map(int, pos))
        value = self.measure(at)
        if n == 0:
            self.initial = value
            self.start_unread = True
        self.trace.append((at, f"{note}. Normalized variance {value:.5g}."))
        return value


def search(optimizer, measure):
    episode = Episode(measure)
    episode.value("measure__normvar", episode.pos)
    with threadpool_limits(limits=1, user_api="blas"):
        final = optimizer(episode, PARAMS, np.random.default_rng(SEED))
    return episode.trace, final
