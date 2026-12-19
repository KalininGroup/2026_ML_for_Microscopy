from collections.abc import Callable
from itertools import product
from typing import NamedTuple

import numpy as np

from cascade_sol.config import BranchConfig
from cascade_sol.data.branches import (
    arrival_filling,
    far_branch_energy_mev,
    far_branch_motion_mev,
    splitting_mev,
)
from cascade_sol.data.sources import CascadeMap

HIGHEST_FAR_BRANCH_MEV = BranchConfig().far_branch_energies_mev[1]
ENERGY_SMOOTHINGS_MEV = (1.5, 2, 3)
WAYS_TO_READ = [
    BranchConfig(
        energy_smoothing_mev=smoothing,
        neutral_filling_limit=neutral_limit,
        fermi_level_tolerance_mev=tolerance,
        far_branch_energies_mev=(lowest_far_branch, HIGHEST_FAR_BRANCH_MEV),
    )
    for smoothing, neutral_limit, tolerance, lowest_far_branch in product(
        ENERGY_SMOOTHINGS_MEV, (0.04, 0.08, 0.12), (4, 5, 6), (6, 8, 10)
    )
]


class Range(NamedTuple):
    low: float
    median: float
    high: float

    def __str__(self) -> str:
        return f"{self.median:.2f} ({self.low:.2f} to {self.high:.2f})"


class Features(NamedTuple):
    splitting_mev: Range
    arrival_filling: Range
    far_branch_energy_mev: Range
    far_branch_motion_mev: Range


def read_features(maps: list[CascadeMap]) -> Features:
    return Features(
        splitting_mev=measure(splitting_mev, maps),
        arrival_filling=measure(arrival_filling, maps),
        far_branch_energy_mev=measure(far_branch_energy_mev, maps),
        far_branch_motion_mev=measure(far_branch_motion_mev, maps),
    )


def measure(feature: Callable[[CascadeMap, BranchConfig], float], maps: list[CascadeMap]) -> Range:
    return summarize([feature(source, config) for source in maps for config in WAYS_TO_READ])


def summarize(readings: list[float]) -> Range:
    return Range(*np.quantile(readings, [0, 0.5, 1]))


def print_features(features: dict[str, Features]) -> None:
    for name, values in features.items():
        print(name)
        print(f"    splitting {values.splitting_mev} meV")
        print(f"    first branch arrives at {values.arrival_filling}")
        print(f"    far branch stands at {values.far_branch_energy_mev} meV")
        print(f"    far branch moves by {values.far_branch_motion_mev} meV")
