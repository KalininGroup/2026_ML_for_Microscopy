from typing import NamedTuple

import numpy as np
from numba import njit, prange

from cascade_sol.solver.segments import (
    Action,
    Configuration,
    extend_determinant,
    insert_pair,
    is_occupied,
    nearest_after,
    occupied_duration,
    recompute_inverse,
    remove_pair,
)

LEVELS = 2
FLAVOURS_PER_LEVEL = 4
FLAVOURS = LEVELS * FLAVOURS_PER_LEVEL
_SEGMENT_CAPACITY = 96
_UPDATES_BETWEEN_REFRESHES = 5000


class Schedule(NamedTuple):
    warmup: int
    blocks: int
    measurements_per_block: int
    updates_per_measurement: int


class Measurement(NamedTuple):
    green: np.ndarray
    correlator: np.ndarray
    occupations: np.ndarray


@njit
def energy_gain(configuration, action, flavour, time, duration):
    period = action.inverse_temperature
    occupied_by_others = 0.0
    for other in range(FLAVOURS):
        if other != flavour:
            occupied_by_others += occupied_duration(configuration, other, time, duration, period)
    return action.levels_mev[flavour] * duration - action.repulsion_mev * occupied_by_others


@njit
def try_insertion(configuration, action, flavour):
    period = action.inverse_temperature
    count = configuration.counts[flavour]
    if count == _SEGMENT_CAPACITY:
        return
    time = np.random.random() * period
    removes_electron = is_occupied(configuration, flavour, time, period)
    same_kind = configuration.ends if removes_electron else configuration.starts
    room = period if count == 0 else nearest_after(same_kind[flavour, :count], time, period, -1)[1]
    duration = np.random.random() * room
    partner = (time + duration) % period
    start, end = (partner, time) if removes_electron else (time, partner)
    extension = extend_determinant(configuration, action, flavour, start, end)
    gain = energy_gain(configuration, action, flavour, time, duration)
    boltzmann = np.exp(-gain if removes_electron else gain)
    proposal_ratio = period * room / (2 * (count + 1))
    if np.random.random() < abs(extension[0]) * boltzmann * proposal_ratio:
        insert_pair(configuration, flavour, start, end, extension)


@njit
def try_removal(configuration, action, flavour):
    period = action.inverse_temperature
    count = configuration.counts[flavour]
    if count == 0:
        return
    removes_electron = np.random.random() < 0.5
    starts, ends = configuration.starts[flavour, :count], configuration.ends[flavour, :count]
    times, partners = (starts, ends) if removes_electron else (ends, starts)
    chosen = np.random.randint(count)
    partner, duration = nearest_after(partners, times[chosen], period, -1)
    room = period if count == 1 else nearest_after(times, times[chosen], period, chosen)[1]
    start_index, end_index = (chosen, partner) if removes_electron else (partner, chosen)
    ratio = configuration.inverses[flavour, start_index, end_index]
    gain = energy_gain(configuration, action, flavour, times[chosen], duration)
    boltzmann = np.exp(-gain if removes_electron else gain)
    proposal_ratio = 2 * count / (period * room)
    if np.random.random() < abs(ratio) * boltzmann * proposal_ratio:
        remove_pair(configuration, flavour, start_index, end_index)
        configuration.is_full[flavour] = not removes_electron


@njit
def update(configuration, action, updates):
    for _ in range(updates):
        flavour = np.random.randint(FLAVOURS)
        if np.random.random() < 0.5:
            try_insertion(configuration, action, flavour)
        else:
            try_removal(configuration, action, flavour)


@njit
def count_others(configuration, flavour, time, period):
    others = 0
    for other in range(FLAVOURS):
        if other != flavour and is_occupied(configuration, other, time, period):
            others += 1
    return others


@njit
def measure(configuration, action, green, correlator, occupations):
    period = action.inverse_temperature
    bins = green.shape[1]
    for flavour in range(FLAVOURS):
        level = flavour // FLAVOURS_PER_LEVEL
        occupations[level] += occupied_duration(configuration, flavour, 0.0, period, period)
        for column in range(configuration.counts[flavour]):
            start = configuration.starts[flavour, column]
            repulsion_mev = action.repulsion_mev * count_others(
                configuration, flavour, start, period
            )
            for row in range(configuration.counts[flavour]):
                distance = configuration.ends[flavour, row] - start
                weight = configuration.inverses[flavour, column, row]
                if distance < 0:
                    distance, weight = distance + period, -weight
                position = min(int(distance / period * bins), bins - 1)
                green[level, position] -= weight
                correlator[level, position] -= weight * repulsion_mev


@njit
def run_chain(configuration, action, schedule, seed, measurement):
    np.random.seed(seed)
    updates = schedule.updates_per_measurement
    refresh_interval = _UPDATES_BETWEEN_REFRESHES // updates
    for step in range(-schedule.warmup, schedule.blocks * schedule.measurements_per_block):
        if step % refresh_interval == 0:
            for flavour in range(FLAVOURS):
                recompute_inverse(configuration, action, flavour)
        update(configuration, action, updates)
        if step >= 0:
            block = step // schedule.measurements_per_block
            measure(
                configuration,
                action,
                measurement.green[block],
                measurement.correlator[block],
                measurement.occupations[block],
            )


@njit(parallel=True)
def run_chains(configurations, action, schedule, seeds, measurements):
    for chain in prange(len(seeds)):
        configuration = Configuration(
            configurations.starts[chain],
            configurations.ends[chain],
            configurations.inverses[chain],
            configurations.counts[chain],
            configurations.is_full[chain],
        )
        measurement = Measurement(
            measurements.green[chain],
            measurements.correlator[chain],
            measurements.occupations[chain],
        )
        run_chain(configuration, action, schedule, seeds[chain], measurement)


class ImpuritySolver:
    def __init__(self, chains: int, time_bins: int, seed: int):
        self.time_bins = time_bins
        self.random = np.random.default_rng(seed)
        self.configurations = Configuration(
            starts=np.zeros((chains, FLAVOURS, _SEGMENT_CAPACITY)),
            ends=np.zeros((chains, FLAVOURS, _SEGMENT_CAPACITY)),
            inverses=np.zeros((chains, FLAVOURS, _SEGMENT_CAPACITY, _SEGMENT_CAPACITY)),
            counts=np.zeros((chains, FLAVOURS), np.int64),
            is_full=np.zeros((chains, FLAVOURS), np.bool_),
        )

    def run(self, action: Action, schedule: Schedule) -> Measurement:
        chains = len(self.configurations.starts)
        blocks = (chains, schedule.blocks, LEVELS)
        measurements = Measurement(
            green=np.zeros((*blocks, self.time_bins)),
            correlator=np.zeros((*blocks, self.time_bins)),
            occupations=np.zeros(blocks),
        )
        seeds = self.random.integers(2**31, size=chains)
        run_chains(self.configurations, action, schedule, seeds, measurements)
        period = action.inverse_temperature
        samples = schedule.measurements_per_block * FLAVOURS_PER_LEVEL * period
        bin_width = period / self.time_bins
        return Measurement(
            green=measurements.green.reshape(-1, LEVELS, self.time_bins) / (samples * bin_width),
            correlator=measurements.correlator.reshape(-1, LEVELS, self.time_bins)
            / (samples * bin_width),
            occupations=measurements.occupations.reshape(-1, LEVELS) / samples,
        )
