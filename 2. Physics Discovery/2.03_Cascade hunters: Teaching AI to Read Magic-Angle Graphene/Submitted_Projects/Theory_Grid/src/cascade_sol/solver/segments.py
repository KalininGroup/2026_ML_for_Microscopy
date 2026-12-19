from typing import NamedTuple

import numpy as np
from numba import njit


class Action(NamedTuple):
    inverse_temperature: float
    repulsion_mev: float
    levels_mev: np.ndarray
    hybridization: np.ndarray


class Configuration(NamedTuple):
    starts: np.ndarray
    ends: np.ndarray
    inverses: np.ndarray
    counts: np.ndarray
    is_full: np.ndarray


@njit
def forward_distance(earlier, later, period):
    distance = later - earlier
    return distance if distance >= 0 else distance + period


@njit
def nearest_after(times, time, period, skipped):
    nearest, shortest = -1, 2 * period
    for index in range(len(times)):
        distance = forward_distance(time, times[index], period)
        if index != skipped and distance < shortest:
            nearest, shortest = index, distance
    return nearest, shortest


@njit
def is_occupied(configuration, flavour, time, period):
    count = configuration.counts[flavour]
    if count == 0:
        return configuration.is_full[flavour]
    to_start = nearest_after(configuration.starts[flavour, :count], time, period, -1)[1]
    to_end = nearest_after(configuration.ends[flavour, :count], time, period, -1)[1]
    return to_end < to_start


@njit
def occupied_duration(configuration, flavour, time, duration, period):
    count = configuration.counts[flavour]
    if count == 0:
        return duration if configuration.is_full[flavour] else 0.0
    next_start, next_end = period, period
    occupied = 0.0
    for index in range(count):
        to_start = forward_distance(time, configuration.starts[flavour, index], period)
        to_end = forward_distance(time, configuration.ends[flavour, index], period)
        next_start, next_end = min(next_start, to_start), min(next_end, to_end)
        occupied += max(0.0, duration - to_start) - max(0.0, duration - to_end)
    return occupied + duration if next_end < next_start else occupied


@njit
def hybridization_between(action, flavour, start, end):
    table = action.hybridization[flavour]
    position = (end - start) / action.inverse_temperature * (len(table) - 1)
    sign = 1.0
    if position < 0:
        position += len(table) - 1
        sign = -1.0
    left = min(int(position), len(table) - 2)
    fraction = position - left
    return sign * ((1 - fraction) * table[left] + fraction * table[left + 1])


@njit
def extend_determinant(configuration, action, flavour, start, end):
    count = configuration.counts[flavour]
    starts, ends = configuration.starts[flavour], configuration.ends[flavour]
    inverse = configuration.inverses[flavour]
    start_column, end_row = np.zeros(count), np.zeros(count)
    for old in range(count):
        from_new_start = hybridization_between(action, flavour, start, ends[old])
        to_new_end = hybridization_between(action, flavour, starts[old], end)
        for other in range(count):
            start_column[other] += inverse[other, old] * from_new_start
            end_row[other] += to_new_end * inverse[old, other]
    ratio = hybridization_between(action, flavour, start, end)
    for old in range(count):
        ratio -= hybridization_between(action, flavour, starts[old], end) * start_column[old]
    return ratio, start_column, end_row


@njit
def insert_pair(configuration, flavour, start, end, extension):
    ratio, start_column, end_row = extension
    count = configuration.counts[flavour]
    inverse = configuration.inverses[flavour]
    for row in range(count):
        for column in range(count):
            inverse[row, column] += start_column[row] * end_row[column] / ratio
        inverse[row, count] = -start_column[row] / ratio
        inverse[count, row] = -end_row[row] / ratio
    inverse[count, count] = 1 / ratio
    configuration.starts[flavour, count] = start
    configuration.ends[flavour, count] = end
    configuration.counts[flavour] = count + 1


@njit
def remove_pair(configuration, flavour, start_index, end_index):
    last = configuration.counts[flavour] - 1
    inverse = configuration.inverses[flavour]
    for row in range(last + 1):
        if row != start_index:
            factor = inverse[row, end_index] / inverse[start_index, end_index]
            for column in range(last + 1):
                if column != end_index:
                    inverse[row, column] -= factor * inverse[start_index, column]
    inverse[start_index, : last + 1] = inverse[last, : last + 1]
    inverse[: last + 1, end_index] = inverse[: last + 1, last]
    configuration.starts[flavour, start_index] = configuration.starts[flavour, last]
    configuration.ends[flavour, end_index] = configuration.ends[flavour, last]
    configuration.counts[flavour] = last


@njit
def recompute_inverse(configuration, action, flavour):
    count = configuration.counts[flavour]
    hybridization = np.empty((count, count))
    for row in range(count):
        for column in range(count):
            start = configuration.starts[flavour, column]
            end = configuration.ends[flavour, row]
            hybridization[row, column] = hybridization_between(action, flavour, start, end)
    configuration.inverses[flavour, :count, :count] = np.linalg.inv(hybridization)
