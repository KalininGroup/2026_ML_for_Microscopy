import numpy as np
from numpy.polynomial import legendre
from scipy.special import spherical_jn


def matsubara_frequencies(inverse_temperature: float, count: int) -> np.ndarray:
    return np.pi / inverse_temperature * (2 * np.arange(count) + 1)


def legendre_coefficients(
    histogram: np.ndarray, inverse_temperature: float, polynomials: int
) -> np.ndarray:
    bins = histogram.shape[-1]
    positions = 2 * (np.arange(bins) + 0.5) / bins - 1
    norms = np.sqrt(2 * np.arange(polynomials) + 1) * inverse_temperature / bins
    return histogram @ (legendre.legvander(positions, polynomials - 1) * norms)


def legendre_to_matsubara(coefficients: np.ndarray, frequencies: int) -> np.ndarray:
    index = np.arange(frequencies)[:, None]
    order = np.arange(coefficients.shape[-1])
    bessel = spherical_jn(order, (2 * index + 1) * np.pi / 2)
    transform = (-1.0) ** index * 1j ** (order + 1) * np.sqrt(2 * order + 1) * bessel
    return coefficients @ transform.T


def hybridization_table(
    hybridization: np.ndarray,
    frequencies_mev: np.ndarray,
    strength: float,
    centre_mev: float,
    points: int,
) -> np.ndarray:
    inverse_temperature = np.pi / frequencies_mev[0]
    times = np.linspace(0, inverse_temperature, points)
    tail = strength / (1j * frequencies_mev - centre_mev)
    phases = np.exp(-1j * np.outer(times, frequencies_mev))
    rest_in_time = 2 / inverse_temperature * (phases @ (hybridization - tail)).real
    unoccupied = np.logaddexp(0, -inverse_temperature * centre_mev)
    tail_in_time = -strength * np.exp(-times * centre_mev - unoccupied)
    return np.maximum(-(rest_in_time + tail_in_time), np.finfo(float).tiny)[::-1].copy()
