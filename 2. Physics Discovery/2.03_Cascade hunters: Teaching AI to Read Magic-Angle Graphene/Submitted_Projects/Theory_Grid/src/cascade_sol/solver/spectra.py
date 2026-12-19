import numpy as np
from numpy.polynomial import legendre

from cascade_sol.config import SpectrumConfig


def energy_grid_mev(config: SpectrumConfig) -> np.ndarray:
    limit = config.energy_limit_mev
    return np.linspace(-limit, limit, round(2 * limit / config.energy_step_mev) + 1)


def spectrum(
    green_samples: np.ndarray, inverse_temperature: float, config: SpectrumConfig
) -> np.ndarray:
    energies_mev = energy_grid_mev(config)
    green_samples = green_samples[:, : config.polynomials]
    whitening = _whitening(green_samples)
    data = whitening @ green_samples.mean(axis=0)
    kernel = whitening @ _legendre_kernel(energies_mev, inverse_temperature, config.polynomials)
    default = np.exp(-0.5 * (energies_mev / config.default_width_mev) ** 2)
    default /= default.sum()

    smoothness = np.logspace(*np.log10(config.smoothness_range), config.smoothness_steps)
    dual = np.zeros(len(data))
    weights, deviations = [], []
    for strength in smoothness:
        dual = _fit(dual, data, kernel, default, strength)
        weights.append(default * np.exp(kernel.T @ dual))
        deviations.append(np.sum((kernel @ weights[-1] - data) ** 2))
    tolerated = min(deviations) + np.sqrt(2 * len(data))
    smoothest = int(np.argmax(np.array(deviations) <= tolerated))
    return weights[smoothest] / config.energy_step_mev


def _whitening(samples: np.ndarray) -> np.ndarray:
    covariance_of_mean = np.cov(samples.T) / len(samples)
    errors = np.sqrt(np.diag(covariance_of_mean))
    correlations = covariance_of_mean / np.outer(errors, errors)
    variances, directions = np.linalg.eigh(correlations)
    return (directions / np.sqrt(variances)).T / errors


def _legendre_kernel(
    energies_mev: np.ndarray, inverse_temperature: float, polynomials: int
) -> np.ndarray:
    positions, quadrature = legendre.leggauss(800)
    times = (positions + 1) * inverse_temperature / 2
    unoccupied = np.logaddexp(0, -inverse_temperature * energies_mev)
    green_of_levels = -np.exp(-np.outer(energies_mev, times) - unoccupied[:, None])
    norms = np.sqrt(2 * np.arange(polynomials) + 1) * inverse_temperature / 2
    basis = legendre.legvander(positions, polynomials - 1) * norms
    return (green_of_levels * quadrature @ basis).T


def _fit(
    dual: np.ndarray,
    data: np.ndarray,
    kernel: np.ndarray,
    default: np.ndarray,
    strength: float,
) -> np.ndarray:
    def objective(candidate: np.ndarray) -> float:
        exponents = np.minimum(kernel.T @ candidate, 500)
        penalty = strength * candidate @ candidate / 2
        return default @ np.exp(exponents) - data @ candidate + penalty

    for _ in range(200):
        weights = default * np.exp(kernel.T @ dual)
        gradient = kernel @ weights - data + strength * dual
        curvature = kernel * weights @ kernel.T + strength * np.eye(len(data))
        newton_step = np.linalg.solve(curvature, gradient)
        decrease = gradient @ newton_step
        if decrease < 1e-8:
            break
        step = 1.0
        while objective(dual - step * newton_step) > objective(dual) - 1e-4 * step * decrease:
            step /= 2
        dual = dual - step * newton_step
    return dual
