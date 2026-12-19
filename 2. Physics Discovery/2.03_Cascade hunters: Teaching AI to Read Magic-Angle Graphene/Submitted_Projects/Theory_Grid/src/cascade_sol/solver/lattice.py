import numpy as np
from numba import njit
from scipy.special import expit

from cascade_sol.solver.hamiltonian import C_ORBITALS, HeavyFermions


@njit
def local_green(hamiltonians_mev, momentum_weights, frequencies_mev, self_energies_mev):
    orbitals = len(self_energies_mev)
    green = np.zeros((orbitals, len(frequencies_mev)), np.complex128)
    for index in range(len(frequencies_mev)):
        for momentum in range(len(momentum_weights)):
            inverse_green = -hamiltonians_mev[momentum]
            for orbital in range(orbitals):
                inverse_green[orbital, orbital] += 1j * frequencies_mev[index]
                inverse_green[orbital, orbital] -= self_energies_mev[orbital, index]
            momentum_green = np.linalg.inv(inverse_green)
            for orbital in range(orbitals):
                weighted = momentum_weights[momentum] * momentum_green[orbital, orbital]
                green[orbital, index] += weighted
    return green


def c_electrons_per_flavour(
    fermions: HeavyFermions,
    frequencies_mev: np.ndarray,
    green: np.ndarray,
    static_energies_mev: np.ndarray,
) -> float:
    inverse_temperature = np.pi / frequencies_mev[0]
    hamiltonians_mev = fermions.hamiltonians_mev + np.diag(static_energies_mev)
    energies_mev, states = np.linalg.eigh(hamiltonians_mev)
    occupied = expit(-inverse_temperature * energies_mev)
    c_shares = np.sum(np.abs(states[:, :C_ORBITALS]) ** 2, axis=1)
    static_electrons = fermions.momentum_weights @ np.sum(c_shares * occupied, axis=1)

    static_self_energies = np.repeat(static_energies_mev[:, None], len(frequencies_mev), axis=1)
    static_green = local_green(
        fermions.hamiltonians_mev,
        fermions.momentum_weights,
        frequencies_mev,
        static_self_energies.astype(complex),
    )
    correction = (green - static_green)[:C_ORBITALS].real.sum()
    return static_electrons + 2 / inverse_temperature * correction


def hybridization_moments(fermions: HeavyFermions) -> tuple[np.ndarray, np.ndarray]:
    c_block = fermions.hamiltonians_mev[:, :C_ORBITALS, :C_ORBITALS]
    to_levels = fermions.hamiltonians_mev[:, :C_ORBITALS, C_ORBITALS:]
    weights = fermions.momentum_weights
    strengths = np.einsum("k,kcl->l", weights, np.abs(to_levels) ** 2)
    first_moments = np.einsum("k,kcl,kcd,kdl->l", weights, to_levels.conj(), c_block, to_levels)
    return strengths, first_moments.real / strengths
