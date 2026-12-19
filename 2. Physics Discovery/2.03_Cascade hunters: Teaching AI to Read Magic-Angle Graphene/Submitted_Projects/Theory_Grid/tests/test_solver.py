from itertools import product
from math import comb

import numpy as np
import pytest
import thf

from cascade_sol.config import MaterialConfig, SpectrumConfig
from cascade_sol.solver.hamiltonian import heavy_fermions
from cascade_sol.solver.impurity import FLAVOURS_PER_LEVEL, LEVELS, ImpuritySolver, Schedule
from cascade_sol.solver.matsubara import (
    hybridization_table,
    legendre_coefficients,
    matsubara_frequencies,
)
from cascade_sol.solver.segments import Action
from cascade_sol.solver.spectra import energy_grid_mev, spectrum

INVERSE_TEMPERATURE = 1.0
REPULSION_MEV = 8.0
BATH_LEVELS_MEV = np.array([12.0, -25.0])
BATH_STRENGTHS = np.array([400.0, 600.0])
SCHEDULE = Schedule(
    warmup=1000, blocks=4, measurements_per_block=10_000, updates_per_measurement=50
)


def _solve(levels_mev: np.ndarray, repulsion_mev: float):
    frequencies_mev = matsubara_frequencies(INVERSE_TEMPERATURE, 400)
    tables = [
        hybridization_table(strength / (1j * frequencies_mev - level), frequencies_mev, *bath)
        for level, strength in zip(BATH_LEVELS_MEV, BATH_STRENGTHS, strict=True)
        for bath in [(strength, level, 2001)]
    ]
    action = Action(
        inverse_temperature=INVERSE_TEMPERATURE,
        repulsion_mev=repulsion_mev,
        levels_mev=np.repeat(levels_mev, FLAVOURS_PER_LEVEL),
        hybridization=np.repeat(tables, FLAVOURS_PER_LEVEL, axis=0),
    )
    return ImpuritySolver(chains=8, time_bins=1000, seed=0).run(action, SCHEDULE)


def _exact_occupations(levels_mev: np.ndarray, repulsion_mev: float) -> np.ndarray:
    partition, electrons = 0.0, np.zeros(LEVELS)
    choices = [
        (moving, full)
        for moving in range(FLAVOURS_PER_LEVEL + 1)
        for full in range(FLAVOURS_PER_LEVEL + 1 - moving)
    ]
    for (upper_moving, upper_full), (lower_moving, lower_full) in product(choices, repeat=2):
        moving, full = np.array([upper_moving, lower_moving]), np.array([upper_full, lower_full])
        multiplicity = np.prod(
            [
                comb(FLAVOURS_PER_LEVEL, m) * comb(FLAVOURS_PER_LEVEL - m, f)
                for m, f in zip(moving, full, strict=True)
            ]
        )
        levels = np.repeat(np.arange(LEVELS), moving)
        states = np.array(list(product([0, 1], repeat=len(levels))))
        f_counts = np.array([states[:, levels == level].sum(axis=1) for level in range(LEVELS)])
        f_counts = f_counts + full[:, None]
        total = f_counts.sum(axis=0)
        in_bath = (1 - states) @ BATH_LEVELS_MEV[levels] + full @ BATH_LEVELS_MEV
        energies = in_bath - levels_mev @ f_counts + repulsion_mev * total * (total - 1) / 2
        hamiltonian = np.diag(energies)
        differences = np.abs(states[:, None] - states[None]).astype(bool)
        for position, level in enumerate(levels):
            one_hop = differences.sum(axis=2) == 1
            hamiltonian += np.sqrt(BATH_STRENGTHS[level]) * (one_hop & differences[..., position])
        eigenvalues, vectors = np.linalg.eigh(hamiltonian)
        boltzmann = multiplicity * np.exp(-INVERSE_TEMPERATURE * eigenvalues)
        partition += boltzmann.sum()
        electrons += f_counts @ vectors**2 @ boltzmann
    return electrons / partition / FLAVOURS_PER_LEVEL


def test_monte_carlo_agrees_with_exact_diagonalization():
    levels_mev = np.array([25.0, 32.0])
    occupations = _solve(levels_mev, REPULSION_MEV).occupations
    errors = occupations.std(axis=0, ddof=1) / np.sqrt(len(occupations))
    expected = _exact_occupations(levels_mev, REPULSION_MEV)
    assert errors.max() < 0.002
    np.testing.assert_allclose(occupations.mean(axis=0), expected, atol=5 * errors.max())


def test_monte_carlo_green_function_is_exact_without_repulsion():
    levels_mev = np.array([5.0, -10.0])
    measurement = _solve(levels_mev, repulsion_mev=0.0)
    times = (np.arange(1000) + 0.5) / 1000 * INVERSE_TEMPERATURE
    for level in range(LEVELS):
        hopping = np.sqrt(BATH_STRENGTHS[level])
        energies, states = np.linalg.eigh(
            [[-levels_mev[level], hopping], [hopping, BATH_LEVELS_MEV[level]]]
        )
        decay = np.exp(-np.outer(times, energies)) / (1 + np.exp(-INVERSE_TEMPERATURE * energies))
        expected = legendre_coefficients(-decay @ states[0] ** 2, INVERSE_TEMPERATURE, 12)
        samples = legendre_coefficients(measurement.green[:, level], INVERSE_TEMPERATURE, 12)
        errors = samples.std(axis=0, ddof=1) / np.sqrt(len(samples))
        np.testing.assert_allclose(samples.mean(axis=0), expected, atol=5 * errors.max())


def test_unstrained_bands_are_those_of_the_official_solver():
    rings = 2
    fermions = heavy_fermions(MaterialConfig(theta=thf.THETA), rings)
    momenta, _ = thf.sample_BZ_direct(rings)
    official = thf.SBhamiltonian(terms=())
    first_valley = np.array([0, 1, 4, 5, 8, 9])
    for hamiltonian, momentum in zip(fermions.hamiltonians_mev, momenta, strict=True):
        expected = official(*momentum)[np.ix_(first_valley, first_valley)]
        bands, expected_bands = np.linalg.eigvalsh([hamiltonian, expected])
        np.testing.assert_allclose(bands, expected_bands, atol=0.1)


@pytest.mark.parametrize(("strain_percent", "splitting_mev"), [(0, 0), (0.15, 7.6), (0.4, 20.3)])
def test_strain_splits_the_f_levels(strain_percent, splitting_mev):
    fermions = heavy_fermions(MaterialConfig(strain_percent=strain_percent), 2)
    upper, lower = fermions.f_levels_mev
    assert upper - lower == pytest.approx(splitting_mev, abs=0.05)


def test_spectrum_finds_two_known_peaks():
    config = SpectrumConfig()
    energies_mev = energy_grid_mev(config)
    peaks_mev, width_mev = (-20, 12), 4
    known = sum(np.exp(-0.5 * ((energies_mev - peak) / width_mev) ** 2) for peak in peaks_mev)
    known /= known.sum()
    beta = 1 / (8.617333262e-2 * MaterialConfig().temperature_kelvin)
    times = (np.arange(4000) + 0.5) / 4000 * beta
    unoccupied = np.logaddexp(0, -beta * energies_mev)
    green = -np.exp(-np.outer(times, energies_mev) - unoccupied) @ known
    noise = np.random.default_rng(0).normal(scale=5e-4, size=(320, config.polynomials))
    found = spectrum(legendre_coefficients(green, beta, config.polynomials) + noise, beta, config)
    assert found.sum() * config.energy_step_mev == pytest.approx(1, abs=0.01)
    for peak_mev in peaks_mev:
        nearby = np.abs(energies_mev - peak_mev) < 10
        assert energies_mev[nearby][found[nearby].argmax()] == pytest.approx(peak_mev, abs=1.5)
