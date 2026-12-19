from typing import NamedTuple

import numpy as np

from cascade_sol.config import MaterialConfig, SolverConfig
from cascade_sol.solver.hamiltonian import C_ORBITALS, LEVELS, heavy_fermions
from cascade_sol.solver.impurity import (
    FLAVOURS_PER_LEVEL,
    ImpuritySolver,
    Measurement,
    Schedule,
)
from cascade_sol.solver.lattice import (
    c_electrons_per_flavour,
    hybridization_moments,
    local_green,
)
from cascade_sol.solver.matsubara import (
    hybridization_table,
    legendre_coefficients,
    legendre_to_matsubara,
    matsubara_frequencies,
)
from cascade_sol.solver.segments import Action

_BOLTZMANN_MEV_PER_KELVIN = 8.617333262e-2


class State(NamedTuple):
    impurity_level_mev: float
    c_filling: float
    occupations: np.ndarray
    self_energies_mev: np.ndarray


class Solution(NamedTuple):
    filling: float
    occupations: np.ndarray
    green_samples: np.ndarray


class DynamicalMeanField:
    def __init__(self, material: MaterialConfig, config: SolverConfig):
        self.config = config
        self.inverse_temperature = 1 / (_BOLTZMANN_MEV_PER_KELVIN * material.temperature_kelvin)
        self.frequencies_mev = matsubara_frequencies(self.inverse_temperature, config.frequencies)
        self.fermions = heavy_fermions(material, config.momentum_rings)
        self.impurity = ImpuritySolver(config.chains, config.time_points - 1, config.seed)
        self.levels_are_degenerate = np.ptp(self.fermions.f_levels_mev) == 0
        self.electrons_per_mev = config.first_electrons_per_mev

    def first_state(self, filling: float) -> State:
        occupations = np.full(LEVELS, 0.5 + filling / (LEVELS * FLAVOURS_PER_LEVEL))
        repulsion_mev = self.fermions.f_f_repulsion_mev
        atomic_self_energy = repulsion_mev**2 / (1j * self.frequencies_mev)
        return State(
            impurity_level_mev=repulsion_mev * (3.5 + filling),
            c_filling=0.0,
            occupations=occupations,
            self_energies_mev=self._hartree_mev(occupations)[:, None] + atomic_self_energy,
        )

    def converge(self, state: State, filling: float, iterations: int) -> State:
        states = [state]
        previous_filling = None
        for _ in range(iterations):
            green, c_filling = self._solve_lattice(states[-1])
            current_filling = c_filling + _f_filling(states[-1].occupations)
            if previous_filling is not None:
                level_step = states[-1].impurity_level_mev - states[-2].impurity_level_mev
                self._learn_compressibility(current_filling - previous_filling, level_step)
            level_mev = states[-1].impurity_level_mev
            level_mev += self._level_step_mev(filling - current_filling)
            measurement = self._solve_impurity(
                states[-1], green, level_mev, 1, self.config.measurements_per_iteration
            )
            states.append(
                State(
                    impurity_level_mev=level_mev,
                    c_filling=c_filling,
                    occupations=measurement.occupations.mean(axis=0),
                    self_energies_mev=self._self_energies_mev(measurement),
                )
            )
            previous_filling = current_filling
        averaged = states[-self.config.averaged_iterations :]
        return State(*(np.mean(values, axis=0) for values in zip(*averaged, strict=True)))

    def measure(self, state: State) -> Solution:
        green, c_filling = self._solve_lattice(state)
        measurement = self._solve_impurity(
            state,
            green,
            state.impurity_level_mev,
            self.config.final_blocks,
            self.config.final_measurements_per_block,
        )
        occupations = measurement.occupations.mean(axis=0)
        return Solution(
            filling=c_filling + _f_filling(occupations),
            occupations=occupations,
            green_samples=self._legendre(measurement.green),
        )

    def _solve_lattice(self, state: State) -> tuple[np.ndarray, float]:
        c_levels = np.full(C_ORBITALS, -self._c_level_mev(state))
        static_energies = np.concatenate(
            [c_levels, self._hartree_mev(state.occupations) - state.impurity_level_mev]
        )
        self_energies = np.repeat(static_energies[:, None], len(self.frequencies_mev), axis=1)
        self_energies = self_energies.astype(complex)
        self_energies[C_ORBITALS:] = state.self_energies_mev - state.impurity_level_mev
        green = local_green(
            self.fermions.hamiltonians_mev,
            self.fermions.momentum_weights,
            self.frequencies_mev,
            self_energies,
        )
        c_electrons = c_electrons_per_flavour(
            self.fermions, self.frequencies_mev, green, static_energies
        )
        return green[C_ORBITALS:], FLAVOURS_PER_LEVEL * (c_electrons - C_ORBITALS / 2)

    def _solve_impurity(
        self,
        state: State,
        green: np.ndarray,
        level_mev: float,
        blocks: int,
        measurements_per_block: int,
    ) -> Measurement:
        levels_mev = level_mev - self.fermions.f_levels_mev
        bare_levels = state.impurity_level_mev - self.fermions.f_levels_mev[:, None]
        inverse_bare = 1j * self.frequencies_mev + bare_levels
        hybridizations = inverse_bare - state.self_energies_mev - 1 / green
        strengths, centres_mev = hybridization_moments(self.fermions)
        tables = [
            hybridization_table(
                hybridization,
                self.frequencies_mev,
                strength,
                centre_mev - self._c_level_mev(state),
                self.config.time_points,
            )
            for hybridization, strength, centre_mev in zip(
                hybridizations, strengths, centres_mev, strict=True
            )
        ]
        action = Action(
            inverse_temperature=self.inverse_temperature,
            repulsion_mev=self.fermions.f_f_repulsion_mev,
            levels_mev=np.repeat(levels_mev, FLAVOURS_PER_LEVEL),
            hybridization=np.repeat(tables, FLAVOURS_PER_LEVEL, axis=0),
        )
        schedule = Schedule(
            warmup=self.config.warmup_measurements,
            blocks=blocks,
            measurements_per_block=measurements_per_block,
            updates_per_measurement=self.config.updates_per_measurement,
        )
        measurement = self.impurity.run(action, schedule)
        if self.levels_are_degenerate:
            return Measurement(*(_averaged_over_levels(values) for values in measurement))
        return measurement

    def _self_energies_mev(self, measurement: Measurement) -> np.ndarray:
        green, correlator = (
            legendre_to_matsubara(self._legendre(samples.mean(axis=0)), self.config.frequencies)
            for samples in (measurement.green, measurement.correlator)
        )
        measured = correlator / green
        hartree_mev = self._hartree_mev(measurement.occupations.mean(axis=0))[:, None]
        first_mev, last_mev = self.config.self_energy_tail_mev
        in_tail = (self.frequencies_mev > first_mev) & (self.frequencies_mev < last_mev)
        tail_frequencies = self.frequencies_mev[in_tail]
        inverse = 1 / (measured - hartree_mev)[:, in_tail]
        strengths = np.sum(tail_frequencies**2) / (inverse.imag @ tail_frequencies)
        poles_mev = -strengths * inverse.real.mean(axis=1)
        tail = strengths[:, None] / (1j * self.frequencies_mev - poles_mev[:, None])
        tail_share = (self.frequencies_mev - first_mev) / (last_mev - first_mev)
        tail_share = np.clip(tail_share, 0, 1)
        return (1 - tail_share) * measured + tail_share * (hartree_mev + tail)

    def _legendre(self, histograms: np.ndarray) -> np.ndarray:
        return legendre_coefficients(histograms, self.inverse_temperature, self.config.polynomials)

    def _hartree_mev(self, occupations: np.ndarray) -> np.ndarray:
        others = FLAVOURS_PER_LEVEL * occupations.sum() - occupations
        return self.fermions.f_f_repulsion_mev * others

    def _c_level_mev(self, state: State) -> float:
        f_c_mev, c_c_mev = self.fermions.f_c_repulsion_mev, self.fermions.c_c_repulsion_mev
        neutral_mev = state.impurity_level_mev - 3.5 * self.fermions.f_f_repulsion_mev
        from_c_electrons = (f_c_mev - c_c_mev) * state.c_filling
        return neutral_mev + from_c_electrons - f_c_mev * _f_filling(state.occupations)

    def _level_step_mev(self, missing_electrons: float) -> float:
        largest = self.config.largest_level_step_mev
        step = self.config.level_damping * missing_electrons / self.electrons_per_mev
        return float(np.clip(step, -largest, largest))

    def _learn_compressibility(self, filling_step: float, level_step_mev: float) -> None:
        if abs(level_step_mev) > self.config.smallest_informative_level_step_mev:
            measured = np.clip(filling_step / level_step_mev, *self.config.electrons_per_mev_range)
            self.electrons_per_mev = float(np.sqrt(self.electrons_per_mev * measured))


def _f_filling(occupations: np.ndarray) -> float:
    return FLAVOURS_PER_LEVEL * (occupations.sum() - LEVELS / 2)


def _averaged_over_levels(values: np.ndarray) -> np.ndarray:
    return np.repeat(values.mean(axis=1, keepdims=True), LEVELS, axis=1)
