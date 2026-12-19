from itertools import product
from pathlib import Path

import numpy as np

from cascade_sol.config import MaterialConfig, SolverConfig, SpectrumConfig
from cascade_sol.data.sources import CascadeMap, load_computed
from cascade_sol.solver.impurity import FLAVOURS_PER_LEVEL
from cascade_sol.solver.mean_field import DynamicalMeanField
from cascade_sol.solver.spectra import energy_grid_mev, spectrum

FILLING_STEP = 0.1
SAVED_ENERGIES_MEV = 100
NEUTRAL = (0.0, 0.1)
NEUTRAL_BOTH_SIDES = (-0.1, 0.1)
ELECTRON_SIDE = (0.0, 4.0)
BOTH_SIDES = (-3.0, 3.0)

SCANNED_STRAINS_PERCENT = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
STRAIN_SCAN = [MaterialConfig(strain_percent=strain) for strain in SCANNED_STRAINS_PERCENT]
WEAKER_REPULSION = MaterialConfig(strain_percent=0.4, eps=10)
COLDER = MaterialConfig(strain_percent=0.4, temperature_kelvin=5.8)
FITTED_TO_SAMPLES = {
    "Oh 2021": MaterialConfig(strain_percent=0.44, eps=7.4),
    "Wong 2020": MaterialConfig(strain_percent=0.3, eps=5.3),
}
CASCADES = [*STRAIN_SCAN, WEAKER_REPULSION, COLDER, *FITTED_TO_SAMPLES.values()]
REFERENCE = MaterialConfig(strain_percent=0.15, is_relaxed=True)
SPLITTING_SCAN = [
    MaterialConfig(strain_percent=strain, eps=eps)
    for eps, strain in product((4, 6, 8, 10, 14, 20), SCANNED_STRAINS_PERCENT)
]
RELAXED_SCAN = [
    MaterialConfig(strain_percent=strain, eps=eps, is_relaxed=True)
    for eps, strain in product((4, 6, 8, 10), (0.2, 0.3, 0.4, 0.5))
]
OTHER_BANDS = [
    MaterialConfig(strain_percent=0.4, theta=1.0),
    MaterialConfig(strain_percent=0.4, theta=1.1),
    MaterialConfig(strain_percent=0.4, w0w1=0.7),
    MaterialConfig(strain_percent=0.4, w0w1=0.9),
]


def main() -> None:
    for material in CASCADES:
        compute(material, ELECTRON_SIDE)
    compute(REFERENCE, BOTH_SIDES)
    for material in (*SPLITTING_SCAN, *OTHER_BANDS):
        if material not in CASCADES:
            compute(material, NEUTRAL)
    for material in RELAXED_SCAN:
        compute(material, NEUTRAL_BOTH_SIDES)


def result_file(material: MaterialConfig) -> Path:
    bands = f"th{material.theta:.2f}_w{material.w0w1:g}_eps{material.eps:g}"
    strain = f"strain{material.strain_percent:g}{'_relaxed' if material.is_relaxed else ''}"
    name = f"{bands}_{strain}_T{material.temperature_kelvin:g}.npz"
    return Path(__file__).parent / "cascades" / name


def load_result(material: MaterialConfig) -> CascadeMap:
    return load_computed(result_file(material))


def compute(material: MaterialConfig, filling_range: tuple[float, float]) -> None:
    solver_config, spectrum_config = SolverConfig(), SpectrumConfig()
    first, last = filling_range
    fillings = np.linspace(first, last, round((last - first) / FILLING_STEP) + 1)
    solver = DynamicalMeanField(material, solver_config)
    file = result_file(material)
    state = solver.first_state(fillings[0])
    state = solver.converge(state, fillings[0], solver_config.first_iterations)
    solutions = []
    for filling in fillings:
        state = solver.converge(state, filling, solver_config.iterations)
        solutions.append(solver.measure(state))
        occupations = solutions[-1].occupations.round(3)
        print(f"{file.stem}: filling {solutions[-1].filling:.3f}, levels {occupations}", flush=True)

    energies_mev = energy_grid_mev(spectrum_config)
    saved = np.abs(energies_mev) <= SAVED_ENERGIES_MEV
    spectra = np.array(
        [
            [
                spectrum(samples, solver.inverse_temperature, spectrum_config)
                for samples in solution.green_samples.swapaxes(0, 1)
            ]
            for solution in solutions
        ]
    )
    level_spectra = FLAVOURS_PER_LEVEL * spectra[:, :, saved]
    np.savez_compressed(
        file,
        w=energies_mev[saved],
        nu=fillings,
        A_f=level_spectra.sum(axis=1).astype(np.float32),
        A_c=np.zeros((len(fillings), saved.sum()), np.float32),
        A_levels=level_spectra.astype(np.float32),
        occupations=np.array([solution.occupations for solution in solutions]),
    )


if __name__ == "__main__":
    main()
