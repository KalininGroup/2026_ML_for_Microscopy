from pathlib import Path
from typing import NamedTuple

import cascade_hunters as ch
import numpy as np
from cascade_hunters.forward import FAMILIES, Grid, TheoryCascade, make_pseudo, nuisance_off
from cascade_hunters.io import gate_to_nu, mirrored
from cascade_hunters.params import thf_params

from cascade_sol.data.canonical import BIAS_MV, GATE_VOLTS_PER_ELECTRON

QMC_FILES = {
    "11.6 K": "cascade_plot_2/aw_tot.dat",
    "11.6 K, 0.15 % strain": "cascade_plot_3/aw_tot.dat",
    "46.4 K": "cascade_plot_6/Aw_tot.dat",
}
QMC_ORDERED_FILE = "cascade_plot_5/A_tot.csv"
_ELECTRONS_AT_NEUTRALITY = 12


class CascadeMap(NamedTuple):
    didv: np.ndarray
    energy_mev: np.ndarray
    filling: np.ndarray


def swap_electrons_and_holes(source: CascadeMap) -> CascadeMap:
    return CascadeMap(
        didv=source.didv[::-1, ::-1],
        energy_mev=-source.energy_mev[::-1],
        filling=-source.filling[::-1],
    )


def load_model_parameters(theta: float, eps: float, w0w1: float) -> dict[str, float]:
    return thf_params(theta, eps, w0w1)["thf"]


def load_sample(dataset: str, panel: str) -> CascadeMap:
    measurement = ch.load_experiment(dataset, panel)
    return CascadeMap(
        didv=measurement["didv"].astype(float),
        energy_mev=measurement["bias"].astype(float),
        filling=gate_to_nu(measurement["gate"], measurement["panel_meta"]),
    )


def load_ipt(name: str) -> CascadeMap:
    return _measure_without_noise(ch.load_theory(name))


def load_computed(file: Path) -> CascadeMap:
    stored = np.load(file)
    computed = TheoryCascade(stored["w"], stored["nu"], stored["A_f"], stored["A_c"])
    has_electron_side_only = computed.nu.min().round(3) >= 0
    return _measure_without_noise(mirrored(computed) if has_electron_side_only else computed)


def load_qmc(variant: str) -> CascadeMap:
    path = ch.data_dir() / "theory" / "qmc" / QMC_FILES[variant]
    electrons, energy_mev, spectral_weight = np.loadtxt(path, unpack=True)
    filling = electrons - _ELECTRONS_AT_NEUTRALITY
    return _measure_without_noise(_to_cascade(filling, energy_mev, spectral_weight))


def load_ordered_qmc() -> CascadeMap:
    path = ch.data_dir() / "theory" / "qmc" / QMC_ORDERED_FILE
    table = np.loadtxt(path, delimiter=",", skiprows=1)
    hole_rows = table[table[:, 0] <= 0]
    uneven = _to_cascade(*hole_rows.T)

    energy_limit = uneven.w.max()
    even_energies = np.linspace(-energy_limit, energy_limit, 2 * len(uneven.w))
    hole_spectra = np.array([np.interp(even_energies, uneven.w, row) for row in uneven.Af])
    electron_spectra = hole_spectra[::-1, ::-1]
    no_separate_c_spectra = np.zeros_like(electron_spectra)
    electron_side = TheoryCascade(
        even_energies, -uneven.nu[::-1], electron_spectra, no_separate_c_spectra
    )
    return _measure_without_noise(mirrored(electron_side))


def _to_cascade(
    filling: np.ndarray, energy_mev: np.ndarray, spectral_weight: np.ndarray
) -> TheoryCascade:
    fillings, energies = np.unique(filling.round(4)), np.unique(energy_mev)
    sorted_rows = np.lexsort((energy_mev, filling))
    total_spectra = spectral_weight[sorted_rows].reshape(len(fillings), len(energies))
    no_separate_c_spectra = np.zeros_like(total_spectra)
    return TheoryCascade(energies, fillings, total_spectra, no_separate_c_spectra)


def _measure_without_noise(theory: TheoryCascade) -> CascadeMap:
    typical_resolution = FAMILIES["energy resolution"] | FAMILIES["c weight at tip"]
    stm_grid = Grid(BIAS_MV, _evenly_spaced(theory.nu) * GATE_VOLTS_PER_ELECTRON)
    widest_step = np.diff(theory.nu).max()
    measurement = make_pseudo(
        theory, nuisance_off() | typical_resolution, stm_grid, max_nu_gap=widest_step, noise=False
    )
    return CascadeMap(
        didv=measurement["didv"],
        energy_mev=measurement["bias"],
        filling=measurement["gate"] / GATE_VOLTS_PER_ELECTRON,
    )


def _evenly_spaced(fillings: np.ndarray) -> np.ndarray:
    step_count = round(np.ptp(fillings) / np.median(np.diff(fillings)))
    return np.linspace(fillings[0], fillings[-1], step_count + 1)
