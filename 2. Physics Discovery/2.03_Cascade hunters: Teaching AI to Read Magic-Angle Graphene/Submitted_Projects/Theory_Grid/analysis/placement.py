from typing import NamedTuple

import numpy as np
from readings import WAYS_TO_READ, Range, summarize
from run_qmc import load_result

from cascade_sol.config import BranchConfig, MaterialConfig, SolverConfig
from cascade_sol.data.branches import far_branch_energy_mev, splitting_mev
from cascade_sol.data.labels import CASCADE_NAMES, GRID_POINTS, PARAMETER_NAMES
from cascade_sol.data.sources import CascadeMap, load_ipt
from cascade_sol.solver.hamiltonian import heavy_fermions


class Placement(NamedTuple):
    strain_percent: Range
    eps: Range
    eps_without_strain: Range
    eps_from_ipt: Range


class Calibration(NamedTuple):
    splitting_law: np.ndarray
    scatter_mev: float
    ipt_splitting_times_eps: float


def level_splitting_mev_per_percent() -> float:
    one_percent = MaterialConfig(strain_percent=1)
    return float(np.ptp(heavy_fermions(one_percent, SolverConfig().momentum_rings).f_levels_mev))


def calibrate(scan: list[MaterialConfig]) -> list[Calibration]:
    qmc_maps = [load_result(material) for material in scan]
    ipt_maps = [load_ipt(name) for name in CASCADE_NAMES]
    points = np.array([(material.strain_percent, material.eps) for material in scan])
    terms = splitting_terms(*points.T)
    return [_calibrate(way_to_read, terms, qmc_maps, ipt_maps) for way_to_read in WAYS_TO_READ]


def lower_splittings(calibrations: list[Calibration], by_mev: float) -> list[Calibration]:
    reduction = np.array([by_mev, 0, 0, 0])
    return [
        calibration._replace(splitting_law=calibration.splitting_law - reduction)
        for calibration in calibrations
    ]


def median_law(calibrations: list[Calibration]) -> np.ndarray:
    return np.median([calibration.splitting_law for calibration in calibrations], axis=0)


def splitting_terms(strain_percent: np.ndarray, eps: np.ndarray) -> np.ndarray:
    strain_percent, inverse_eps = np.broadcast_arrays(strain_percent, 1 / np.asarray(eps))
    terms = [np.ones_like(inverse_eps), strain_percent, inverse_eps, strain_percent * inverse_eps]
    return np.stack(terms, axis=-1)


def infer_eps(splitting: float, strain_percent: float, splitting_law: np.ndarray) -> float:
    constant, per_strain, per_inverse_eps, per_both = splitting_law
    from_repulsion = splitting - constant - per_strain * strain_percent
    return (per_inverse_eps + per_both * strain_percent) / from_repulsion


def place(sample: CascadeMap, calibrations: list[Calibration]) -> Placement:
    mev_per_percent = level_splitting_mev_per_percent()
    answers = []
    for way_to_read, calibration in zip(WAYS_TO_READ, calibrations, strict=True):
        strain_percent = far_branch_energy_mev(sample, way_to_read) / mev_per_percent
        splitting = splitting_mev(sample, way_to_read)
        answers.append(
            (
                strain_percent,
                infer_eps(splitting, strain_percent, calibration.splitting_law),
                infer_eps(splitting, 0, calibration.splitting_law),
                calibration.ipt_splitting_times_eps / splitting,
            )
        )
    return Placement(*(summarize(values) for values in zip(*answers, strict=True)))


def _calibrate(
    way_to_read: BranchConfig,
    terms: np.ndarray,
    qmc_maps: list[CascadeMap],
    ipt_maps: list[CascadeMap],
) -> Calibration:
    splittings = np.array([splitting_mev(source, way_to_read) for source in qmc_maps])
    law = np.linalg.lstsq(terms, splittings)[0]
    ipt_eps = GRID_POINTS[:, PARAMETER_NAMES.index("eps")]
    ipt_splittings = np.array([splitting_mev(source, way_to_read) for source in ipt_maps])
    return Calibration(
        splitting_law=law,
        scatter_mev=float(np.std(splittings - terms @ law, ddof=len(law))),
        ipt_splitting_times_eps=float(np.median(ipt_eps * ipt_splittings)),
    )
