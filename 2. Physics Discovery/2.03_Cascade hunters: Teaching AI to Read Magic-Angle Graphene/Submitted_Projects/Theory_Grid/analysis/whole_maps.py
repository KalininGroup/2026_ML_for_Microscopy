from itertools import combinations
from typing import NamedTuple

import numpy as np
from readings import ENERGY_SMOOTHINGS_MEV, Range, summarize
from scipy.interpolate import RegularGridInterpolator

from cascade_sol.config import BranchConfig
from cascade_sol.data.branches import sharpen
from cascade_sol.data.labels import GRID_POINTS, PARAMETER_NAMES
from cascade_sol.data.sources import CascadeMap

COMPARED_ENERGIES_MEV = np.linspace(-38, 38, 96)
COMPARED_FILLINGS = np.linspace(-2.9, 2.9, 117)


class Similarities(NamedTuple):
    to_strain_scan: list[Range]
    to_best_ipt: Range


def branch_images(source: CascadeMap) -> np.ndarray:
    configs = [BranchConfig(energy_smoothing_mev=smoothing) for smoothing in ENERGY_SMOOTHINGS_MEV]
    return np.array([_branches_on_common_grid(source, config) for config in configs])


def similarity(images: np.ndarray, other_images: np.ndarray) -> Range:
    pairs = zip(images, other_images, strict=True)
    return summarize([np.corrcoef(image, other)[0, 1] for image, other in pairs])


def compare(
    sample: np.ndarray, strain_scan: list[np.ndarray], ipt_grid: list[np.ndarray]
) -> Similarities:
    return Similarities(
        to_strain_scan=[similarity(sample, theory) for theory in strain_scan],
        to_best_ipt=max((similarity(sample, theory) for theory in ipt_grid), key=_median),
    )


def least_similar_twist_angles(ipt_grid: list[np.ndarray]) -> Range:
    other_parameters = np.delete(GRID_POINTS, PARAMETER_NAMES.index("theta"), axis=1)
    return min(
        (
            similarity(ipt_grid[one], ipt_grid[other])
            for one, other in combinations(range(len(GRID_POINTS)), 2)
            if np.array_equal(other_parameters[one], other_parameters[other])
        ),
        key=_median,
    )


def _median(found: Range) -> float:
    return found.median


def _branches_on_common_grid(source: CascadeMap, config: BranchConfig) -> np.ndarray:
    branches = RegularGridInterpolator((source.energy_mev, source.filling), sharpen(source, config))
    compared_points = np.meshgrid(COMPARED_ENERGIES_MEV, COMPARED_FILLINGS, indexing="ij")
    image = branches(tuple(compared_points))
    return (image / np.sqrt(np.mean(image**2, axis=0))).ravel()
