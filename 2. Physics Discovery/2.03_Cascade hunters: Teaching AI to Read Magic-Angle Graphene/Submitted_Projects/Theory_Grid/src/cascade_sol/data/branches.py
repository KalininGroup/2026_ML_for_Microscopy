import numpy as np
from cascade_hunters.features import pinned, resets, windows
from scipy.ndimage import gaussian_filter

from cascade_sol.config import BranchConfig
from cascade_sol.data.sources import CascadeMap, swap_electrons_and_holes


def sharpen(source: CascadeMap, config: BranchConfig) -> np.ndarray:
    energy_step = source.energy_mev[1] - source.energy_mev[0]
    filling_step = source.filling[1] - source.filling[0]
    smoothing_in_pixels = (
        config.energy_smoothing_mev / energy_step,
        config.filling_smoothing / filling_step,
    )
    flat_bands = np.abs(source.energy_mev) <= config.flat_band_limit_mev
    column_scale = np.abs(source.didv[flat_bands]).mean(axis=0)

    smoothed = gaussian_filter(source.didv / column_scale, smoothing_in_pixels)
    slope = np.gradient(smoothed, source.energy_mev, axis=0)
    curvature = np.gradient(slope, source.energy_mev, axis=0)
    return np.clip(-curvature, 0, None)


def upper_branch_mev(source: CascadeMap, config: BranchConfig) -> np.ndarray:
    just_above_fermi_level = config.energy_smoothing_mev / 2
    search_range = (just_above_fermi_level, config.flat_band_limit_mev)
    return _strongest_peak_mev(source, config, search_range)


def lower_branch_mev(source: CascadeMap, config: BranchConfig) -> np.ndarray:
    return -upper_branch_mev(swap_electrons_and_holes(source), config)[::-1]


def splitting_mev(source: CascadeMap, config: BranchConfig) -> float:
    distance_from_neutrality = np.abs(source.filling)
    tolerance = max(config.neutral_filling_limit, distance_from_neutrality.min())
    neutral = distance_from_neutrality <= tolerance
    upper = np.median(upper_branch_mev(source, config)[neutral])
    lower = np.median(lower_branch_mev(source, config)[neutral])
    return float(upper - lower)


def arrival_filling(source: CascadeMap, config: BranchConfig) -> float:
    electron_arrival = _electron_arrival_filling(source, config)
    hole_arrival = _electron_arrival_filling(swap_electrons_and_holes(source), config)
    return (electron_arrival + hole_arrival) / 2


def far_branch_energy_mev(source: CascadeMap, config: BranchConfig) -> float:
    return float(np.median(_far_branch_mev(source, config)))


def far_branch_motion_mev(source: CascadeMap, config: BranchConfig) -> float:
    lowest, highest = np.quantile(_far_branch_mev(source, config), [0.1, 0.9])
    return float(highest - lowest)


def pinned_windows(source: CascadeMap, config: BranchConfig) -> list[tuple[float, float]]:
    is_pinned = pinned(
        sharpen(source, config),
        source.energy_mev,
        tol=config.fermi_level_tolerance_mev,
        emax=config.flat_band_limit_mev,
    )
    return windows(is_pinned, source.filling)


def reset_fillings(source: CascadeMap, config: BranchConfig) -> list[float]:
    image = sharpen(source, config)
    return resets(image, source.energy_mev, source.filling, emax=config.flat_band_limit_mev)


def _far_branch_mev(source: CascadeMap, config: BranchConfig) -> np.ndarray:
    branch = _strongest_peak_mev(source, config, config.far_branch_energies_mev)
    first_filling, last_filling = config.far_branch_fillings
    followed = (source.filling > first_filling) & (source.filling < last_filling)
    return branch[followed]


def _strongest_peak_mev(
    source: CascadeMap, config: BranchConfig, search_range: tuple[float, float]
) -> np.ndarray:
    lowest, highest = search_range
    searched = (source.energy_mev > lowest) & (source.energy_mev <= highest)
    strongest = sharpen(source, config)[searched].argmax(axis=0)
    return source.energy_mev[searched][strongest]


def _electron_arrival_filling(source: CascadeMap, config: BranchConfig) -> float:
    at_fermi_level = upper_branch_mev(source, config) <= config.fermi_level_tolerance_mev
    arrived = at_fermi_level & (source.filling >= 0)
    return float(source.filling[arrived][0])
