import cascade_hunters as ch
import numpy as np
import pytest

from cascade_sol.config import BranchConfig
from cascade_sol.data.branches import (
    arrival_filling,
    far_branch_energy_mev,
    far_branch_motion_mev,
    lower_branch_mev,
    reset_fillings,
    splitting_mev,
    upper_branch_mev,
)
from cascade_sol.data.sources import (
    CascadeMap,
    load_computed,
    load_ipt,
    load_ordered_qmc,
    load_qmc,
    swap_electrons_and_holes,
)

CONFIG = BranchConfig()
UPPER_BRANCH_MEV = 28
LOWER_BRANCH_MEV = -16
SINKING_MEV_PER_ELECTRON = 30


def _peak(energy_mev: np.ndarray, centre_mev: np.ndarray) -> np.ndarray:
    peak_width_mev = 3
    return np.exp(-0.5 * ((energy_mev[:, None] - centre_mev) / peak_width_mev) ** 2)


def _map_with_two_sinking_branches(energy_points: int, filling_points: int) -> CascadeMap:
    energy_mev = np.linspace(-75, 75, energy_points)
    filling = np.linspace(-4, 4, filling_points)
    upper_branch = _peak(energy_mev, UPPER_BRANCH_MEV - SINKING_MEV_PER_ELECTRON * filling)
    lower_branch = _peak(energy_mev, LOWER_BRANCH_MEV - SINKING_MEV_PER_ELECTRON * filling)
    strong_background = 0.002 * energy_mev[:, None] ** 2
    return CascadeMap(upper_branch + lower_branch + strong_background, energy_mev, filling)


@pytest.mark.parametrize(("energy_points", "filling_points"), [(188, 81), (301, 401)])
def test_splitting_and_arrival_do_not_depend_on_grid_or_background(energy_points, filling_points):
    source = _map_with_two_sinking_branches(energy_points, filling_points)
    splitting = splitting_mev(source, CONFIG)
    assert splitting == pytest.approx(UPPER_BRANCH_MEV - LOWER_BRANCH_MEV, abs=1)
    assert splitting_mev(swap_electrons_and_holes(source), CONFIG) == pytest.approx(splitting)

    tolerance = CONFIG.fermi_level_tolerance_mev
    electron_arrival = (UPPER_BRANCH_MEV - tolerance) / SINKING_MEV_PER_ELECTRON
    hole_arrival = (-LOWER_BRANCH_MEV - tolerance) / SINKING_MEV_PER_ELECTRON
    mean_arrival = (electron_arrival + hole_arrival) / 2
    assert arrival_filling(source, CONFIG) == pytest.approx(mean_arrival, abs=0.1)


@pytest.mark.parametrize("mev_per_electron", [0, -8])
def test_far_branch_is_read_at_its_middle_and_without_the_outer_tenths(mev_per_electron):
    energy_mev, filling = np.linspace(-75, 75, 188), np.linspace(-4, 4, 401)
    first_filling, last_filling = CONFIG.far_branch_fillings
    middle_filling, middle_energy_mev = (first_filling + last_filling) / 2, 20
    branch_mev = middle_energy_mev + mev_per_electron * (filling - middle_filling)
    source = CascadeMap(_peak(energy_mev, branch_mev) + 0.1, energy_mev, filling)

    expected_motion = 0.8 * (last_filling - first_filling) * abs(mev_per_electron)
    assert far_branch_energy_mev(source, CONFIG) == pytest.approx(middle_energy_mev, abs=1)
    assert far_branch_motion_mev(source, CONFIG) == pytest.approx(expected_motion, abs=1)


def test_unevenly_computed_theories_become_evenly_spaced_maps():
    with_missing_fillings = load_ipt("th1.04_w0.9_xi10_eps4")
    for source in (load_qmc("11.6 K, 0.15 % strain"), load_ordered_qmc(), with_missing_fillings):
        filling_steps = np.diff(source.filling)
        np.testing.assert_allclose(filling_steps, filling_steps[0])


def test_computed_cascades_are_read_like_those_of_the_dataset():
    name = "th1.06_xi10_eps6"
    computed = load_computed(ch.data_dir() / "theory" / "ipt" / f"{name}.npz")
    for computed_array, expected_array in zip(computed, load_ipt(name), strict=True):
        np.testing.assert_allclose(computed_array, expected_array, rtol=1e-5, atol=1e-3)


def test_qmc_branches_sink_symmetrically_around_neutrality():
    reference = load_qmc("11.6 K")
    neutral = np.abs(reference.filling) < 0.12
    upper = upper_branch_mev(reference, CONFIG)[neutral]
    lower = lower_branch_mev(reference, CONFIG)[neutral]
    assert np.all(np.diff(upper) <= 0)
    np.testing.assert_allclose(upper, -lower[::-1], atol=2)


def test_qmc_resets_near_every_integer_filling():
    resets = np.array(reset_fillings(load_qmc("11.6 K"), CONFIG))
    away_from_neutrality = resets[np.abs(resets) > 0.5]
    np.testing.assert_allclose(away_from_neutrality, [-3, -2, -1, 1, 2, 3], atol=0.25)
