import numpy as np

from heat2 import Radial, T0


def test_zero_power_is_exactly_zero_rise():
    curve = Radial().solve(power=0.0, width=0.01)
    assert np.array_equal(curve[:, 1:4], np.full_like(curve[:, 1:4], T0))
    assert np.array_equal(curve[:, 4:], np.zeros_like(curve[:, 4:]))


def test_radial_solver_matches_closed_form_one_node_solution():
    s = Radial(n=1, outer_radius=2.4e-6, disc_sheet=2e-6, disc_cv=3.0)
    power, absorb, width = 1e-3, 1.0, 0.02
    c = s.solve(power=power, width=width, t_end=0.03, dt=0.001)
    conductance, capacity = s.gedge, s.C[0]
    on_rise = power * absorb / conductance * (1 - np.exp(-conductance * np.minimum(c[:, 0], width) / capacity))
    off_rise = on_rise * np.exp(-conductance * np.maximum(c[:, 0] - width, 0) / capacity)
    assert np.max(np.abs(c[:, 1] - (T0 + off_rise))) < 1e-9


def test_gaussian_source_is_normalized_to_total_absorbed_power():
    for n in (80, 160, 320):
        s = Radial(n=n, absorb=0.073)
        assert abs(np.sum(s.q) - 1.0) < 5e-15
        incident = 9.2e-3
        assert abs(np.sum(s.q * incident * s.absorb) - incident * 0.073) < 1e-17


def test_mesh_resolves_gaussian_power_inside_the_hole():
    exact_hole_fraction = 1 - np.exp(-2 * (1.25 / 2.6) ** 2)
    coarse, fine = (Radial(n=n) for n in (80, 160))
    coarse_fraction = coarse.q[coarse.hole].sum()
    fine_fraction = fine.q[fine.hole].sum()
    assert abs(coarse_fraction - exact_hole_fraction) < 5e-4
    assert abs(fine_fraction - exact_hole_fraction) < 2e-4
    assert abs(coarse_fraction - fine_fraction) < 3e-4


def test_uniform_disc_matches_textbook_steady_profile():
    radius = 50e-6
    sheet = 2e-6  # k*t, W/K
    flux = 2e5  # W/m^2
    s = Radial(n=400, outer_radius=radius, uniform_flux=True,
               disc_sheet=sheet, disc_cv=1.0)
    power = flux * np.sum(s.area)
    rise = s.steady(power=power)
    expected = flux * (radius**2 - s.r**2) / (4 * sheet)
    assert np.max(np.abs(rise - expected)) < 0.3


def test_doubling_mesh_changes_hole_temperature_by_less_than_one_kelvin():
    coarse = Radial(n=4096).solve(width=0.01, t_end=0.01, dt=0.01)
    fine = Radial(n=8192).solve(width=0.01, t_end=0.01, dt=0.01)
    assert abs(coarse[-1, 1] - fine[-1, 1]) < 1.0


def test_energy_ledger_closes_at_each_saved_time():
    c = Radial().solve(width=0.01, t_end=0.015)
    qabs = c[:, 4]
    frac = np.abs(c[:, 8]) / np.maximum(qabs, 1e-15)
    assert np.max(frac) < 0.01


def test_long_pulse_reaches_separately_solved_steady_state():
    s = Radial()
    width = 30.0 / s.val[0]
    c = s.solve(width=width, t_end=width, dt=width / 400)
    steady = s.steady()
    expected = T0 + np.average(steady[s.hole], weights=s.area[s.hole])
    assert abs(c[-1, 1] - expected) < 0.1
