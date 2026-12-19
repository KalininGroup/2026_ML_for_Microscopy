"""Physics-informed 0D RC and 2D axisymmetric PDE laser-heating models for Challenge 2.9.

Models transient 785 nm elliptical Gaussian laser heating of amorphous WSe_x precursor films
on suspended CVD monolayer graphene (Movie S1) and CVD monolayer MoSe2 (Movie S2) over
200 nm holey SiNx TEM grids (2.5 um holes, 4.5 um pitch, 500 x 500 um window, 40 deg tilt).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import brentq, minimize_scalar
from scipy.special import i0e, k0, k1

SIGMA_SB = 5.670374419e-8  # Stefan-Boltzmann constant [W m^-2 K^-4]
K_B_EV = 8.617333262e-5    # Boltzmann constant [eV K^-1]


@dataclass(frozen=True)
class GeometryParams:
    """Published TEM grid and 785 nm Gaussian beam geometry (Liu et al., ACS Nano 2021)."""

    wavelength_nm: float = 785.0
    spot_wa_m: float = 5.2e-6        # 1/e^2 irradiance semi-major radius [m] (Wu/Liu/Fowlkes/Rack)
    spot_wb_m: float = 3.7e-6        # 1/e^2 irradiance semi-minor radius [m]
    grid_tilt_deg: float = 40.0
    hole_radius_m: float = 1.25e-6   # 2.5 um diameter hole
    hole_pitch_m: float = 4.5e-6     # 4.5 um center-to-center pitch
    sinx_thickness_m: float = 200e-9
    window_radius_m: float = 250e-6  # 500 x 500 um SiNx window (inscribed radius 250 um)

    @property
    def hole_porosity(self) -> float:
        """Area fraction of holes in the holey SiNx membrane."""
        return float(np.pi * (self.hole_radius_m ** 2) / (self.hole_pitch_m ** 2))

    @property
    def sinx_maxwell_k_factor(self) -> float:
        """2D Maxwell-Eucken effective conductivity factor (1 - phi)/(1 + phi)."""
        phi = self.hole_porosity
        return (1.0 - phi) / (1.0 + phi)

    @property
    def sinx_mass_factor(self) -> float:
        """Solid area fraction (1 - phi) for areal heat capacity of porous SiNx."""
        return 1.0 - self.hole_porosity

    @property
    def spot_w_eff_m(self) -> float:
        """Geometric-mean 1/e^2 beam radius sqrt(w_a * w_b) [m]."""
        return float(np.sqrt(self.spot_wa_m * self.spot_wb_m))


@dataclass(frozen=True)
class MaterialParams:
    """Literature-grounded thermophysical and optical properties at 785 nm."""

    # Optical absorptances at 785 nm (from published-exposure-metadata.csv)
    abs_graphene: float = 0.023
    abs_mose2: float = 0.060       # midpoint of 5-7% range
    abs_precursor: float = 0.050   # amorphous WSe_x initial estimate
    abs_sinx: float = 0.0002       # 0.02%

    # Thicknesses [m]
    h_graphene: float = 0.335e-9
    h_mose2: float = 0.65e-9
    h_precursor: float = 2.0e-9    # ~2-3 layers equivalent amorphous PLD WSe_x

    # Room-temperature (300 K) in-plane thermal conductivities [W m^-1 K^-1]
    # MoSe2: 59 +/- 18 W/mK (Zhang et al., ACS AMI 2015)
    k_mose2_300: float = 59.0
    # Coated/supported graphene: ZA phonon damping drops k from ~2000 to ~300-600 W/mK
    # (Cai et al., Nano Lett. 2010; Koniakhin et al., PRB 2017)
    k_graphene_susp_300: float = 450.0
    k_graphene_supp_300: float = 300.0
    k_precursor: float = 1.0       # amorphous WSe_x
    # Low-stress 200 nm LPCVD SiNx: ~2.5-5 W/mK (Ftouni et al., PRB 2015; Sikora et al., RSI 2012)
    k_sinx_300: float = 3.5

    # Temperature scaling exponents:
    # Crystalline 2D films: k(T) = k_300 * (300 / max(T, T_floor))^gamma
    gamma_mose2: float = 0.80
    gamma_graphene: float = 0.60
    # Amorphous SiNx (glass-like): k(T) = k_300 * (min(T, 700) / 300)^gamma_sinx
    gamma_sinx: float = 0.35

    # Interfacial thermal conductance between 2D film and SiNx rim [W m^-2 K^-1]
    # MoSe2: 0.1-1.0 MW/m^2K (Zhang et al., ACS AMI 2015)
    # Graphene: ~28 MW/m^2K (Cai et al., Nano Lett. 2010)
    g_int_mose2: float = 0.5e6
    g_int_graphene: float = 28.0e6

    # Volumetric heat capacities rho * c_p [J m^-3 K^-1]
    rhocp_graphene: float = 2260.0 * 710.0
    rhocp_mose2: float = 6900.0 * 250.0
    rhocp_precursor: float = 8500.0 * 220.0
    rhocp_sinx: float = 3100.0 * 700.0

    # Hemispherical thermal emissivity (two-sided radiative cooling in TEM vacuum)
    emissivity: float = 0.10

    # Effective CW calibration factor (lumps specimen-plane optical coupling, beam geometry,
    # absorptance, and support-conductance discrepancies; anchored to Figure S10 CW EELS).
    calibration_factor: float = 1.0


@dataclass(frozen=True)
class EELSCalibrationResult:
    """Calibration of the thermal model against Figure S10 CW bare MoSe2 EELS."""

    powers_mw: list[float]
    exciton_a_ev: list[float]
    inferred_temp_k: list[float]
    modeled_temp_k: list[float]
    residuals_k: list[float]
    loo_cv_pred_k: list[float]
    loo_cv_rmse_k: float
    eels_slope_origin_k_per_mw: float
    eels_slope_free_k_per_mw: float
    eels_intercept_k: float
    model_slope_k_per_mw: float
    fitted_calibration_factor: float
    rmse_k: float
    odonnell_s: float
    odonnell_hw_mev: float
    odonnell_e0_ev: float
    g_eff_bare_mose2_w_per_k: float


@dataclass
class SimulationResult:
    """Complete transient 2D PDE + matched 0D RC thermal simulation output.

    Explicitly separates the three key radial temperatures at pulse end:
      - T(0):   hole center temperature (t_end_center_k)
      - T(R^-): suspended film edge temperature extrapolated to r = R_hole^- (t_end_film_edge_k)
      - T(R^+): supported SiNx membrane temperature immediately outside rim (t_end_support_rim_k)
    Giving:
      - delta_t_film_k              = T(0) - T(R^-)   [in-film center-to-edge drop]
      - delta_t_contact_k           = T(R^-) - T(R^+) [rim interfacial contact jump]
      - delta_t_center_to_support_k = T(0) - T(R^+)   [combined center-to-support drop]
    """

    case_name: str
    substrate: str
    has_precursor: bool
    power_mw: float
    pulse_width_us: float
    t0_k: float
    n_hole: int
    times_s: np.ndarray
    t_center_k: np.ndarray
    t_film_edge_k: np.ndarray
    t_support_rim_k: np.ndarray
    t_0d_k: np.ndarray
    r_m: np.ndarray
    t_profile_end_k: np.ndarray
    t_profile_ss_k: np.ndarray
    t_end_center_k: float
    t_end_film_edge_k: float
    t_end_support_rim_k: float
    t_end_0d_k: float
    t_ss_center_k: float
    delta_t_film_k: float
    delta_t_contact_k: float
    delta_t_center_to_support_k: float
    max_radial_gradient_k_per_um: float
    thermal_strain_scale_pct: float
    constrained_stress_scale_gpa: float
    fraction_of_ss: float
    cooling_half_time_us: float
    tau_hole_us: float
    tau_0d_ms: float
    g_0d_w_per_k: float
    c_0d_j_per_k: float
    p_abs_hole_uw: float
    p_abs_total_uw: float
    energy_absorbed_nj: float
    energy_stored_end_nj: float
    energy_dissipated_nj: float
    energy_balance_rel_err: float


def combined_absorptance(*absorptances: float) -> float:
    """Thin-film non-coherent Beer-Lambert combined absorptance 1 - prod(1 - A_i)."""
    trans = 1.0
    for a in absorptances:
        trans *= max(0.0, 1.0 - a)
    return 1.0 - trans


def beam_irradiance_azimuthal_avg(
    r_m: np.ndarray,
    power_w: float,
    geom: GeometryParams,
    beam_offset_m: float = 0.0,
) -> np.ndarray:
    """Exact azimuthal average of elliptical Gaussian irradiance I(x,y) at radius r [W m^-2].

    For centered beam (beam_offset_m == 0):
        I_avg(r) = (2 P / (pi w_a w_b)) exp(-(a - b) r^2) i0e(b r^2)
    where a = 1/w_a^2 + 1/w_b^2, b = |1/w_b^2 - 1/w_a^2|.
    For non-zero lateral beam offset (along semi-major axis), computes high-accuracy
    36-point angular quadrature around each ring.
    """
    wa, wb = geom.spot_wa_m, geom.spot_wb_m
    r_arr = np.asarray(r_m, dtype=float)
    if beam_offset_m == 0.0:
        a = 1.0 / (wa ** 2) + 1.0 / (wb ** 2)
        b = abs(1.0 / (wb ** 2) - 1.0 / (wa ** 2))
        r2 = r_arr ** 2
        return (2.0 * power_w / (np.pi * wa * wb)) * np.exp(-(a - b) * r2) * i0e(b * r2)

    th = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
    x = r_arr[:, None] * np.cos(th[None, :]) - beam_offset_m
    y = r_arr[:, None] * np.sin(th[None, :])
    irrad = (2.0 * power_w / (np.pi * wa * wb)) * np.exp(-2.0 * (x / wa) ** 2 - 2.0 * (y / wb) ** 2)
    return np.mean(irrad, axis=1)


def hole_beam_overlap_fraction(
    geom: GeometryParams,
    beam_offset_m: float = 0.0,
    n_r: int = 400,
    n_th: int = 360,
) -> float:
    """Fraction of total elliptical Gaussian beam power falling inside the circular hole r <= R."""
    r = np.linspace(0.0, geom.hole_radius_m, n_r)
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    rr, tt = np.meshgrid(r, th, indexing="ij")
    x = rr * np.cos(tt) - beam_offset_m
    y = rr * np.sin(tt)
    wa, wb = geom.spot_wa_m, geom.spot_wb_m
    irrad = (2.0 / (np.pi * wa * wb)) * np.exp(-2.0 * (x / wa) ** 2 - 2.0 * (y / wb) ** 2)
    dr = r[1] - r[0]
    dth = th[1] - th[0]
    return float(np.sum(irrad * rr) * dr * dth)


def invert_eels_exciton_a(
    eels_csv: Path | str,
    odonnell_s: float = 1.93,
    odonnell_hw_ev: float = 0.0116,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Invert Figure S10 monolayer MoSe2 EELS exciton-A energies to temperature [K].

    Uses the O'Donnell-Chen relation (Appl. Phys. Lett. 58, 2924, 1991) with the
    single-layer MoSe2 parameters of Tongay et al. (Nano Lett. 12, 5576, 2012;
    S = 1.93, <hw> = 11.6 meV), as adopted by Liu et al., anchored to the
    measured 0 mW peak at the 77 K mount temperature.
    """
    df = pd.read_csv(eels_csv)
    powers_mw = df["reported_laser_power_mW"].to_numpy(dtype=float)
    energies_ev = df["approx_exciton_A_peak_eV"].to_numpy(dtype=float)
    t_mount = float(df["mount_temperature_K"].iloc[0])

    def e_odc(temp_k: float, e0: float) -> float:
        return e0 - odonnell_s * odonnell_hw_ev * (
            1.0 / np.tanh(odonnell_hw_ev / (2.0 * K_B_EV * temp_k)) - 1.0
        )

    idx0 = int(np.argmin(powers_mw))
    e0_ev = float(
        energies_ev[idx0]
        + odonnell_s * odonnell_hw_ev * (1.0 / np.tanh(odonnell_hw_ev / (2.0 * K_B_EV * t_mount)) - 1.0)
    )
    temps_k = np.array(
        [
            t_mount if p == 0.0 else brentq(lambda t: e_odc(t, e0_ev) - e, 40.0, 3000.0)
            for p, e in zip(powers_mw, energies_ev)
        ],
        dtype=float,
    )
    return powers_mw, energies_ev, temps_k, e0_ev


def _build_film_functions(
    substrate: str,
    has_precursor: bool,
    geom: GeometryParams,
    mat: MaterialParams,
    constant_k: bool = False,
) -> tuple[
    float,
    float,
    Callable[[np.ndarray], np.ndarray],
    float,
    Callable[[np.ndarray], np.ndarray],
    float,
    float,
]:
    """Return (A_hole, A_out, kh_hole_fn, Cs_hole, kh_out_fn, Cs_out, g_int) for a specimen."""
    sub = substrate.lower().strip()
    kh_prec = (mat.k_precursor * mat.h_precursor) if has_precursor else 0.0
    cs_prec = (mat.rhocp_precursor * mat.h_precursor) if has_precursor else 0.0
    a_prec = mat.abs_precursor if has_precursor else 0.0

    cs_sinx = mat.rhocp_sinx * geom.sinx_mass_factor * geom.sinx_thickness_m

    def kh_sinx_fn(temp_k: np.ndarray) -> np.ndarray:
        if constant_k:
            k_s = np.full_like(temp_k, mat.k_sinx_300, dtype=float)
        else:
            t_eff = np.clip(temp_k, 50.0, 900.0)
            k_s = mat.k_sinx_300 * (np.minimum(t_eff, 700.0) / 300.0) ** mat.gamma_sinx
        return k_s * geom.sinx_maxwell_k_factor * geom.sinx_thickness_m

    if sub in ("graphene", "gr", "s1"):
        a_hole = combined_absorptance(mat.abs_graphene, a_prec)
        a_out = combined_absorptance(mat.abs_graphene, a_prec, mat.abs_sinx)
        cs_sub = mat.rhocp_graphene * mat.h_graphene
        g_int = mat.g_int_graphene

        def kh_hole_fn(temp_k: np.ndarray) -> np.ndarray:
            if constant_k:
                k_g = np.full_like(temp_k, mat.k_graphene_susp_300, dtype=float)
            else:
                t_eff = np.maximum(temp_k, 200.0)
                k_g = mat.k_graphene_susp_300 * (300.0 / t_eff) ** mat.gamma_graphene
            return k_g * mat.h_graphene + kh_prec

        def kh_out_fn(temp_k: np.ndarray) -> np.ndarray:
            if constant_k:
                k_g = np.full_like(temp_k, mat.k_graphene_supp_300, dtype=float)
            else:
                t_eff = np.maximum(temp_k, 200.0)
                k_g = mat.k_graphene_supp_300 * (300.0 / t_eff) ** mat.gamma_graphene
            return kh_sinx_fn(temp_k) + k_g * mat.h_graphene + kh_prec

    elif sub in ("mose2", "s2"):
        a_hole = combined_absorptance(mat.abs_mose2, a_prec)
        a_out = combined_absorptance(mat.abs_mose2, a_prec, mat.abs_sinx)
        cs_sub = mat.rhocp_mose2 * mat.h_mose2
        g_int = mat.g_int_mose2

        def kh_hole_fn(temp_k: np.ndarray) -> np.ndarray:
            if constant_k:
                k_m = np.full_like(temp_k, mat.k_mose2_300, dtype=float)
            else:
                t_eff = np.maximum(temp_k, 150.0)
                k_m = mat.k_mose2_300 * (300.0 / t_eff) ** mat.gamma_mose2
            return k_m * mat.h_mose2 + kh_prec

        def kh_out_fn(temp_k: np.ndarray) -> np.ndarray:
            return kh_sinx_fn(temp_k) + kh_hole_fn(temp_k)

    else:
        raise ValueError(f"Unsupported substrate '{substrate}'. Expected 'graphene' or 'MoSe2'.")

    cs_hole = cs_sub + cs_prec
    cs_out = cs_sinx + cs_sub + cs_prec
    return a_hole, a_out, kh_hole_fn, cs_hole, kh_out_fn, cs_out, g_int


def _rim_contact_resistance(kh_film_w_per_k: float, g_int_w_per_m2k: float, r_hole_m: float) -> float:
    """Interfacial thermal contact resistance between suspended 2D film and SiNx rim [K/W]."""
    if g_int_w_per_m2k <= 0.0 or not np.isfinite(g_int_w_per_m2k):
        return 0.0
    l_h = np.sqrt(kh_film_w_per_k / g_int_w_per_m2k)
    arg = r_hole_m / l_h
    ratio = 1.0 if arg > 50.0 else float(k0(arg) / k1(arg))
    return float(ratio / (2.0 * np.pi * r_hole_m * np.sqrt(kh_film_w_per_k * g_int_w_per_m2k)))


def extrapolate_film_edge_temp(profile: np.ndarray, n_hole: int) -> float:
    """Extrapolate suspended-film temperature to r = R_hole^- using the last two hole cells.

    Because the hole cells are uniformly spaced with centers at R - 1.5*dr and R - 0.5*dr,
    linear extrapolation to r = R^- is exact to O(dr^2): T(R^-) = 1.5*T[n_hole-1] - 0.5*T[n_hole-2].
    """
    return float(1.5 * profile[n_hole - 1] - 0.5 * profile[n_hole - 2])


def solve_0d_rc(
    power_abs_w: float,
    pulse_width_s: float,
    c_eff_j_per_k: float,
    g_eff_w_per_k: float,
    t0_k: float,
    times_s: np.ndarray,
    verify_ode: bool = False,
) -> np.ndarray:
    """Solve 1-temperature heat balance C d(Delta T)/dt = P_abs(t) - G Delta T."""
    times = np.asarray(times_s, dtype=float)
    if power_abs_w == 0.0:
        if verify_ode:
            sol = solve_ivp(
                lambda t, y: [(0.0 - g_eff_w_per_k * y[0]) / c_eff_j_per_k],
                (0.0, float(times[-1])),
                [0.0],
                method="Radau",
            )
            assert np.allclose(sol.y[0], 0.0, atol=1e-14)
        return np.full_like(times, t0_k, dtype=float)

    tau = c_eff_j_per_k / g_eff_w_per_k
    dt_ss = power_abs_w / g_eff_w_per_k
    dt_end = dt_ss * (1.0 - np.exp(-pulse_width_s / tau))

    dt = np.where(
        times <= pulse_width_s,
        dt_ss * (1.0 - np.exp(-np.maximum(times, 0.0) / tau)),
        dt_end * np.exp(-np.maximum(times - pulse_width_s, 0.0) / tau),
    )

    if verify_ode:
        sol_on = solve_ivp(
            lambda t, y: [(power_abs_w - g_eff_w_per_k * y[0]) / c_eff_j_per_k],
            (0.0, pulse_width_s),
            [0.0],
            method="Radau",
            rtol=1e-9,
            atol=1e-12,
        )
        assert abs(sol_on.y[0, -1] - dt_end) < 1e-4 * max(1.0, dt_end)

    return t0_k + dt


def solve_2d_pde(
    substrate: str,
    power_mw: float,
    pulse_width_us: float,
    t0_k: float = 298.0,
    has_precursor: bool = True,
    geom: GeometryParams = GeometryParams(),
    mat: MaterialParams = MaterialParams(),
    t_end_s: float | None = None,
    n_hole: int = 50,
    n_out: int = 110,
    time_refinement: int = 1,
    include_contact_resistance: bool = True,
    constant_k: bool = False,
    beam_offset_m: float = 0.0,
    uniform_hole_flux_w: float | None = None,
    isothermal_rim: bool = False,
    case_name: str = "",
) -> SimulationResult:
    """Solve coupled nonlinear 2D axisymmetric radial heat PDE + matched 0D RC model.

    Note: The 0D RC model derives its effective conductance G_0D from the 2D steady-state
    thermal resistance (so 0D vs 2D agreement is a model-reduction comparison, NOT an
    independent validation). Zero-power runs execute the full tridiagonal matrix solver
    at every timestep (no shortcut) so zero-power conservation genuinely exercises the PDE.
    """
    pulse_s = pulse_width_us * 1e-6
    if t_end_s is None:
        t_end_s = max(pulse_s * 4.0, 2.5e-3 if pulse_s < 1e-3 else 30e-3)

    a_hole, a_out, kh_hole_fn, cs_hole, kh_out_fn, cs_out, g_int = _build_film_functions(
        substrate, has_precursor, geom, mat, constant_k=constant_k
    )

    if isothermal_rim:
        # Hole-only domain r in [0, R_hole] with Dirichlet T(R_hole) = T0 (for analytical benchmark)
        r_edges = np.linspace(0.0, geom.hole_radius_m, n_hole + 1)
        r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
        n_cells = len(r_c)
        area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
        in_hole = np.ones(n_cells, dtype=bool)
        outer_bc_r = geom.hole_radius_m
    else:
        r_edges_1 = np.linspace(0.0, geom.hole_radius_m, n_hole + 1)
        r_edges_2 = np.geomspace(geom.hole_radius_m, geom.window_radius_m, n_out + 1)
        r_edges = np.concatenate([r_edges_1, r_edges_2[1:]])
        r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
        n_cells = len(r_c)
        area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
        in_hole = r_c < geom.hole_radius_m
        outer_bc_r = geom.window_radius_m

    r_f = r_edges[1:-1]
    rim_face_idx = n_hole - 1

    cs_cell = np.where(in_hole, cs_hole, cs_out)
    c_cell = cs_cell * area

    p_eff_w = (power_mw * 1e-3) * mat.calibration_factor
    if uniform_hole_flux_w is not None:
        q_flux = uniform_hole_flux_w / (np.pi * geom.hole_radius_m ** 2)
        q_on = np.where(in_hole, q_flux * area, 0.0)
    else:
        irrad = beam_irradiance_azimuthal_avg(r_c, p_eff_w, geom, beam_offset_m=beam_offset_m)
        a_cell = np.where(in_hole, a_hole, a_out)
        q_on = a_cell * irrad * area

    p_abs_hole_w = float(np.sum(q_on[in_hole]))
    p_abs_total_w = float(np.sum(q_on))

    def build_matrix(temp_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        kh_h = kh_hole_fn(temp_vec)
        kh_o = kh_out_fn(temp_vec)
        kh_cell = np.where(in_hole, kh_h, kh_o)

        r_left = np.log(r_f / r_c[:-1]) / (2.0 * np.pi * kh_cell[:-1])
        r_right = np.log(r_c[1:] / r_f) / (2.0 * np.pi * kh_cell[1:])
        r_face = r_left + r_right
        if include_contact_resistance and (not isothermal_rim):
            r_face[rim_face_idx] += _rim_contact_resistance(
                float(kh_h[rim_face_idx]), g_int, geom.hole_radius_m
            )
        g_face = 1.0 / r_face
        g_bc = float(2.0 * np.pi * kh_cell[-1] / np.log(outer_bc_r / r_c[-1]))
        g_rad = (
            2.0
            * mat.emissivity
            * SIGMA_SB
            * area
            * (temp_vec ** 2 + t0_k ** 2)
            * (temp_vec + t0_k)
        )
        diag = np.zeros(n_cells)
        diag[:-1] += g_face
        diag[1:] += g_face
        diag[-1] += g_bc
        diag += g_rad
        return diag, -g_face, -g_face, g_bc, g_rad

    # Steady-state profile via Picard iteration (executes matrix solve even at 0 power)
    dt_ss = np.zeros(n_cells)
    for _ in range(15):
        diag, upper, lower, _, _ = build_matrix(t0_k + dt_ss)
        ab = np.zeros((3, n_cells))
        ab[0, 1:] = upper
        ab[1, :] = diag
        ab[2, :-1] = lower
        dt_next = solve_banded((1, 1), ab, q_on)
        if np.max(np.abs(dt_next - dt_ss)) < 1e-5:
            dt_ss = dt_next
            break
        dt_ss = dt_next

    n_log_h = 120 * time_refinement
    n_lin_h = 40 * time_refinement
    n_log_c = 110 * time_refinement
    n_lin_c = 40 * time_refinement
    t_heat = np.unique(
        np.concatenate(
            [[0.0], np.geomspace(1e-9, pulse_s, n_log_h), np.linspace(0.0, pulse_s, n_lin_h), [pulse_s]]
        )
    )
    t_cool = pulse_s + np.unique(
        np.concatenate(
            [
                np.geomspace(1e-9, max(t_end_s - pulse_s, 1e-6), n_log_c),
                np.linspace(1e-6, max(t_end_s - pulse_s, 2e-6), n_lin_c),
            ]
        )
    )
    times = np.concatenate([t_heat, t_cool])

    dt_state = np.zeros(n_cells)
    t_center = np.empty(len(times))
    t_film_edge = np.empty(len(times))
    t_support_rim = np.empty(len(times))
    t_center[0] = t0_k
    t_film_edge[0] = t0_k
    t_support_rim[0] = t0_k
    dt_end_profile = np.zeros(n_cells)

    # Track integrated energy balance directly from Backward Euler step fluxes (exact conservation check)
    e_absorbed = 0.0
    e_dissipated = 0.0
    for k in range(len(times) - 1):
        dt_step = times[k + 1] - times[k]
        is_on = times[k + 1] <= pulse_s + 1e-15
        q_vec = q_on if is_on else np.zeros(n_cells)

        dt_guess = dt_state.copy()
        g_bc_step = 0.0
        g_rad_step = np.zeros(n_cells)
        for _ in range(2):
            diag, upper, lower, g_bc_step, g_rad_step = build_matrix(t0_k + dt_guess)
            ab = np.zeros((3, n_cells))
            ab[0, 1:] = upper
            ab[1, :] = c_cell / dt_step + diag
            ab[2, :-1] = lower
            dt_guess = solve_banded((1, 1), ab, (c_cell / dt_step) * dt_state + q_vec)
        dt_state = dt_guess

        e_absorbed += float(np.sum(q_vec)) * dt_step
        p_loss = float(g_bc_step * dt_state[-1] + np.sum(g_rad_step * dt_state))
        e_dissipated += p_loss * dt_step

        t_center[k + 1] = t0_k + dt_state[0]
        t_film_edge[k + 1] = t0_k + extrapolate_film_edge_temp(dt_state, n_hole)
        t_support_rim[k + 1] = t0_k if isothermal_rim else float(t0_k + dt_state[n_hole])
        if abs(times[k + 1] - pulse_s) < 1e-15:
            dt_end_profile = dt_state.copy()

    e_stored_end = float(np.sum(c_cell * dt_state))
    if e_absorbed > 0.0:
        energy_rel_err = float(abs(e_absorbed - (e_stored_end + e_dissipated)) / e_absorbed)
    else:
        energy_rel_err = 0.0

    t_end_center = float(t0_k + dt_end_profile[0])
    t_end_film_edge = float(t0_k + extrapolate_film_edge_temp(dt_end_profile, n_hole))
    t_end_support_rim = t0_k if isothermal_rim else float(t0_k + dt_end_profile[n_hole])
    t_ss_center = float(t0_k + dt_ss[0])

    dt_film = t_end_center - t_end_film_edge
    dt_contact = t_end_film_edge - t_end_support_rim
    dt_center_to_support = t_end_center - t_end_support_rim

    # Cooling half-time: elapsed time after pulse_s for Delta T_center to drop by 50%
    idx_end = int(np.argmin(np.abs(times - pulse_s)))
    dt_peak = t_end_center - t0_k
    cooling_half_us = 0.0
    if dt_peak > 1e-9:
        post_t = times[idx_end:] - pulse_s
        post_dt = t_center[idx_end:] - t0_k
        below = np.where(post_dt <= 0.5 * dt_peak)[0]
        if len(below) > 0:
            i_b = int(below[0])
            if i_b > 0:
                t1, t2 = post_t[i_b - 1], post_t[i_b]
                y1, y2 = post_dt[i_b - 1], post_dt[i_b]
                frac = (0.5 * dt_peak - y1) / (y2 - y1) if y2 != y1 else 0.0
                cooling_half_us = float((t1 + frac * (t2 - t1)) * 1e6)
            else:
                cooling_half_us = float(post_t[i_b] * 1e6)

    kh_hole_300 = float(kh_hole_fn(np.array([t0_k]))[0])
    d_hole = kh_hole_300 / cs_hole
    tau_hole_us = float((geom.hole_radius_m ** 2) / (5.783 * d_hole) * 1e6)

    # Matched 0D 1-temperature heat balance C dDeltaT/dt = P_abs_total - G_0D DeltaT
    r_0d = 2.5 * geom.spot_w_eff_m
    c_0d = float(np.sum(c_cell[r_c <= r_0d]))
    if p_abs_total_w > 0.0 and dt_ss[0] > 0.0:
        g_0d = float(p_abs_total_w / dt_ss[0])
    else:
        diag0, upper0, lower0, _, _ = build_matrix(np.full(n_cells, t0_k))
        ab0 = np.zeros((3, n_cells))
        ab0[0, 1:] = upper0
        ab0[1, :] = diag0
        ab0[2, :-1] = lower0
        q_unit = (
            np.where(in_hole, a_hole, a_out)
            * beam_irradiance_azimuthal_avg(r_c, 1e-3 * max(mat.calibration_factor, 1e-3), geom)
            * area
        )
        dt_unit = solve_banded((1, 1), ab0, q_unit)
        g_0d = float(np.sum(q_unit) / max(dt_unit[0], 1e-12))

    tau_0d_ms = (c_0d / g_0d) * 1e3
    t_0d = solve_0d_rc(p_abs_total_w, pulse_s, c_0d, g_0d, t0_k, times)
    t_end_0d = float(t_0d[idx_end])

    # Peak radial gradient strictly inside the suspended film [K / um]
    dT_dr_hole = np.gradient(dt_end_profile[:n_hole], r_c[:n_hole])
    max_grad_k_per_um = float(np.max(np.abs(dT_dr_hole)) * 1e-6)

    # Rough order-of-magnitude constrained-expansion scale estimate from IN-FILM Delta T_film
    # (Not a mechanical fracture/buckling prediction; see report caveats.)
    if substrate.lower().strip() in ("mose2", "s2"):
        cte, young_gpa, nu = 7.2e-6, 260.0, 0.23
    else:
        cte, young_gpa, nu = 3.0e-6, 1000.0, 0.17
    strain_scale = abs(cte * dt_film)
    stress_scale_gpa = young_gpa * strain_scale / (1.0 - nu)

    frac_ss = float(dt_end_profile[0] / dt_ss[0]) if dt_ss[0] > 0.0 else 1.0

    return SimulationResult(
        case_name=case_name or f"{substrate}_{power_mw:.1f}mW_{pulse_width_us:.0f}us",
        substrate=substrate,
        has_precursor=has_precursor,
        power_mw=power_mw,
        pulse_width_us=pulse_width_us,
        t0_k=t0_k,
        n_hole=n_hole,
        times_s=times,
        t_center_k=t_center,
        t_film_edge_k=t_film_edge,
        t_support_rim_k=t_support_rim,
        t_0d_k=t_0d,
        r_m=r_c,
        t_profile_end_k=t0_k + dt_end_profile,
        t_profile_ss_k=t0_k + dt_ss,
        t_end_center_k=t_end_center,
        t_end_film_edge_k=t_end_film_edge,
        t_end_support_rim_k=t_end_support_rim,
        t_end_0d_k=t_end_0d,
        t_ss_center_k=t_ss_center,
        delta_t_film_k=dt_film,
        delta_t_contact_k=dt_contact,
        delta_t_center_to_support_k=dt_center_to_support,
        max_radial_gradient_k_per_um=max_grad_k_per_um,
        thermal_strain_scale_pct=strain_scale * 100.0,
        constrained_stress_scale_gpa=stress_scale_gpa,
        fraction_of_ss=frac_ss,
        cooling_half_time_us=cooling_half_us,
        tau_hole_us=tau_hole_us,
        tau_0d_ms=tau_0d_ms,
        g_0d_w_per_k=g_0d,
        c_0d_j_per_k=c_0d,
        p_abs_hole_uw=p_abs_hole_w * 1e6,
        p_abs_total_uw=p_abs_total_w * 1e6,
        energy_absorbed_nj=e_absorbed * 1e9,
        energy_stored_end_nj=e_stored_end * 1e9,
        energy_dissipated_nj=e_dissipated * 1e9,
        energy_balance_rel_err=energy_rel_err,
    )


def solve_2d_steady_state_center(
    substrate: str,
    power_mw: float,
    t0_k: float,
    has_precursor: bool,
    geom: GeometryParams,
    mat: MaterialParams,
    n_hole: int = 35,
    n_out: int = 80,
    include_contact_resistance: bool = True,
    constant_k: bool = False,
) -> float:
    """Fast steady-state-only 2D axisymmetric PDE solve returning center temperature [K]."""
    p_eff_w = (power_mw * 1e-3) * mat.calibration_factor
    if p_eff_w <= 0.0:
        return t0_k
    a_hole, a_out, kh_hole_fn, _, kh_out_fn, _, g_int = _build_film_functions(
        substrate, has_precursor, geom, mat, constant_k=constant_k
    )
    r_edges_1 = np.linspace(0.0, geom.hole_radius_m, n_hole + 1)
    r_edges_2 = np.geomspace(geom.hole_radius_m, geom.window_radius_m, n_out + 1)
    r_edges = np.concatenate([r_edges_1, r_edges_2[1:]])
    r_c = 0.5 * (r_edges[:-1] + r_edges[1:])
    n_cells = len(r_c)
    area = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    in_hole = r_c < geom.hole_radius_m
    r_f = r_edges[1:-1]
    rim_face_idx = n_hole - 1
    q_on = np.where(in_hole, a_hole, a_out) * beam_irradiance_azimuthal_avg(r_c, p_eff_w, geom) * area

    dt_ss = np.zeros(n_cells)
    for _ in range(15):
        temp_vec = t0_k + dt_ss
        kh_h = kh_hole_fn(temp_vec)
        kh_o = kh_out_fn(temp_vec)
        kh_cell = np.where(in_hole, kh_h, kh_o)
        r_face = (
            np.log(r_f / r_c[:-1]) / (2.0 * np.pi * kh_cell[:-1])
            + np.log(r_c[1:] / r_f) / (2.0 * np.pi * kh_cell[1:])
        )
        if include_contact_resistance:
            r_face[rim_face_idx] += _rim_contact_resistance(
                float(kh_h[rim_face_idx]), g_int, geom.hole_radius_m
            )
        g_face = 1.0 / r_face
        g_bc = 2.0 * np.pi * kh_cell[-1] / np.log(geom.window_radius_m / r_c[-1])
        g_rad = 2.0 * mat.emissivity * SIGMA_SB * area * (temp_vec ** 2 + t0_k ** 2) * (temp_vec + t0_k)
        diag = np.zeros(n_cells)
        diag[:-1] += g_face
        diag[1:] += g_face
        diag[-1] += g_bc
        diag += g_rad
        ab = np.zeros((3, n_cells))
        ab[0, 1:] = -g_face
        ab[1, :] = diag
        ab[2, :-1] = -g_face
        dt_next = solve_banded((1, 1), ab, q_on)
        if np.max(np.abs(dt_next - dt_ss)) < 1e-5:
            dt_ss = dt_next
            break
        dt_ss = dt_next
    return float(t0_k + dt_ss[0])


def calibrate_eels_cw(
    eels_csv: Path | str,
    geom: GeometryParams = GeometryParams(),
    mat: MaterialParams = MaterialParams(),
    include_contact_resistance: bool = True,
) -> tuple[MaterialParams, EELSCalibrationResult]:
    """Calibrate effective CW calibration_factor against Figure S10 + leave-one-power-out CV."""
    powers_mw, energies_ev, temps_obs, e0_ev = invert_eels_exciton_a(eels_csv)
    t_mount = float(temps_obs[0])
    dt_obs = temps_obs - t_mount

    slope_origin = float(np.sum(powers_mw * dt_obs) / np.sum(powers_mw ** 2))
    slope_free, intercept = np.polyfit(powers_mw, dt_obs, 1)

    def fit_subset(mask: np.ndarray) -> float:
        p_sub = powers_mw[mask]
        t_sub = temps_obs[mask]

        def loss(c_cal: float) -> float:
            m_try = replace(mat, calibration_factor=c_cal)
            preds = np.array(
                [
                    solve_2d_steady_state_center(
                        "MoSe2", float(p), t_mount, False, geom, m_try, 35, 80, include_contact_resistance
                    )
                    for p in p_sub
                ]
            )
            return float(np.mean((preds - t_sub) ** 2))

        opt = minimize_scalar(loss, bounds=(0.03, 1.0), method="bounded", options={"xatol": 1e-4})
        return float(opt.x)

    c_fit = fit_subset(np.ones(len(powers_mw), dtype=bool))
    mat_cal = replace(mat, calibration_factor=c_fit)
    preds = np.array(
        [
            solve_2d_steady_state_center(
                "MoSe2", float(p), t_mount, False, geom, mat_cal, 40, 90, include_contact_resistance
            )
            for p in powers_mw
        ]
    )
    residuals = preds - temps_obs
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    model_slope = float(np.sum(powers_mw * (preds - t_mount)) / np.sum(powers_mw ** 2))

    # Leave-one-power-out cross-validation across the 6 non-zero power points
    loo_preds = np.copy(temps_obs)
    for i in range(len(powers_mw)):
        if powers_mw[i] == 0.0:
            loo_preds[i] = t_mount
            continue
        mask = np.ones(len(powers_mw), dtype=bool)
        mask[i] = False
        c_loo = fit_subset(mask)
        loo_preds[i] = solve_2d_steady_state_center(
            "MoSe2",
            float(powers_mw[i]),
            t_mount,
            False,
            geom,
            replace(mat, calibration_factor=c_loo),
            40,
            90,
            include_contact_resistance,
        )
    nonzero = powers_mw > 0.0
    loo_rmse = float(np.sqrt(np.mean((loo_preds[nonzero] - temps_obs[nonzero]) ** 2)))

    ref_92 = solve_2d_pde(
        substrate="MoSe2",
        power_mw=9.2,
        pulse_width_us=10000.0,
        t0_k=t_mount,
        has_precursor=False,
        geom=geom,
        mat=mat_cal,
        include_contact_resistance=include_contact_resistance,
    )

    calib = EELSCalibrationResult(
        powers_mw=[float(x) for x in powers_mw],
        exciton_a_ev=[float(x) for x in energies_ev],
        inferred_temp_k=[float(x) for x in temps_obs],
        modeled_temp_k=[float(x) for x in preds],
        residuals_k=[float(x) for x in residuals],
        loo_cv_pred_k=[float(x) for x in loo_preds],
        loo_cv_rmse_k=loo_rmse,
        eels_slope_origin_k_per_mw=slope_origin,
        eels_slope_free_k_per_mw=float(slope_free),
        eels_intercept_k=float(intercept),
        model_slope_k_per_mw=model_slope,
        fitted_calibration_factor=c_fit,
        rmse_k=rmse,
        odonnell_s=1.93,
        odonnell_hw_mev=11.6,
        odonnell_e0_ev=e0_ev,
        g_eff_bare_mose2_w_per_k=ref_92.g_0d_w_per_k,
    )
    return mat_cal, calib


def compute_arrhenius_dose(
    times_s: np.ndarray,
    temp_k: np.ndarray,
    ea_ev: float,
    t0_k: float = 298.0,
    t_horizon_s: float = 30e-3,
) -> float:
    """Baseline-subtracted Arrhenius dose proxy on a common horizon [0, t_horizon_s]."""
    mask = times_s <= t_horizon_s + 1e-12
    t_sub = times_s[mask]
    y_sub = np.maximum(0.0, np.exp(-ea_ev / (K_B_EV * temp_k[mask])) - np.exp(-ea_ev / (K_B_EV * t0_k)))
    return float(np.trapezoid(y_sub, t_sub))


def run_arrhenius_sensitivity(
    res_s1: SimulationResult,
    res_s2_10: SimulationResult,
    res_s2_300: SimulationResult,
    eas_ev: tuple[float, ...] = (0.5, 0.8, 1.0, 1.2, 1.5),
) -> list[dict[str, float]]:
    """Exploratory sensitivity of relative Arrhenius dose across activation energies E_a."""
    horizon = 30e-3
    rows = []
    for ea in eas_ev:
        d_s1 = compute_arrhenius_dose(res_s1.times_s, res_s1.t_center_k, ea, res_s1.t0_k, horizon)
        d_s2_10 = compute_arrhenius_dose(res_s2_10.times_s, res_s2_10.t_center_k, ea, res_s2_10.t0_k, horizon)
        d_s2_300 = compute_arrhenius_dose(res_s2_300.times_s, res_s2_300.t_center_k, ea, res_s2_300.t0_k, horizon)
        rows.append(
            {
                "ea_ev": ea,
                "s2_300us_over_s1_10ms": float(d_s2_300 / max(d_s1, 1e-300)),
                "s2_10ms_over_s2_300us": float(d_s2_10 / max(d_s2_300, 1e-300)),
                "dose_s1_10ms": d_s1,
                "dose_s2_10ms": d_s2_10,
                "dose_s2_300us": d_s2_300,
            }
        )
    return rows


def run_uncertainty_ensemble(
    eels_csv: Path | str,
    geom: GeometryParams = GeometryParams(),
    base_mat: MaterialParams = MaterialParams(),
    n_samples: int = 80,
    seed: int = 42,
    transfer_uncertainty_frac: float = 0.0,
) -> dict[str, object]:
    """Constrained Monte Carlo uncertainty propagation with PAIRED pulse-width differences.

    Each draw samples physical priors, anchors ``calibration_factor`` to Figure S10 CW EELS
    (within +/-10% experimental slope uncertainty, plus optional CW-to-pulsed calibration-transfer
    perturbation ``transfer_uncertainty_frac``), and evaluates ALL three cases on the exact same
    sampled specimen so paired differences (10 ms vs 300 us) isolate the pulse-width effect.
    """
    rng = np.random.default_rng(seed)
    powers_mw, _, temps_obs, _ = invert_eels_exciton_a(eels_csv)
    t_mount = float(temps_obs[0])
    dt_obs = temps_obs - t_mount
    target_slope_base = float(np.sum(powers_mw * dt_obs) / np.sum(powers_mw ** 2))
    p_anchor = 16.1

    cases_spec = [
        ("S1_graphene_9.2mW_10ms", "graphene", 9.2, 10000.0),
        ("S2_mose2_9.2mW_10ms", "MoSe2", 9.2, 10000.0),
        ("S2_mose2_9.2mW_300us", "MoSe2", 9.2, 300.0),
    ]
    records: dict[str, list[dict[str, float]]] = {c[0]: [] for c in cases_spec}

    for _ in range(n_samples):
        a_mose2 = float(rng.uniform(0.050, 0.070))
        a_gr = float(rng.uniform(0.021, 0.025))
        a_prec = float(rng.uniform(0.035, 0.065))
        k_mose2 = float(np.clip(rng.normal(59.0, 12.0), 35.0, 85.0))
        k_gr_susp = float(np.exp(rng.uniform(np.log(250.0), np.log(800.0))))
        k_gr_supp = float(k_gr_susp * rng.uniform(0.55, 0.85))
        k_sinx = float(np.exp(rng.uniform(np.log(2.5), np.log(10.0))))
        g_int_mose2 = float(10.0 ** rng.uniform(5.0, 6.0))
        h_prec = float(rng.uniform(1.0e-9, 3.5e-9))
        gamma_m = float(rng.uniform(0.55, 1.0))
        eels_slope_draw = float(target_slope_base * rng.uniform(0.90, 1.10))
        target_t_anchor = t_mount + eels_slope_draw * p_anchor

        m_draw = replace(
            base_mat,
            abs_mose2=a_mose2,
            abs_graphene=a_gr,
            abs_precursor=a_prec,
            k_mose2_300=k_mose2,
            k_graphene_susp_300=k_gr_susp,
            k_graphene_supp_300=k_gr_supp,
            k_sinx_300=k_sinx,
            g_int_mose2=g_int_mose2,
            h_precursor=h_prec,
            gamma_mose2=gamma_m,
        )

        def err_cal(c_val: float) -> float:
            return solve_2d_steady_state_center(
                "MoSe2", p_anchor, t_mount, False, geom, replace(m_draw, calibration_factor=c_val), 30, 70
            ) - target_t_anchor

        c_draw = float(brentq(err_cal, 0.02, 1.5, xtol=1e-3))
        if transfer_uncertainty_frac > 0.0:
            c_draw *= float(rng.uniform(1.0 - transfer_uncertainty_frac, 1.0 + transfer_uncertainty_frac))
        m_draw = replace(m_draw, calibration_factor=c_draw)

        for cname, sub, p_mw, pw_us in cases_spec:
            res = solve_2d_pde(
                substrate=sub,
                power_mw=p_mw,
                pulse_width_us=pw_us,
                t0_k=298.0,
                has_precursor=True,
                geom=geom,
                mat=m_draw,
                t_end_s=30e-3,
                n_hole=30,
                n_out=70,
                case_name=cname,
            )
            dose_1ev = compute_arrhenius_dose(res.times_s, res.t_center_k, 1.0, 298.0, 30e-3)
            records[cname].append(
                {
                    "t_end_center_k": res.t_end_center_k,
                    "t_end_film_edge_k": res.t_end_film_edge_k,
                    "t_end_support_rim_k": res.t_end_support_rim_k,
                    "t_end_0d_k": res.t_end_0d_k,
                    "delta_t_film_k": res.delta_t_film_k,
                    "delta_t_contact_k": res.delta_t_contact_k,
                    "delta_t_center_to_support_k": res.delta_t_center_to_support_k,
                    "fraction_of_ss": res.fraction_of_ss,
                    "cooling_half_time_us": res.cooling_half_time_us,
                    "dose_1ev": dose_1ev,
                    "calibration_factor": c_draw,
                }
            )

    def pct_stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "p10": float(np.percentile(arr, 10)),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    marginal: dict[str, dict[str, object]] = {}
    dfs: dict[str, pd.DataFrame] = {}
    for cname, rows in records.items():
        df_r = pd.DataFrame(rows)
        dfs[cname] = df_r
        marginal[cname] = {
            "n_samples": len(rows),
            "t_end_center_k": pct_stats(df_r["t_end_center_k"].to_numpy()),
            "t_end_film_edge_k": pct_stats(df_r["t_end_film_edge_k"].to_numpy()),
            "t_end_support_rim_k": pct_stats(df_r["t_end_support_rim_k"].to_numpy()),
            "t_end_0d_k": pct_stats(df_r["t_end_0d_k"].to_numpy()),
            "delta_t_film_k": pct_stats(df_r["delta_t_film_k"].to_numpy()),
            "delta_t_contact_k": pct_stats(df_r["delta_t_contact_k"].to_numpy()),
            "delta_t_center_to_support_k": pct_stats(df_r["delta_t_center_to_support_k"].to_numpy()),
            "fraction_of_ss": pct_stats(df_r["fraction_of_ss"].to_numpy()),
            "samples": rows,
        }

    # PAIRED pulse-width statistics (row-matched across identical sampled specimens!)
    df_s1 = dfs["S1_graphene_9.2mW_10ms"]
    df_10 = dfs["S2_mose2_9.2mW_10ms"]
    df_300 = dfs["S2_mose2_9.2mW_300us"]

    d_center = (df_10["t_end_center_k"] - df_300["t_end_center_k"]).to_numpy()
    d_support = (df_10["t_end_support_rim_k"] - df_300["t_end_support_rim_k"]).to_numpy()
    d_film_grad = (df_10["delta_t_film_k"] - df_300["delta_t_film_k"]).to_numpy()
    d_contact = (df_10["delta_t_contact_k"] - df_300["delta_t_contact_k"]).to_numpy()
    retained_rise = ((df_300["t_end_center_k"] - 298.0) / (df_10["t_end_center_k"] - 298.0)).to_numpy()
    s2_300_minus_s1 = (df_300["t_end_center_k"] - df_s1["t_end_center_k"]).to_numpy()
    dose_ratio_s2_300_over_s1 = (
        df_300["dose_1ev"].to_numpy() / np.maximum(df_s1["dose_1ev"].to_numpy(), 1e-300)
    )
    dose_ratio_10_over_300 = (
        df_10["dose_1ev"].to_numpy() / np.maximum(df_300["dose_1ev"].to_numpy(), 1e-300)
    )

    paired = {
        "n_pairs": n_samples,
        "center_reduction_10ms_minus_300us_k": pct_stats(d_center),
        "support_reduction_10ms_minus_300us_k": pct_stats(d_support),
        "film_gradient_reduction_10ms_minus_300us_k": pct_stats(d_film_grad),
        "contact_drop_reduction_10ms_minus_300us_k": pct_stats(d_contact),
        "retained_temp_rise_fraction": pct_stats(retained_rise),
        "frac_draws_300us_cooler_than_10ms": float(np.mean(d_center > 0.0)),
        "s2_300us_minus_s1_10ms_k": pct_stats(s2_300_minus_s1),
        "frac_draws_s2_300us_warmer_than_s1_10ms": float(np.mean(s2_300_minus_s1 > 0.0)),
        "exploratory_dose_1ev_s2_300us_over_s1_10ms": pct_stats(dose_ratio_s2_300_over_s1),
        "exploratory_dose_1ev_s2_10ms_over_s2_300us": pct_stats(dose_ratio_10_over_300),
        "raw_center_reduction_k": d_center.tolist(),
        "raw_support_reduction_k": d_support.tolist(),
        "raw_film_grad_reduction_k": d_film_grad.tolist(),
        "raw_retained_rise_pct": (retained_rise * 100.0).tolist(),
    }

    return {"marginal": marginal, "paired": paired}


def run_oat_sensitivity(
    eels_csv: Path | str,
    geom: GeometryParams = GeometryParams(),
    base_mat: MaterialParams = MaterialParams(),
) -> list[dict[str, object]]:
    """One-at-a-time (OAT) parameter sensitivity for S2 MoSe2 at 9.2 mW, 300 us."""
    powers_mw, _, temps_obs, _ = invert_eels_exciton_a(eels_csv)
    t_mount = float(temps_obs[0])
    target_slope = float(np.sum(powers_mw * (temps_obs - t_mount)) / np.sum(powers_mw ** 2))
    p_anchor = 16.1
    target_t = t_mount + target_slope * p_anchor

    def eval_mat(m: MaterialParams, recalibrate: bool = True) -> tuple[float, float]:
        if recalibrate:
            def err(c_val: float) -> float:
                return solve_2d_steady_state_center(
                    "MoSe2", p_anchor, t_mount, False, geom, replace(m, calibration_factor=c_val), 30, 70
                ) - target_t

            c_val = float(brentq(err, 0.02, 1.5, xtol=1e-3))
            m = replace(m, calibration_factor=c_val)
        r300 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, m, n_hole=35, n_out=80)
        return r300.t_end_center_k, r300.delta_t_film_k

    base_t, base_film = eval_mat(base_mat, recalibrate=True)
    def err_base(c_val: float) -> float:
        return solve_2d_steady_state_center(
            "MoSe2", p_anchor, t_mount, False, geom, replace(base_mat, calibration_factor=c_val), 30, 70
        ) - target_t

    c_base = float(brentq(err_base, 0.02, 1.5, xtol=1e-3))
    m_base_cal = replace(base_mat, calibration_factor=c_base)

    sweeps = [
        ("Calibration transfer (+/-20% stress test)", "calibration_factor", c_base * 0.80, c_base * 1.20, False),
        ("SiNx conductivity k_SiNx (2.5-10 W/mK)", "k_sinx_300", 2.5, 10.0, True),
        ("Precursor absorptance A_WSex (3.5-6.5%)", "abs_precursor", 0.035, 0.065, True),
        ("MoSe2 absorptance A_MoSe2 (5-7%)", "abs_mose2", 0.050, 0.070, True),
        ("Interface conductance G_int (0.1-1.0 MW/m2K)", "g_int_mose2", 0.1e6, 1.0e6, True),
        ("MoSe2 conductivity k_MoSe2 (41-77 W/mK)", "k_mose2_300", 41.0, 77.0, True),
        ("Precursor thickness h_WSex (1.0-3.5 nm)", "h_precursor", 1.0e-9, 3.5e-9, True),
    ]

    results = []
    for label, field, lo, hi, recal in sweeps:
        m_lo = replace(m_base_cal, **{field: lo})
        m_hi = replace(m_base_cal, **{field: hi})
        t_lo, f_lo = eval_mat(m_lo, recalibrate=recal)
        t_hi, f_hi = eval_mat(m_hi, recalibrate=recal)
        results.append(
            {
                "parameter": label,
                "base_t_k": base_t,
                "t_low_k": t_lo,
                "t_high_k": t_hi,
                "delta_t_low_k": t_lo - base_t,
                "delta_t_high_k": t_hi - base_t,
                "span_k": abs(t_hi - t_lo),
                "base_film_dt_k": base_film,
                "film_dt_low_k": f_lo,
                "film_dt_high_k": f_hi,
            }
        )
    results.sort(key=lambda d: float(d["span_k"]), reverse=True)
    return results


def compute_operating_map(
    mat_cal: MaterialParams,
    geom: GeometryParams = GeometryParams(),
    substrate: str = "MoSe2",
    powers_mw: np.ndarray | None = None,
    pulse_widths_us: np.ndarray | None = None,
) -> dict[str, object]:
    """Build 2D (power x pulse-width) operating design map + iso-temperature recovery curve."""
    if powers_mw is None:
        powers_mw = np.linspace(1.0, 20.0, 20)
    if pulse_widths_us is None:
        pulse_widths_us = np.geomspace(10.0, 100000.0, 21)

    t_center = np.zeros((len(pulse_widths_us), len(powers_mw)))
    t_support = np.zeros_like(t_center)
    dt_film = np.zeros_like(t_center)
    cool_half = np.zeros_like(t_center)

    for i, pw in enumerate(pulse_widths_us):
        for j, p in enumerate(powers_mw):
            r = solve_2d_pde(
                substrate, float(p), float(pw), 298.0, True, geom, mat_cal, n_hole=30, n_out=70
            )
            t_center[i, j] = r.t_end_center_k
            t_support[i, j] = r.t_end_support_rim_k
            dt_film[i, j] = r.delta_t_film_k
            cool_half[i, j] = r.cooling_half_time_us

    # Compute exact power P(tau_p) that recovers the 9.2 mW, 10 ms nominal peak center temperature
    ref_10ms = solve_2d_pde(substrate, 9.2, 10000.0, 298.0, True, geom, mat_cal, n_hole=40, n_out=90)
    t_target = ref_10ms.t_end_center_k
    p_iso_nominal = []
    p_iso_low_k_sinx = []
    p_iso_high_k_sinx = []

    # Bracket iso-temperature recovery across SiNx k uncertainty (2.5 vs 10 W/mK) re-anchored at 9.2 mW 10 ms
    m_lo_sinx = replace(mat_cal, k_sinx_300=2.5)
    m_hi_sinx = replace(mat_cal, k_sinx_300=10.0)
    for m_var, target_list in [
        (mat_cal, p_iso_nominal),
        (m_lo_sinx, p_iso_low_k_sinx),
        (m_hi_sinx, p_iso_high_k_sinx),
    ]:
        t_ref_var = solve_2d_pde(substrate, 9.2, 10000.0, 298.0, True, geom, m_var, n_hole=30, n_out=70).t_end_center_k
        for pw in pulse_widths_us:
            def f_err(p_try: float) -> float:
                return solve_2d_pde(
                    substrate, p_try, float(pw), 298.0, True, geom, m_var, n_hole=25, n_out=60
                ).t_end_center_k - t_ref_var
            try:
                p_rec = float(brentq(f_err, 5.0, 30.0, xtol=0.05))
            except ValueError:
                p_rec = float("nan")
            target_list.append(p_rec)

    return {
        "substrate": substrate,
        "target_9p2mW_10ms_t_k": float(t_target),
        "powers_mw": powers_mw.tolist(),
        "pulse_widths_us": pulse_widths_us.tolist(),
        "t_center_k": t_center.tolist(),
        "t_support_rim_k": t_support.tolist(),
        "delta_t_film_k": dt_film.tolist(),
        "cooling_half_time_us": cool_half.tolist(),
        "p_iso_nominal_mw": p_iso_nominal,
        "p_iso_k_sinx_2p5_mw": p_iso_low_k_sinx,
        "p_iso_k_sinx_10_mw": p_iso_high_k_sinx,
    }


def verify_production_solver_checks(
    mat_cal: MaterialParams,
    geom: GeometryParams = GeometryParams(),
) -> dict[str, object]:
    """Comprehensive numerical verification & physics ablations using the PRODUCTION solver."""
    # 1. Production-solver analytical isothermal-rim uniform-flux disk benchmark
    p_uniform = 1.0e-5  # 10 uW
    m_bench = replace(mat_cal, emissivity=0.0)
    res_bench = solve_2d_pde(
        "MoSe2",
        power_mw=0.0,
        pulse_width_us=100.0,
        t0_k=298.0,
        has_precursor=False,
        geom=geom,
        mat=m_bench,
        n_hole=80,
        include_contact_resistance=False,
        constant_k=True,
        uniform_hole_flux_w=p_uniform,
        isothermal_rim=True,
    )
    kh_exact = m_bench.k_mose2_300 * m_bench.h_mose2
    dt_exact_arr = (p_uniform / (4.0 * np.pi * kh_exact)) * (1.0 - (res_bench.r_m / geom.hole_radius_m) ** 2)
    dt_num_arr = res_bench.t_profile_ss_k - 298.0
    analyt_rel_err = float(abs(dt_num_arr[0] - dt_exact_arr[0]) / dt_exact_arr[0])
    analyt_max_abs = float(np.max(np.abs(dt_num_arr - dt_exact_arr)))

    # 2. Spatial mesh convergence (50/110 vs 100/220 vs 200/440)
    r_50 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, n_hole=50, n_out=110)
    r_100 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, n_hole=100, n_out=220)
    r_200 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, n_hole=200, n_out=440)

    # 3. Temporal step convergence (1x vs 2x time refinement)
    r_t2 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, n_hole=50, n_out=110, time_refinement=2)

    # 4. Physics ablations: zero contact resistance & constant k(T)
    r_no_rc = solve_2d_pde(
        "MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, include_contact_resistance=False
    )
    r_const_k = solve_2d_pde(
        "MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, constant_k=True
    )

    # 5. Beam-offset sensitivity (0, 1.0, 2.0 um lateral misalignment)
    offset_rows = []
    for off_um in (0.0, 1.0, 2.0):
        ro = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal, beam_offset_m=off_um * 1e-6)
        offset_rows.append(
            {
                "offset_um": off_um,
                "hole_overlap_fraction": round(hole_beam_overlap_fraction(geom, off_um * 1e-6), 5),
                "t_end_center_k": round(ro.t_end_center_k, 2),
                "delta_t_film_k": round(ro.delta_t_film_k, 2),
            }
        )

    # 6. Calibration-transfer stress test (+/-20% on transferred calibration_factor)
    transfer_rows = []
    for label, mult in [("-20%", 0.80), ("Nominal", 1.00), ("+20%", 1.20)]:
        m_tr = replace(mat_cal, calibration_factor=mat_cal.calibration_factor * mult)
        t_gr = solve_2d_pde("graphene", 9.2, 10000.0, 298.0, True, geom, m_tr, n_hole=35, n_out=80).t_end_center_k
        t_m10 = solve_2d_pde("MoSe2", 9.2, 10000.0, 298.0, True, geom, m_tr, n_hole=35, n_out=80).t_end_center_k
        t_m300 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, m_tr, n_hole=35, n_out=80).t_end_center_k
        transfer_rows.append(
            {
                "perturbation": label,
                "s1_graphene_10ms_k": round(t_gr, 1),
                "s2_mose2_10ms_k": round(t_m10, 1),
                "s2_mose2_300us_k": round(t_m300, 1),
            }
        )

    return {
        "production_analytical_disk": {
            "exact_center_dT_K": float(dt_exact_arr[0]),
            "numeric_center_dT_K": float(dt_num_arr[0]),
            "rel_error_center": analyt_rel_err,
            "max_abs_error_K": analyt_max_abs,
        },
        "mesh_convergence_s2_300us": {
            "t_center_50_110_k": round(r_50.t_end_center_k, 4),
            "t_center_100_220_k": round(r_100.t_end_center_k, 4),
            "t_center_200_440_k": round(r_200.t_end_center_k, 4),
            "delta_50_to_200_k": round(abs(r_50.t_end_center_k - r_200.t_end_center_k), 4),
        },
        "time_convergence_s2_300us": {
            "t_center_1x_k": round(r_50.t_end_center_k, 4),
            "t_center_2x_k": round(r_t2.t_end_center_k, 4),
            "delta_1x_to_2x_k": round(abs(r_50.t_end_center_k - r_t2.t_end_center_k), 4),
        },
        "energy_conservation_s2_300us": {
            "absorbed_nj": round(r_50.energy_absorbed_nj, 4),
            "stored_end_nj": round(r_50.energy_stored_end_nj, 4),
            "dissipated_nj": round(r_50.energy_dissipated_nj, 4),
            "rel_error": r_50.energy_balance_rel_err,
        },
        "ablations_s2_300us": {
            "nominal_t_center_k": round(r_50.t_end_center_k, 2),
            "no_contact_resistance_t_center_k": round(r_no_rc.t_end_center_k, 2),
            "contact_resistance_contribution_k": round(r_50.t_end_center_k - r_no_rc.t_end_center_k, 2),
            "constant_k_t_center_k": round(r_const_k.t_end_center_k, 2),
            "nonlinear_k_contribution_k": round(r_50.t_end_center_k - r_const_k.t_end_center_k, 2),
        },
        "beam_offset_sensitivity_s2_300us": offset_rows,
        "calibration_transfer_stress_test": transfer_rows,
    }


def result_to_summary_dict(res: SimulationResult) -> dict[str, object]:
    """Serialize scalar summary metrics of a SimulationResult for JSON/MLflow."""
    return {
        "case_name": res.case_name,
        "substrate": res.substrate,
        "has_precursor": res.has_precursor,
        "power_mw": res.power_mw,
        "pulse_width_us": res.pulse_width_us,
        "t0_k": res.t0_k,
        "t_end_center_k": round(res.t_end_center_k, 2),
        "t_end_film_edge_k": round(res.t_end_film_edge_k, 2),
        "t_end_support_rim_k": round(res.t_end_support_rim_k, 2),
        "t_end_0d_k": round(res.t_end_0d_k, 2),
        "t_ss_center_k": round(res.t_ss_center_k, 2),
        "delta_t_film_k": round(res.delta_t_film_k, 2),
        "delta_t_contact_k": round(res.delta_t_contact_k, 2),
        "delta_t_center_to_support_k": round(res.delta_t_center_to_support_k, 2),
        "max_radial_gradient_k_per_um": round(res.max_radial_gradient_k_per_um, 2),
        "thermal_strain_scale_pct": round(res.thermal_strain_scale_pct, 4),
        "constrained_stress_scale_gpa": round(res.constrained_stress_scale_gpa, 3),
        "fraction_of_ss": round(res.fraction_of_ss, 4),
        "cooling_half_time_us": round(res.cooling_half_time_us, 2),
        "tau_hole_us": round(res.tau_hole_us, 4),
        "tau_0d_ms": round(res.tau_0d_ms, 4),
        "g_0d_w_per_k": float(f"{res.g_0d_w_per_k:.4e}"),
        "c_0d_j_per_k": float(f"{res.c_0d_j_per_k:.4e}"),
        "p_abs_hole_uw": round(res.p_abs_hole_uw, 3),
        "p_abs_total_uw": round(res.p_abs_total_uw, 3),
        "energy_balance_rel_err": float(f"{res.energy_balance_rel_err:.2e}"),
    }
