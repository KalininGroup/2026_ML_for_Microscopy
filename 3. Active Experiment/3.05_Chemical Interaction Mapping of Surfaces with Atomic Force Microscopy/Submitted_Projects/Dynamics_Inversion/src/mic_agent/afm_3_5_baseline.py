# SPDX-License-Identifier: MIT
"""Clean, MIT-only non-AI biophysical baseline for Challenge 3.5 (3D FM-AFM/STM).

Implements original pure-NumPy/SciPy physics modules for simultaneous 3D
frequency-modulation AFM (FM-AFM) and STM spectroscopy on CoPc/Au(111):

1. First-order Z-settling and complex-envelope / PI-PLL transient dynamics
   (forward ODE and iterative inverse deconvolution).
2. Finite-amplitude force and potential inversion via:
   - Calibrated Sader-Jarvis inversion with Wang et al. (2024) modified Akima
     + far-field power-law blending and analytical tail integration;
   - Regularized Tikhonov finite-amplitude Gauss-Chebyshev FM matrix
     deconvolution;
   plus Sader et al. (2018) / Huber et al. (2020) inflection-point diagnostics.
3. Biophysical apex-vs-bulk separation via spatially smooth pooled far-field
   van der Waals fitting (-C(x,y)/(z + delta)^p, p in {1, 2}) and bare-substrate
   reference subtraction, with optional short-range Morse fitting.
4. Equal-dwell sampling strategies (uniform_4x4, random_16, and deterministic
   2-stage coarse_to_fine_physics) enforcing exact 256 x 50 ms = 12.8 s dwell
   + 1 anchor reset and zero overlap with the 16 interstitial test+guard tiles.
5. Known-potential SyntheticAFMTwin with Morse + localized defects + varying
   bulk vdW + exact Z-lag/PLL ODE + empirical sigma(z) noise for H2 scoring.

No TipVoxel source code or CC-BY-NC HDF5 arrays are included in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import csv
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.interpolate import (
    Akima1DInterpolator,
    LinearNDInterpolator,
    NearestNDInterpolator,
    PchipInterpolator,
    RBFInterpolator,
    RegularGridInterpolator,
)
from scipy.optimize import least_squares

# Physical unit constants
EV_TO_J = 1.602176634e-19
EV_PER_A_TO_N = 1.602176634e-9
N_TO_NN = 1e9
A_TO_M = 1e-10
PM_TO_A = 0.01

# Reference Challenge 3.5 CoPc/Au(111) public calibration & geometry
COPC_K_N_PER_M = 2080.0
COPC_F0_HZ = 28520.0
COPC_AMPLITUDE_PM = 40.0
DEFAULT_Q = 3000.0
DEFAULT_TAU_Z_S = 0.015
DEFAULT_PLL_KP = 8.0
DEFAULT_PLL_KI = 300.0

FULL_XY_BOUNDS_A = (0.0, 19.9)
FULL_Z_BOUNDS_A = (0.0, 30.0)
INTERIOR_XY_BOUNDS_A = (1.0, 18.9)
ANCHOR_XYZ = (9.95, 9.95, 29.0)
DEFAULT_DWELL_S = 0.05
DEFAULT_PAID_STEPS = 256
DEFAULT_EXPECTED_DWELL_S = 12.8
TIME_TOLERANCE_S = 1e-6
H2_NRMSE_GATE = 0.20

MESH_N = 43
INTERSTITIAL_TEST_INDICES = (2.5, 12.5, 22.5, 32.5)
TEST_EXCLUSION_RADIUS_A = 0.10  # 0.05 A tile half-width + 0.05 A guard


# ---------------------------------------------------------------------------
# Grid geometry, split safety, and dwell accounting
# ---------------------------------------------------------------------------

def descending_cubic_z_levels(n_levels: int = 16, z_min: float = 0.1, z_max: float = 29.0) -> tuple[float, ...]:
    """Return 16 descending cubic Z levels dense near contact: z_i = 0.1 + 28.9*(1 - i/15)^3."""
    if n_levels < 2:
        raise ValueError("n_levels must be >= 2")
    span = z_max - z_min
    denom = float(n_levels - 1)
    return tuple(float(z_min + span * (1.0 - i / denom) ** 3) for i in range(n_levels))


def candidate_mesh_43() -> np.ndarray:
    """Return the 43-point 1D coordinate array on [1.0, 18.9] A."""
    return np.linspace(INTERIOR_XY_BOUNDS_A[0], INTERIOR_XY_BOUNDS_A[1], MESH_N, dtype=float)


def interstitial_test_centers() -> np.ndarray:
    """Return the 16 (x, y) centers of the reserved interstitial test tiles."""
    step = (INTERIOR_XY_BOUNDS_A[1] - INTERIOR_XY_BOUNDS_A[0]) / float(MESH_N - 1)
    coords = [INTERIOR_XY_BOUNDS_A[0] + idx * step for idx in INTERSTITIAL_TEST_INDICES]
    return np.array([(x, y) for y in coords for x in coords], dtype=float)


def is_in_test_or_guard(
    x_a: float | np.ndarray,
    y_a: float | np.ndarray,
    exclusion_radius_a: float = TEST_EXCLUSION_RADIUS_A,
) -> np.ndarray | bool:
    """Check whether (x, y) lies inside any of the 16 interstitial test+guard boxes."""
    centers = interstitial_test_centers()
    scalar = np.ndim(x_a) == 0 and np.ndim(y_a) == 0
    xa = np.atleast_1d(np.asarray(x_a, dtype=float))
    ya = np.atleast_1d(np.asarray(y_a, dtype=float))
    dx = np.abs(xa[:, None] - centers[None, :, 0])
    dy = np.abs(ya[:, None] - centers[None, :, 1])
    hit = np.any((dx <= exclusion_radius_a + 1e-12) & (dy <= exclusion_radius_a + 1e-12), axis=1)
    return bool(hit[0]) if scalar else hit


def assert_zero_test_overlap(
    xy_points: Sequence[tuple[float, float]] | np.ndarray,
    exclusion_radius_a: float = TEST_EXCLUSION_RADIUS_A,
) -> float:
    """Raise ValueError if any XY point hits a reserved test+guard tile; return min L-inf dist."""
    pts = np.asarray(xy_points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
        raise ValueError("xy_points must have shape (N, 2) with N >= 1")
    centers = interstitial_test_centers()
    dx = np.abs(pts[:, None, 0] - centers[None, :, 0])
    dy = np.abs(pts[:, None, 1] - centers[None, :, 1])
    linf = np.maximum(dx, dy)
    min_linf = float(np.min(linf))
    if min_linf <= exclusion_radius_a + 1e-12:
        raise ValueError(
            f"Sampling overlap with reserved interstitial test+guard region detected "
            f"(min L-inf distance {min_linf:.6f} A <= {exclusion_radius_a:.6f} A)"
        )
    return min_linf


# ---------------------------------------------------------------------------
# Data structures for dynamics, observations, and inversion outputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeDynamicsParams:
    """Nominal FM-AFM probe and scanner dynamics parameters."""

    f0_hz: float = COPC_F0_HZ
    amplitude_pm: float = COPC_AMPLITUDE_PM
    k_n_per_m: float = COPC_K_N_PER_M
    quality_factor: float = DEFAULT_Q
    tau_z_s: float = DEFAULT_TAU_Z_S
    pll_kp_hz_per_rad: float = DEFAULT_PLL_KP
    pll_ki_hz_per_rad_s: float = DEFAULT_PLL_KI


@dataclass(frozen=True)
class ProbeMeasurement:
    """Public end-of-dwell observation matching TipVoxel MeasurementResult fields."""

    measurement_index: int
    time_s: float
    dwell_s: float
    command_x_a: float
    command_y_a: float
    command_z_a: float
    current_na: float
    frequency_shift_hz: float
    amplitude_pm: float
    phase_error_rad: float


@dataclass
class DeconvolvedColumn:
    """Deconvolved equilibrium Z-profile at a single lateral (x, y) site."""

    x_a: float
    y_a: float
    z_cmd_a: np.ndarray
    z_act_a: np.ndarray
    df_obs_hz: np.ndarray
    df_eq_hz: np.ndarray
    current_na: np.ndarray
    phase_obs_rad: np.ndarray
    phase_pred_rad: np.ndarray
    phase_residual_rms_rad: float


@dataclass
class InversionDiagnostic:
    """Physical stability and inflection-point checks (Sader 2018; Huber 2020; Giessibl 2021)."""

    n_inflection_points: int
    inflection_z_a: list[float]
    max_inflection_sample_gap_a: float
    inflection_undersampled: bool
    max_abs_force_nn: float
    force_bound_5nn_ok: bool
    max_pos_force_gradient_n_per_m: float
    cantilever_stable: bool


@dataclass
class InversionResult:
    """1D force and potential energy reconstruction along Z."""

    z_a: np.ndarray
    df_dense_hz: np.ndarray
    force_ev_per_a: np.ndarray
    force_nn: np.ndarray
    potential_ev: np.ndarray
    diagnostic: InversionDiagnostic
    method: str


@dataclass(frozen=True)
class BulkVdWModel:
    """Spatially smooth long-range bulk vdW potential: U_bulk = -C(x,y)/(z + delta)^p."""

    p: int
    c0: float
    cx: float
    cy: float
    delta_a: float
    xy_center: tuple[float, float] = (9.95, 9.95)
    xy_scale: float = 9.0

    def c_field(self, x_a: np.ndarray | float, y_a: np.ndarray | float) -> np.ndarray:
        tx = (np.asarray(x_a, dtype=float) - self.xy_center[0]) / self.xy_scale
        ty = (np.asarray(y_a, dtype=float) - self.xy_center[1]) / self.xy_scale
        return np.maximum(self.c0 + self.cx * tx + self.cy * ty, 1e-8)

    def potential_ev(
        self,
        x_a: np.ndarray | float,
        y_a: np.ndarray | float,
        z_a: np.ndarray | float,
        z_far_a: float | None = None,
    ) -> np.ndarray:
        c = self.c_field(x_a, y_a)
        z = np.asarray(z_a, dtype=float)
        u = -c / np.power(z + self.delta_a, self.p)
        if z_far_a is not None:
            u = u - (-c / np.power(float(z_far_a) + self.delta_a, self.p))
        return u

    def force_ev_per_a(
        self,
        x_a: np.ndarray | float,
        y_a: np.ndarray | float,
        z_a: np.ndarray | float,
    ) -> np.ndarray:
        """F = -dU/dz = -p * C(x,y) / (z + delta)^(p + 1) in eV/A."""
        c = self.c_field(x_a, y_a)
        z = np.asarray(z_a, dtype=float)
        return -float(self.p) * c / np.power(z + self.delta_a, self.p + 1)

    def df_hz(
        self,
        x_a: np.ndarray | float,
        y_a: np.ndarray | float,
        z_a: np.ndarray | float,
        k_n_per_m: float = COPC_K_N_PER_M,
        f0_hz: float = COPC_F0_HZ,
        amplitude_pm: float = COPC_AMPLITUDE_PM,
        n_quad: int = 32,
    ) -> np.ndarray:
        """Exact finite-amplitude Gauss-Chebyshev frequency shift in Hz."""
        u_q = np.cos((np.arange(n_quad) + 0.5) * np.pi / n_quad)
        amp_a = amplitude_pm * PM_TO_A
        c = self.c_field(x_a, y_a)
        z = np.asarray(z_a, dtype=float)
        zz = np.expand_dims(z, axis=-1) + amp_a * u_q
        c_exp = np.expand_dims(c, axis=-1)
        force_n = (-float(self.p) * c_exp / np.power(zz + self.delta_a, self.p + 1)) * EV_PER_A_TO_N
        return -f0_hz * np.mean(force_n * u_q, axis=-1) / (k_n_per_m * amp_a * A_TO_M)


@dataclass
class MorseApexSummary:
    """Short-range Morse fit parameters for a single XY column."""

    depth_ev: float
    alpha_inv_a: float
    z_eq_a: float
    fit_rmse_ev: float
    min_u_apex_ev: float
    min_f_apex_nn: float


@dataclass
class Reconstruction3D:
    """Complete 3D biophysical reconstruction produced from sampled columns."""

    columns: list[DeconvolvedColumn]
    bulk_model: BulkVdWModel
    z_grid_a: np.ndarray
    col_u_total_ev: np.ndarray  # (n_cols, n_z)
    col_u_apex_ev: np.ndarray   # (n_cols, n_z)
    col_u_bulk_ev: np.ndarray   # (n_cols, n_z)
    col_f_total_ev_a: np.ndarray
    col_f_apex_ev_a: np.ndarray
    col_df_eq_hz: np.ndarray    # (n_cols, n_z)
    col_current_na: np.ndarray  # (n_cols, n_z)
    diagnostics: list[InversionDiagnostic]
    morse_summaries: list[MorseApexSummary]
    spatial_method: str
    inversion_method: str
    bulk_p: int
    k_n_per_m: float
    f0_hz: float
    amplitude_pm: float

    def _xy_coords(self) -> np.ndarray:
        return np.array([(c.x_a, c.y_a) for c in self.columns], dtype=float)

    def _interp_lateral_field(self, values_col_z: np.ndarray, query_xy: np.ndarray) -> np.ndarray:
        """Interpolate (n_cols, n_z) column curves to (n_query, n_z) at query_xy."""
        xy = self._xy_coords()
        qxy = np.asarray(query_xy, dtype=float)
        if qxy.ndim != 2 or qxy.shape[1] != 2:
            raise ValueError("query_xy must have shape (M, 2)")

        if self.spatial_method == "bilinear":
            ux = np.unique(np.round(xy[:, 0], 8))
            uy = np.unique(np.round(xy[:, 1], 8))
            if ux.size * uy.size == len(xy) and ux.size >= 2 and uy.size >= 2:
                grid = np.empty((ux.size, uy.size, values_col_z.shape[1]), dtype=float)
                for idx, (xv, yv) in enumerate(xy):
                    ix = int(np.argmin(np.abs(ux - xv)))
                    iy = int(np.argmin(np.abs(uy - yv)))
                    grid[ix, iy, :] = values_col_z[idx]
                reg = RegularGridInterpolator(
                    (ux, uy), grid, method="linear", bounds_error=False, fill_value=None
                )
                return np.asarray(reg(qxy), dtype=float)

        if self.spatial_method == "linear":
            lin = LinearNDInterpolator(xy, values_col_z)
            out = np.asarray(lin(qxy), dtype=float)
            missing = np.any(~np.isfinite(out), axis=1)
            if np.any(missing):
                nn = NearestNDInterpolator(xy, values_col_z)
                out[missing] = nn(qxy[missing])
            return out

        # Default: thin-plate-spline RBF (smooth, exact on regular and irregular layouts)
        rbf = RBFInterpolator(xy, values_col_z, kernel="thin_plate_spline", smoothing=1e-6)
        return np.asarray(rbf(qxy), dtype=float)

    def predict_potentials(
        self, query_xy: np.ndarray, z_query_a: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Predict (u_total_ev, u_apex_ev, u_bulk_ev) at (M, 2) XY and optional Z grid."""
        qxy = np.asarray(query_xy, dtype=float)
        z_target = self.z_grid_a if z_query_a is None else np.asarray(z_query_a, dtype=float)
        z_far = float(z_target[-1])

        u_apex_grid = self._interp_lateral_field(self.col_u_apex_ev, qxy)
        if z_query_a is not None and (z_target.shape != self.z_grid_a.shape or not np.allclose(z_target, self.z_grid_a)):
            u_apex = np.empty((len(qxy), len(z_target)), dtype=float)
            for i in range(len(qxy)):
                u_apex[i] = np.interp(z_target, self.z_grid_a, u_apex_grid[i])
        else:
            u_apex = u_apex_grid
        # Enforce exact far-zero gauge on apex
        u_apex = u_apex - u_apex[:, -1:]

        u_bulk = self.bulk_model.potential_ev(qxy[:, 0:1], qxy[:, 1:2], z_target[None, :], z_far_a=z_far)
        u_total = u_apex + u_bulk
        return {"u_total_ev": u_total, "u_apex_ev": u_apex, "u_bulk_ev": u_bulk}

    def predict_observables(
        self, query_xy: np.ndarray, z_query_a: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Predict clean equilibrium (df_hz, current_na) at (M, 2) XY and Z grid."""
        qxy = np.asarray(query_xy, dtype=float)
        z_target = self.z_grid_a if z_query_a is None else np.asarray(z_query_a, dtype=float)
        df_grid = self._interp_lateral_field(self.col_df_eq_hz, qxy)
        # Interpolate current in log1p space to preserve non-negativity and exponential decay
        i_scale = 1e-3
        log_i_col = np.log1p(np.maximum(self.col_current_na, 0.0) / i_scale)
        log_i_grid = self._interp_lateral_field(log_i_col, qxy)
        cur_grid = np.maximum(np.expm1(log_i_grid) * i_scale, 0.0)

        if z_query_a is not None and (z_target.shape != self.z_grid_a.shape or not np.allclose(z_target, self.z_grid_a)):
            df_out = np.empty((len(qxy), len(z_target)), dtype=float)
            cur_out = np.empty((len(qxy), len(z_target)), dtype=float)
            for i in range(len(qxy)):
                df_out[i] = np.interp(z_target, self.z_grid_a, df_grid[i])
                cur_out[i] = np.interp(z_target, self.z_grid_a, cur_grid[i])
            return {"df_hz": df_out, "current_na": np.maximum(cur_out, 0.0)}
        return {"df_hz": df_grid, "current_na": cur_grid}


def verify_dwell_ledger(
    observations: Sequence[ProbeMeasurement],
    expected_paid_steps: int = DEFAULT_PAID_STEPS,
    expected_dwell_s: float = DEFAULT_EXPECTED_DWELL_S,
    tol_s: float = TIME_TOLERANCE_S,
) -> dict[str, float | int | bool]:
    """Verify exact acquisition count (1 reset + paid steps) and cumulative dwell."""
    if len(observations) == 0:
        raise ValueError("observations cannot be empty")
    reset_obs = observations[0]
    paid_obs = observations[1:]
    if reset_obs.measurement_index != 0 or abs(reset_obs.dwell_s) > tol_s:
        raise ValueError("First observation must be index 0 reset with dwell_s == 0")
    sum_dwell = float(sum(o.dwell_s for o in paid_obs))
    final_time = float(paid_obs[-1].time_s) if paid_obs else 0.0
    n_paid = len(paid_obs)
    ok = (
        n_paid == expected_paid_steps
        and abs(sum_dwell - expected_dwell_s) <= tol_s
        and abs(final_time - expected_dwell_s) <= tol_s
    )
    return {
        "total_acquisitions": len(observations),
        "paid_steps": n_paid,
        "sim_dwell_s": sum_dwell,
        "final_time_s": final_time,
        "ledger_ok": bool(ok),
    }


# ---------------------------------------------------------------------------
# 1. Probe Dynamics: Forward ODE and Inverse Z-Lag / PLL Deconvolution
# ---------------------------------------------------------------------------

def settle_first_order(z0: float, z_cmd: float, dwell_s: float, tau_z_s: float) -> float:
    """Exact first-order Z-stage settling: z(dt) = z_cmd + (z0 - z_cmd) * exp(-dt/tau_z)."""
    if dwell_s <= 0.0:
        return float(z0)
    if tau_z_s <= 0.0:
        return float(z_cmd)
    return float(z_cmd + (z0 - z_cmd) * math.exp(-dwell_s / tau_z_s))


def predict_stage_z_trajectory(
    z_cmds: Sequence[float] | np.ndarray,
    dwells_s: Sequence[float] | np.ndarray,
    z0: float = ANCHOR_XYZ[2],
    tau_z_s: float = DEFAULT_TAU_Z_S,
) -> np.ndarray:
    """Compute end-of-dwell stage Z positions from commanded Z and dwell sequence."""
    zc = np.asarray(z_cmds, dtype=float)
    dw = np.asarray(dwells_s, dtype=float)
    z_act = np.empty_like(zc, dtype=float)
    cur = float(z0)
    for i in range(len(zc)):
        cur = settle_first_order(cur, float(zc[i]), float(dw[i]), tau_z_s)
        z_act[i] = cur
    return z_act


def simulate_probe_step(
    u: complex,
    b_hz: float,
    z_s0: float,
    z_cmd: float,
    dwell_s: float,
    df_eq_fn: Callable[[np.ndarray | float], np.ndarray | float],
    params: ProbeDynamicsParams = ProbeDynamicsParams(),
    method: str = "exp_midpoint",
    n_sub: int = 40,
) -> tuple[complex, float, float, float, float, float]:
    """Advance cantilever complex envelope u, PI integral state b, and stage z over dwell_s.

    Returns (u_end, b_end, z_end, df_drive_end_hz, amplitude_end_pm, phase_end_rad).
    """
    if dwell_s <= 0.0:
        phi0 = float(math.atan2(u.imag, u.real))
        df_drive = float(b_hz + params.pll_kp_hz_per_rad * phi0)
        return complex(u), float(b_hz), float(z_s0), df_drive, float(params.amplitude_pm * abs(u)), phi0

    gamma = math.pi * params.f0_hz / params.quality_factor
    kp = params.pll_kp_hz_per_rad
    ki = params.pll_ki_hz_per_rad_s
    tau_z = params.tau_z_s
    z_end = settle_first_order(z_s0, z_cmd, dwell_s, tau_z)

    if method == "rk45":
        def rhs(t_loc: float, y: np.ndarray) -> list[float]:
            ur, ui, bv = float(y[0]), float(y[1]), float(y[2])
            zs = z_cmd + (z_s0 - z_cmd) * math.exp(-t_loc / tau_z)
            df_eq = float(np.asarray(df_eq_fn(zs)).item())
            phi = math.atan2(ui, ur)
            om = 2.0 * math.pi * (df_eq - (bv + kp * phi))
            return [-gamma * ur - om * ui + gamma, -gamma * ui + om * ur, ki * phi]

        sol = solve_ivp(
            rhs,
            (0.0, dwell_s),
            [float(u.real), float(u.imag), float(b_hz)],
            method="RK45",
            rtol=1e-7,
            atol=1e-9,
        )
        ur_e, ui_e, b_e = float(sol.y[0, -1]), float(sol.y[1, -1]), float(sol.y[2, -1])
        u_end = complex(ur_e, ui_e)
        phi_e = float(math.atan2(ui_e, ur_e))
        df_drive = float(b_e + kp * phi_e)
        return u_end, b_e, z_end, df_drive, float(params.amplitude_pm * abs(u_end)), phi_e

    # Fast unconditionally stable exponential-midpoint integrator
    n_steps = max(int(n_sub), int(math.ceil(dwell_s / 0.00125)))
    dt = dwell_s / n_steps
    t_mid = (np.arange(n_steps, dtype=float) + 0.5) * dt
    zs_mid = z_cmd + (z_s0 - z_cmd) * np.exp(-t_mid / tau_z)
    df_mid = np.asarray(df_eq_fn(zs_mid), dtype=float)

    uc = complex(u)
    bv = float(b_hz)
    two_pi = 2.0 * math.pi
    half_dt = 0.5 * dt

    for j in range(n_steps):
        df_j = float(df_mid[j])
        phi0 = math.atan2(uc.imag, uc.real)
        om0 = two_pi * (df_j - (bv + kp * phi0))
        a0 = complex(-gamma, om0)
        e0 = complex(math.exp(a0.real * half_dt) * math.cos(a0.imag * half_dt),
                     math.exp(a0.real * half_dt) * math.sin(a0.imag * half_dt))
        u_half = e0 * uc + gamma * (e0 - 1.0) / a0
        b_half = bv + half_dt * ki * phi0

        phi_h = math.atan2(u_half.imag, u_half.real)
        om_h = two_pi * (df_j - (b_half + kp * phi_h))
        ah = complex(-gamma, om_h)
        eh = complex(math.exp(ah.real * dt) * math.cos(ah.imag * dt),
                     math.exp(ah.real * dt) * math.sin(ah.imag * dt))
        uc = eh * uc + gamma * (eh - 1.0) / ah
        bv = bv + dt * ki * phi_h

    phi_e = float(math.atan2(uc.imag, uc.real))
    df_drive = float(bv + kp * phi_e)
    return uc, bv, z_end, df_drive, float(params.amplitude_pm * abs(uc)), phi_e


def deconvolve_column_dynamics(
    col_obs: Sequence[ProbeMeasurement],
    u_init: complex,
    b_init: float,
    z_init: float,
    params: ProbeDynamicsParams = ProbeDynamicsParams(),
    n_iter: int = 10,
    damping: float = 0.75,
    correct_dynamics: bool = True,
) -> tuple[DeconvolvedColumn, complex, float, float]:
    """Recover equilibrium df(z_act) and actual Z positions for one constant-XY column."""
    if len(col_obs) < 2:
        raise ValueError("Column must have at least 2 observations")
    x_a = float(col_obs[0].command_x_a)
    y_a = float(col_obs[0].command_y_a)
    z_cmd = np.array([o.command_z_a for o in col_obs], dtype=float)
    dwells = np.array([o.dwell_s for o in col_obs], dtype=float)
    df_obs = np.array([o.frequency_shift_hz for o in col_obs], dtype=float)
    cur_obs = np.array([o.current_na for o in col_obs], dtype=float)
    phi_obs = np.array([o.phase_error_rad for o in col_obs], dtype=float)

    if not correct_dynamics:
        col = DeconvolvedColumn(
            x_a=x_a,
            y_a=y_a,
            z_cmd_a=z_cmd,
            z_act_a=z_cmd.copy(),
            df_obs_hz=df_obs,
            df_eq_hz=df_obs.copy(),
            current_na=cur_obs,
            phase_obs_rad=phi_obs,
            phase_pred_rad=np.zeros_like(phi_obs),
            phase_residual_rms_rad=float(np.sqrt(np.mean(phi_obs**2))),
        )
        return col, 1.0 + 0j, float(df_obs[-1]), float(z_cmd[-1])

    z_act = predict_stage_z_trajectory(z_cmd, dwells, z0=z_init, tau_z_s=params.tau_z_s)
    order = np.argsort(z_act)
    # Guard against strictly identical Z coordinates (e.g. hold commands)
    z_sorted_base = z_act[order].copy()
    for k_idx in range(1, len(z_sorted_base)):
        if z_sorted_base[k_idx] <= z_sorted_base[k_idx - 1]:
            z_sorted_base[k_idx] = z_sorted_base[k_idx - 1] + 1e-7

    est_eq = df_obs.copy()
    u_end, b_end, z_end = u_init, b_init, z_init
    phi_pred = np.zeros_like(phi_obs)

    for _ in range(max(1, n_iter)):
        interp = PchipInterpolator(z_sorted_base, est_eq[order], extrapolate=True)
        sim_df = np.empty_like(df_obs)
        uu, bb, zz = u_init, b_init, z_init
        for i in range(len(col_obs)):
            uu, bb, zz, dd, _, pp = simulate_probe_step(
                uu, bb, zz, float(z_cmd[i]), float(dwells[i]), interp, params, method="exp_midpoint", n_sub=25
            )
            sim_df[i] = dd
            phi_pred[i] = pp
        u_end, b_end, z_end = uu, bb, zz
        resid = df_obs - sim_df
        est_eq = est_eq + damping * resid
        if float(np.max(np.abs(resid))) < 5e-4:
            break

    phase_res_rms = float(np.sqrt(np.mean((phi_obs - phi_pred) ** 2)))
    col = DeconvolvedColumn(
        x_a=x_a,
        y_a=y_a,
        z_cmd_a=z_cmd,
        z_act_a=z_act,
        df_obs_hz=df_obs,
        df_eq_hz=est_eq,
        current_na=cur_obs,
        phase_obs_rad=phi_obs,
        phase_pred_rad=phi_pred,
        phase_residual_rms_rad=phase_res_rms,
    )
    return col, u_end, b_end, z_end


def group_observations_into_columns(observations: Sequence[ProbeMeasurement]) -> list[list[ProbeMeasurement]]:
    """Group paid observations (index >= 1) into contiguous constant-(x, y) columns."""
    paid = list(observations[1:])
    if not paid:
        return []
    groups: list[list[ProbeMeasurement]] = [[paid[0]]]
    for obs in paid[1:]:
        prev = groups[-1][-1]
        if abs(obs.command_x_a - prev.command_x_a) <= 1e-9 and abs(obs.command_y_a - prev.command_y_a) <= 1e-9:
            groups[-1].append(obs)
        else:
            groups.append([obs])
    return groups


def deconvolve_sequence_dynamics(
    observations: Sequence[ProbeMeasurement],
    params: ProbeDynamicsParams = ProbeDynamicsParams(),
    n_iter: int = 10,
    damping: float = 0.75,
    correct_dynamics: bool = True,
) -> list[DeconvolvedColumn]:
    """Sequentially deconvolve Z-settling and PLL lag across an entire measurement trace."""
    if len(observations) < 2:
        raise ValueError("Need reset observation plus at least one measurement")
    reset = observations[0]
    u = 1.0 + 0j
    b = float(reset.frequency_shift_hz)
    z_s = float(reset.command_z_a)
    columns: list[DeconvolvedColumn] = []
    for grp in group_observations_into_columns(observations):
        col, u, b, z_s = deconvolve_column_dynamics(
            grp, u, b, z_s, params=params, n_iter=n_iter, damping=damping, correct_dynamics=correct_dynamics
        )
        columns.append(col)
    return columns


# ---------------------------------------------------------------------------
# 2. Forward FM-AFM, Wang et al. (2024) Blending, Sader-Jarvis & Tikhonov
# ---------------------------------------------------------------------------

def forward_df_from_force(
    z_center_a: np.ndarray,
    force_ev_per_a_fn: Callable[[np.ndarray], np.ndarray],
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    n_quad: int = 32,
) -> np.ndarray:
    """Exact finite-amplitude frequency shift from a force law F(z) in eV/A."""
    zc = np.asarray(z_center_a, dtype=float)
    amp_a = amplitude_pm * PM_TO_A
    u_q = np.cos((np.arange(n_quad) + 0.5) * np.pi / n_quad)
    z_eval = zc[:, None] + amp_a * u_q[None, :]
    f_n = np.asarray(force_ev_per_a_fn(z_eval), dtype=float) * EV_PER_A_TO_N
    return -f0_hz * np.mean(f_n * u_q[None, :], axis=1) / (k_n_per_m * amp_a * A_TO_M)


def fit_far_field_powerlaw(
    z_a: np.ndarray,
    df_hz: np.ndarray,
    z_fit_min: float = 8.0,
) -> tuple[Callable[[np.ndarray], np.ndarray], tuple[float, float, float]]:
    """Fit far-field attractive power law df(z) = -a / (z + delta)^q for z >= z_fit_min."""
    z = np.asarray(z_a, dtype=float)
    df = np.asarray(df_hz, dtype=float)
    mask = z >= z_fit_min
    if int(np.sum(mask)) < 3:
        idx = np.argsort(z)[-min(4, len(z)):]
        zf, dff = z[idx], df[idx]
    else:
        zf, dff = z[mask], df[mask]

    if float(np.median(dff)) >= -1e-6:
        return (lambda s: np.zeros_like(np.asarray(s, dtype=float))), (0.0, 4.0, 3.0)

    weights = 1.0 / (np.abs(dff) + 0.05)

    def resid(theta: np.ndarray) -> np.ndarray:
        a, delta, q = theta
        pred = -a / np.power(zf + delta, q)
        return weights * (pred - dff)

    a0 = float(max(1e-3, -np.mean(dff) * (float(np.mean(zf)) + 4.0) ** 3))
    res = least_squares(
        resid,
        x0=np.array([a0, 4.0, 3.0], dtype=float),
        bounds=([0.0, 0.5, 2.0], [1e6, 20.0, 5.0]),
        loss="soft_l1",
        f_scale=0.1,
        max_nfev=300,
    )
    a_fit, d_fit, q_fit = (float(res.x[0]), float(res.x[1]), float(res.x[2]))

    def eval_fn(s: np.ndarray | float) -> np.ndarray:
        sa = np.asarray(s, dtype=float)
        return -a_fit / np.power(np.maximum(sa + d_fit, 1e-4), q_fit)

    return eval_fn, (a_fit, d_fit, q_fit)


def blend_akima_powerlaw(
    z_a: np.ndarray,
    df_hz: np.ndarray,
    z_dense_a: np.ndarray,
    far_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    z_blend_lo: float = 3.0,
    z_blend_hi: float = 9.0,
) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]:
    """Wang et al. (2024) modified Akima (makima) + far-field power-law linear blend."""
    z = np.asarray(z_a, dtype=float)
    df = np.asarray(df_hz, dtype=float)
    order = np.argsort(z)
    zs, dfs = z[order], df[order]
    # Ensure strictly increasing knots for Akima
    keep = np.concatenate([[True], np.diff(zs) > 1e-9])
    zs, dfs = zs[keep], dfs[keep]

    if far_fn is None:
        far_fn, _ = fit_far_field_powerlaw(zs, dfs, z_fit_min=max(8.0, z_blend_lo))

    makima = Akima1DInterpolator(zs, dfs, method="makima", extrapolate=True)
    zd = np.asarray(z_dense_a, dtype=float)
    s_vals = np.asarray(makima(zd), dtype=float)
    l_vals = np.asarray(far_fn(zd), dtype=float)

    if z_blend_hi <= z_blend_lo:
        w = (zd >= z_blend_hi).astype(float)
    else:
        w = np.clip((zd - z_blend_lo) / (z_blend_hi - z_blend_lo), 0.0, 1.0)
    blended = (1.0 - w) * s_vals + w * l_vals
    return blended, far_fn


def inflection_point_diagnostic(
    z_dense_a: np.ndarray,
    df_dense_hz: np.ndarray,
    z_sampled_a: np.ndarray,
    force_ev_per_a: np.ndarray,
    k_n_per_m: float = COPC_K_N_PER_M,
) -> InversionDiagnostic:
    """Check Sader (2018) / Huber (2020) inflection-point coverage and Giessibl force bounds."""
    zd = np.asarray(z_dense_a, dtype=float)
    df = np.asarray(df_dense_hz, dtype=float)
    z_samp = np.sort(np.asarray(z_sampled_a, dtype=float))
    # Only check interior near-range where short-range inflections live (z <= 8 A)
    near = zd <= 8.0
    z_n = zd[near]
    d2 = np.gradient(np.gradient(df[near], z_n), z_n)
    # Suppress numerical sign flips where |d2| is tiny
    scale = float(np.max(np.abs(d2))) if len(d2) else 0.0
    infl_z: list[float] = []
    max_gap = 0.0
    if scale > 1e-4:
        for i in range(1, len(d2) - 1):
            if (d2[i - 1] * d2[i] < 0.0) and max(abs(d2[i - 1]), abs(d2[i])) > 0.02 * scale:
                zc = 0.5 * (z_n[i - 1] + z_n[i])
                infl_z.append(float(zc))
                hi = int(np.searchsorted(z_samp, zc))
                if 0 < hi < len(z_samp):
                    max_gap = max(max_gap, float(z_samp[hi] - z_samp[hi - 1]))
    force_nn = np.asarray(force_ev_per_a, dtype=float) * EV_PER_A_TO_N * N_TO_NN
    max_abs_f_nn = float(np.max(np.abs(force_nn))) if len(force_nn) else 0.0
    # Giessibl stability criterion: V''(z) = k + U''(z) = k - dF/dz > 0  <=>  max(+dF/dz) < k
    # (F = -dU/dz with z increasing away from sample; attractive gradient +dF/dz > 0 causes snap-in)
    df_dz_n_per_m = np.gradient(force_ev_per_a * EV_PER_A_TO_N, zd * A_TO_M)
    max_pos_grad = float(np.max(df_dz_n_per_m)) if len(df_dz_n_per_m) else 0.0
    return InversionDiagnostic(
        n_inflection_points=len(infl_z),
        inflection_z_a=infl_z,
        max_inflection_sample_gap_a=max_gap,
        inflection_undersampled=bool(max_gap > 1.5),
        max_abs_force_nn=max_abs_f_nn,
        force_bound_5nn_ok=bool(max_abs_f_nn <= 5.0),
        max_pos_force_gradient_n_per_m=max_pos_grad,
        cantilever_stable=bool(max_pos_grad < k_n_per_m),
    )


def invert_sader_jarvis(
    z_a: np.ndarray,
    df_hz: np.ndarray,
    *,
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    z_out_a: np.ndarray | None = None,
    far_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    z_blend_lo: float = 3.0,
    z_blend_hi: float = 9.0,
    z_convention: str = "mean",
    tail_max_a: float = 400.0,
) -> InversionResult:
    """Calibrated Sader-Jarvis (2004) finite-amplitude inversion with Wang (2024) blending.

    Uses exact piecewise-linear quadrature for the 1/sqrt(s - D) singular kernel
    and integrates U(z) = int_z^{z_far} F(s) ds in far-zero gauge.
    When z_convention == 'mean', accounts for the exact D = z_c - A closest-approach
    offset so reconstructed F(z) and U(z) align with mean-oscillation coordinates.
    """
    if z_convention not in ("mean", "closest"):
        raise ValueError("z_convention must be 'mean' or 'closest'")
    amp_a = amplitude_pm * PM_TO_A
    amp_m = amp_a * A_TO_M

    if z_out_a is None:
        z_out = np.linspace(0.1, 29.0, 290, dtype=float)
    else:
        z_out = np.asarray(z_out_a, dtype=float)

    # Fine 0.02 A (2 pm) internal grid covering [z_min, z_max + A] + log far tail
    z_min_grid = float(min(np.min(z_out), np.min(z_a)))
    z_max_grid = float(max(np.max(z_out) + amp_a, np.max(z_a)))
    n_fine = int(round((z_max_grid - z_min_grid) / 0.02)) + 1
    z_fine = np.linspace(z_min_grid, z_max_grid, max(n_fine, 200), dtype=float)
    df_fine, resolved_far = blend_akima_powerlaw(
        z_a, df_hz, z_fine, far_fn=far_fn, z_blend_lo=z_blend_lo, z_blend_hi=z_blend_hi
    )

    # Append logarithmic far-field tail to eliminate truncation boundary artifacts
    z_tail = np.geomspace(z_max_grid + 0.05, max(tail_max_a, z_max_grid + 50.0), 120)
    df_tail = np.asarray(resolved_far(z_tail), dtype=float)
    z_ext = np.concatenate([z_fine, z_tail])
    df_ext = np.concatenate([df_fine, df_tail])
    om_ext = df_ext / f0_hz

    z_m = z_ext * A_TO_M
    d_om_dz = np.gradient(om_ext, z_m)
    c_mid = math.sqrt(amp_m) / (8.0 * math.sqrt(math.pi))
    c_large = (amp_m ** 1.5) / math.sqrt(2.0)
    g_ext = c_mid * om_ext - c_large * d_om_dz

    # Sader-Jarvis force F(D) at D = z_fine - A (if mean) or D = z_fine (if closest)
    n_f = len(z_fine)
    f_sj_n = np.empty(n_f, dtype=float)
    for i in range(n_f):
        t = z_m[i:] - z_m[i]
        om = om_ext[i:]
        g = g_ext[i:]
        i_small = float(np.trapezoid(om, t))
        t0, t1 = t[:-1], t[1:]
        g0, g1 = g[:-1], g[1:]
        dt = t1 - t0
        slope = (g1 - g0) / dt
        inter = g0 - slope * t0
        st0 = np.sqrt(t0)
        st1 = np.sqrt(t1)
        i_sing = float(np.sum(2.0 * inter * (st1 - st0) + (2.0 / 3.0) * slope * (t1 * st1 - t0 * st0)))
        f_sj_n[i] = 2.0 * k_n_per_m * (i_small + i_sing)

    f_sj_ev_a = f_sj_n / EV_PER_A_TO_N
    z_force_coord = (z_fine - amp_a) if z_convention == "mean" else z_fine
    f_out_ev_a = np.interp(z_out, z_force_coord, f_sj_ev_a)

    # Integrate U(z) = int_z^{z_far} F(s) ds in far-zero gauge
    u_out_ev = np.zeros_like(z_out)
    u_out_ev[:-1] = -cumulative_trapezoid(f_out_ev_a[::-1], z_out[::-1])[::-1]

    df_out = np.interp(z_out, z_fine, df_fine)
    diag = inflection_point_diagnostic(z_out, df_out, z_a, f_out_ev_a, k_n_per_m=k_n_per_m)
    return InversionResult(
        z_a=z_out,
        df_dense_hz=df_out,
        force_ev_per_a=f_out_ev_a,
        force_nn=f_out_ev_a * EV_PER_A_TO_N * N_TO_NN,
        potential_ev=u_out_ev,
        diagnostic=diag,
        method="sader_jarvis",
    )


def build_fm_matrix(
    z_obs_a: np.ndarray,
    z_nodes_a: np.ndarray,
    *,
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    n_quad: int = 32,
) -> np.ndarray:
    """Build exact finite-amplitude Gauss-Chebyshev linear operator M: df_obs = M @ F_nodes."""
    z_obs = np.asarray(z_obs_a, dtype=float)
    z_nodes = np.asarray(z_nodes_a, dtype=float)
    amp_a = amplitude_pm * PM_TO_A
    u_q = np.cos((np.arange(n_quad) + 0.5) * np.pi / n_quad)
    w_q = u_q / float(n_quad)
    coef = -f0_hz * EV_PER_A_TO_N / (k_n_per_m * amp_a * A_TO_M)

    z_eval = z_obs[:, None] + amp_a * u_q[None, :]
    n_obs, n_nodes = len(z_obs), len(z_nodes)
    idx_hi = np.clip(np.searchsorted(z_nodes, z_eval), 1, n_nodes - 1)
    idx_lo = idx_hi - 1
    denom = z_nodes[idx_hi] - z_nodes[idx_lo]
    t_lin = np.clip((z_eval - z_nodes[idx_lo]) / denom, 0.0, 1.0)

    m_mat = np.zeros((n_obs, n_nodes), dtype=float)
    for i in range(n_obs):
        np.add.at(m_mat[i], idx_lo[i], coef * w_q * (1.0 - t_lin[i]))
        np.add.at(m_mat[i], idx_hi[i], coef * w_q * t_lin[i])
    return m_mat


def invert_tikhonov_matrix(
    z_a: np.ndarray,
    df_hz: np.ndarray,
    *,
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    z_out_a: np.ndarray | None = None,
    lam: float = 1e-2,
    far_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    far_force_tail_a: float | None = None,
    z_blend_lo: float = 3.0,
    z_blend_hi: float = 9.0,
) -> InversionResult:
    """Regularized Tikhonov finite-amplitude FM matrix deconvolution for F(z) and U(z)."""
    amp_a = amplitude_pm * PM_TO_A
    if z_out_a is None:
        z_out = np.linspace(0.1, 29.0, 290, dtype=float)
    else:
        z_out = np.asarray(z_out_a, dtype=float)

    # Dense blended df curve on 0.1 A mesh (or matching z_out) for stable conditioning
    z_obs_min = float(np.min(z_out))
    z_obs_max = float(np.max(z_out))
    z_obs = np.linspace(z_obs_min, z_obs_max, 290, dtype=float)
    df_obs, resolved_far = blend_akima_powerlaw(
        z_a, df_hz, z_obs, far_fn=far_fn, z_blend_lo=z_blend_lo, z_blend_hi=z_blend_hi
    )

    # Node mesh with +-A overhang so Gauss-Chebyshev endpoints stay inside support
    dz_node = 0.1
    z_node_lo = z_obs_min - amp_a - dz_node
    z_node_hi = z_obs_max + amp_a + dz_node
    n_nodes = int(round((z_node_hi - z_node_lo) / dz_node)) + 1
    z_nodes = np.linspace(z_node_lo, z_node_hi, n_nodes, dtype=float)

    m_mat = build_fm_matrix(
        z_obs, z_nodes, k_n_per_m=k_n_per_m, f0_hz=f0_hz, amplitude_pm=amplitude_pm
    )
    d2 = np.diff(np.eye(n_nodes, dtype=float), n=2, axis=0)

    # Estimate far boundary force anchor from power-law tail: F(z_max) = 2k/f0 * int_{z_max}^inf df(s) ds
    if far_force_tail_a is None:
        z_tail = np.geomspace(z_node_hi, z_node_hi + 400.0, 120)
        df_tail = np.asarray(resolved_far(z_tail), dtype=float)
        f_far_n = 2.0 * k_n_per_m * float(np.trapezoid(df_tail / f0_hz, z_tail * A_TO_M))
        f_far_ev_a = f_far_n / EV_PER_A_TO_N
    else:
        f_far_ev_a = float(far_force_tail_a)

    b_far = np.zeros((1, n_nodes), dtype=float)
    b_far[0, -1] = 1.0

    # Scale dimensionless lambda relative to operator norms: ||lam_scaled * D2||_2 == lam * ||M||_2
    op_norm = float(np.linalg.norm(m_mat, ord=2))
    d2_norm = float(np.linalg.norm(d2, ord=2))
    lam_scaled = float(lam) * (op_norm / max(d2_norm, 1e-12))
    w_far = (10.0 * op_norm) ** 2  # Strong far-boundary anchor fixes the nullspace constant of F' -> df

    lhs = m_mat.T @ m_mat + (lam_scaled ** 2) * (d2.T @ d2) + w_far * (b_far.T @ b_far)
    rhs = m_mat.T @ df_obs + w_far * (b_far.T @ np.array([f_far_ev_a], dtype=float))
    f_nodes = np.linalg.solve(lhs, rhs)

    f_out_ev_a = np.interp(z_out, z_nodes, f_nodes)
    u_out_ev = np.zeros_like(z_out)
    u_out_ev[:-1] = -cumulative_trapezoid(f_out_ev_a[::-1], z_out[::-1])[::-1]

    df_out = np.interp(z_out, z_obs, df_obs)
    diag = inflection_point_diagnostic(z_out, df_out, z_a, f_out_ev_a, k_n_per_m=k_n_per_m)
    return InversionResult(
        z_a=z_out,
        df_dense_hz=df_out,
        force_ev_per_a=f_out_ev_a,
        force_nn=f_out_ev_a * EV_PER_A_TO_N * N_TO_NN,
        potential_ev=u_out_ev,
        diagnostic=diag,
        method=f"tikhonov_lam_{lam:g}",
    )


# ---------------------------------------------------------------------------
# 3. Biophysical Apex vs Bulk Separation & 3D Reconstruction
# ---------------------------------------------------------------------------

def fit_pooled_bulk_vdw(
    columns: Sequence[DeconvolvedColumn],
    *,
    p: int = 1,
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    z_fit_min: float = 8.0,
    sigma_df_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> BulkVdWModel:
    """Fit spatially smooth bulk potential U_bulk(x,y,z) = -C(x,y)/(z + delta)^p on far Z."""
    if p not in (1, 2):
        raise ValueError("Bulk exponent p must be 1 or 2")
    xs, ys, zs, dfs = [], [], [], []
    for col in columns:
        mask = col.z_act_a >= z_fit_min
        if int(np.sum(mask)) < 2:
            idx = np.argsort(col.z_act_a)[-3:]
            mask = np.zeros(len(col.z_act_a), dtype=bool)
            mask[idx] = True
        n_m = int(np.sum(mask))
        xs.append(np.full(n_m, col.x_a, dtype=float))
        ys.append(np.full(n_m, col.y_a, dtype=float))
        zs.append(col.z_act_a[mask])
        dfs.append(col.df_eq_hz[mask])

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    z_all = np.concatenate(zs)
    df_all = np.concatenate(dfs)
    if sigma_df_fn is not None:
        w = 1.0 / np.maximum(np.asarray(sigma_df_fn(z_all), dtype=float), 1e-3)
    else:
        w = np.ones_like(df_all)

    # Analytic initial guess from median far point
    z_med = float(np.median(z_all))
    df_med = float(min(-1e-4, np.median(df_all)))
    d_init = 4.5 if p == 1 else 6.0
    factor = (f0_hz / (2.0 * k_n_per_m)) * (EV_PER_A_TO_N / A_TO_M) * float(p * (p + 1))
    c0_init = float(np.clip(-df_med * ((z_med + d_init) ** (p + 2)) / factor, 0.05, 500.0))

    def resid(theta: np.ndarray) -> np.ndarray:
        c0, cx, cy, delta = theta
        model = BulkVdWModel(p=p, c0=float(c0), cx=float(cx), cy=float(cy), delta_a=float(delta))
        pred = model.df_hz(x_all, y_all, z_all, k_n_per_m=k_n_per_m, f0_hz=f0_hz, amplitude_pm=amplitude_pm)
        # Mild prior preventing runaway planar tilt outside sampled support
        reg = np.array([0.05 * cx / max(c0, 0.1), 0.05 * cy / max(c0, 0.1)], dtype=float)
        return np.concatenate([w * (pred - df_all), reg])

    c_hi = 1e4 if p == 2 else 5e2
    res = least_squares(
        resid,
        x0=np.array([c0_init, 0.0, 0.0, d_init], dtype=float),
        bounds=([1e-4, -c_hi, -c_hi, 0.5], [c_hi, c_hi, c_hi, 25.0]),
        loss="soft_l1",
        f_scale=1.5,
        max_nfev=300,
    )
    c0, cx, cy, delta = (float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]))
    # Ensure C(x, y) remains strictly positive across interior
    max_tilt = abs(cx) + abs(cy)
    if max_tilt >= 0.85 * c0 and max_tilt > 0:
        scale = 0.85 * c0 / max_tilt
        cx *= scale
        cy *= scale
    return BulkVdWModel(p=p, c0=c0, cx=cx, cy=cy, delta_a=delta)


def fit_morse_apex_params(z_a: np.ndarray, u_apex_ev: np.ndarray, z_fit_max: float = 6.0) -> MorseApexSummary:
    """Fit short-range Morse curve D*(exp(-2*a*(z-z0)) - 2*exp(-a*(z-z0))) to apex U(z)."""
    z = np.asarray(z_a, dtype=float)
    u = np.asarray(u_apex_ev, dtype=float)
    f_est = -np.gradient(u, z)
    min_u = float(np.min(u))
    min_f_nn = float(np.min(f_est) * EV_PER_A_TO_N * N_TO_NN)

    mask = z <= z_fit_max
    zm, um = z[mask], u[mask]
    idx_min = int(np.argmin(um))
    d0 = float(np.clip(-um[idx_min], 1e-4, 2.0))
    z0_init = float(np.clip(zm[idx_min], 0.0, 4.0))

    def resid(theta: np.ndarray) -> np.ndarray:
        depth, alpha, z_eq = theta
        m = np.exp(-alpha * (zm - z_eq))
        pred = depth * (m**2 - 2.0 * m)
        return pred - um

    res = least_squares(
        resid,
        x0=np.array([d0, 0.65, z0_init], dtype=float),
        bounds=([0.0, 0.15, -1.0], [5.0, 3.0, 5.0]),
        loss="soft_l1",
        f_scale=0.02,
        max_nfev=200,
    )
    depth, alpha, z_eq = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
    rmse = float(np.sqrt(np.mean(res.fun**2)))
    return MorseApexSummary(
        depth_ev=depth,
        alpha_inv_a=alpha,
        z_eq_a=z_eq,
        fit_rmse_ev=rmse,
        min_u_apex_ev=min_u,
        min_f_apex_nn=min_f_nn,
    )


def reconstruct_3d_potentials(
    columns: Sequence[DeconvolvedColumn],
    *,
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    z_eval_a: np.ndarray | None = None,
    inversion_method: str = "tikhonov",
    bulk_p: int = 1,
    tik_lam: float = 1e-2,
    spatial_method: str = "tps_rbf",
    z_fit_min: float = 8.0,
    z_blend_lo: float = 3.0,
    z_blend_hi: float = 9.0,
    subtract_bulk_before_inversion: bool = True,
    sigma_df_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Reconstruction3D:
    """Full biophysical pipeline: pooled vdW bulk fit -> force/U inversion -> 3D spatial model."""
    if inversion_method not in ("sader_jarvis", "tikhonov"):
        raise ValueError("inversion_method must be 'sader_jarvis' or 'tikhonov'")
    z_grid = np.linspace(0.1, 29.0, 151, dtype=float) if z_eval_a is None else np.asarray(z_eval_a, dtype=float)
    z_far = float(z_grid[-1])

    bulk_model = fit_pooled_bulk_vdw(
        columns,
        p=bulk_p,
        k_n_per_m=k_n_per_m,
        f0_hz=f0_hz,
        amplitude_pm=amplitude_pm,
        z_fit_min=z_fit_min,
        sigma_df_fn=sigma_df_fn,
    )

    n_cols = len(columns)
    n_z = len(z_grid)
    col_u_total = np.empty((n_cols, n_z), dtype=float)
    col_u_apex = np.empty((n_cols, n_z), dtype=float)
    col_u_bulk = np.empty((n_cols, n_z), dtype=float)
    col_f_total = np.empty((n_cols, n_z), dtype=float)
    col_f_apex = np.empty((n_cols, n_z), dtype=float)
    col_df_eq = np.empty((n_cols, n_z), dtype=float)
    col_cur = np.empty((n_cols, n_z), dtype=float)
    diags: list[InversionDiagnostic] = []
    morse_list: list[MorseApexSummary] = []

    zero_far = lambda s: np.zeros_like(np.asarray(s, dtype=float))

    for i, col in enumerate(columns):
        df_bulk_at_act = bulk_model.df_hz(
            col.x_a, col.y_a, col.z_act_a, k_n_per_m=k_n_per_m, f0_hz=f0_hz, amplitude_pm=amplitude_pm
        )
        df_bulk_grid = bulk_model.df_hz(
            col.x_a, col.y_a, z_grid, k_n_per_m=k_n_per_m, f0_hz=f0_hz, amplitude_pm=amplitude_pm
        )
        u_bulk_grid = bulk_model.potential_ev(col.x_a, col.y_a, z_grid, z_far_a=z_far)
        f_bulk_grid = bulk_model.force_ev_per_a(col.x_a, col.y_a, z_grid)

        if subtract_bulk_before_inversion:
            # Invert short-range residual df_sr = df_eq - df_bulk with smooth taper to zero in far field
            df_sr = col.df_eq_hz - df_bulk_at_act
            sr_lo = max(4.5, z_blend_lo)
            sr_hi = max(sr_lo + 3.0, z_blend_hi)
            if inversion_method == "sader_jarvis":
                inv = invert_sader_jarvis(
                    col.z_act_a,
                    df_sr,
                    k_n_per_m=k_n_per_m,
                    f0_hz=f0_hz,
                    amplitude_pm=amplitude_pm,
                    z_out_a=z_grid,
                    far_fn=zero_far,
                    z_blend_lo=sr_lo,
                    z_blend_hi=sr_hi,
                    z_convention="mean",
                )
            else:
                inv = invert_tikhonov_matrix(
                    col.z_act_a,
                    df_sr,
                    k_n_per_m=k_n_per_m,
                    f0_hz=f0_hz,
                    amplitude_pm=amplitude_pm,
                    z_out_a=z_grid,
                    lam=tik_lam,
                    far_fn=zero_far,
                    far_force_tail_a=0.0,
                    z_blend_lo=sr_lo,
                    z_blend_hi=sr_hi,
                )
            u_apex = inv.potential_ev - inv.potential_ev[-1]
            f_apex = inv.force_ev_per_a
            u_total = u_apex + u_bulk_grid
            f_total = f_apex + f_bulk_grid
            df_eq_dense = inv.df_dense_hz + df_bulk_grid
            diag = inflection_point_diagnostic(z_grid, df_eq_dense, col.z_act_a, f_total, k_n_per_m=k_n_per_m)
        else:
            # Direct full-curve inversion using pooled bulk tail for far-field power law
            bulk_tail_fn = lambda s, x=col.x_a, y=col.y_a: bulk_model.df_hz(
                x, y, s, k_n_per_m=k_n_per_m, f0_hz=f0_hz, amplitude_pm=amplitude_pm
            )
            if inversion_method == "sader_jarvis":
                inv = invert_sader_jarvis(
                    col.z_act_a,
                    col.df_eq_hz,
                    k_n_per_m=k_n_per_m,
                    f0_hz=f0_hz,
                    amplitude_pm=amplitude_pm,
                    z_out_a=z_grid,
                    far_fn=bulk_tail_fn,
                    z_blend_lo=z_blend_lo,
                    z_blend_hi=z_blend_hi,
                    z_convention="mean",
                )
            else:
                z_node_hi = float(np.max(z_grid)) + amplitude_pm * PM_TO_A + 0.1
                f_far_tail = float(bulk_model.force_ev_per_a(col.x_a, col.y_a, z_node_hi))
                inv = invert_tikhonov_matrix(
                    col.z_act_a,
                    col.df_eq_hz,
                    k_n_per_m=k_n_per_m,
                    f0_hz=f0_hz,
                    amplitude_pm=amplitude_pm,
                    z_out_a=z_grid,
                    lam=tik_lam,
                    far_fn=bulk_tail_fn,
                    far_force_tail_a=f_far_tail,
                    z_blend_lo=z_blend_lo,
                    z_blend_hi=z_blend_hi,
                )
            u_total = inv.potential_ev - inv.potential_ev[-1]
            f_total = inv.force_ev_per_a
            u_apex = u_total - u_bulk_grid
            f_apex = f_total - f_bulk_grid
            df_eq_dense = inv.df_dense_hz
            diag = inv.diagnostic

        col_u_total[i] = u_total
        col_u_apex[i] = u_apex
        col_u_bulk[i] = u_bulk_grid
        col_f_total[i] = f_total
        col_f_apex[i] = f_apex
        col_df_eq[i] = df_eq_dense
        diags.append(diag)
        morse_list.append(fit_morse_apex_params(z_grid, u_apex))

        # Monotone Z interpolation for equilibrium tunneling current
        order = np.argsort(col.z_act_a)
        zs_c = col.z_act_a[order]
        ic_c = np.maximum(col.current_na[order], 0.0)
        keep = np.concatenate([[True], np.diff(zs_c) > 1e-9])
        pchip_i = PchipInterpolator(zs_c[keep], ic_c[keep], extrapolate=True)
        cur_dense = np.maximum(np.asarray(pchip_i(z_grid), dtype=float), 0.0)
        cur_dense[z_grid >= 6.0] = 0.0
        col_cur[i] = cur_dense

    return Reconstruction3D(
        columns=list(columns),
        bulk_model=bulk_model,
        z_grid_a=z_grid,
        col_u_total_ev=col_u_total,
        col_u_apex_ev=col_u_apex,
        col_u_bulk_ev=col_u_bulk,
        col_f_total_ev_a=col_f_total,
        col_f_apex_ev_a=col_f_apex,
        col_df_eq_hz=col_df_eq,
        col_current_na=col_cur,
        diagnostics=diags,
        morse_summaries=morse_list,
        spatial_method=spatial_method,
        inversion_method=inversion_method,
        bulk_p=bulk_p,
        k_n_per_m=k_n_per_m,
        f0_hz=f0_hz,
        amplitude_pm=amplitude_pm,
    )


def bare_substrate_subtraction_summary(
    columns: Sequence[DeconvolvedColumn],
    *,
    k_n_per_m: float = COPC_K_N_PER_M,
    f0_hz: float = COPC_F0_HZ,
    amplitude_pm: float = COPC_AMPLITUDE_PM,
    z_eval_a: np.ndarray | None = None,
    n_bare_sites: int = 4,
) -> dict[str, float | list[tuple[float, float]]]:
    """Wang et al. (2024) bare-substrate background subtraction reference on real/synthetic sites."""
    z_grid = np.linspace(0.1, 29.0, 151, dtype=float) if z_eval_a is None else np.asarray(z_eval_a, dtype=float)
    # Identify lowest-current sites near closest approach (bare Au(111) substrate)
    near_currents = []
    for idx, col in enumerate(columns):
        j_min = int(np.argmin(col.z_act_a))
        near_currents.append((float(col.current_na[j_min]), idx))
    near_currents.sort(key=lambda pair: pair[0])
    bare_indices = [idx for _, idx in near_currents[: max(1, min(n_bare_sites, len(columns)))]]

    # Interpolate each column's df_eq onto z_grid via Akima + power-law
    col_dfs = np.empty((len(columns), len(z_grid)), dtype=float)
    for i, col in enumerate(columns):
        df_dense, _ = blend_akima_powerlaw(col.z_act_a, col.df_eq_hz, z_grid)
        col_dfs[i] = df_dense

    df_bare = np.mean(col_dfs[bare_indices], axis=0)
    zero_far = lambda s: np.zeros_like(np.asarray(s, dtype=float))
    min_u_list, min_f_nn_list, max_pos_df_list = [], [], []
    for i in range(len(columns)):
        df_mol = col_dfs[i] - df_bare
        inv = invert_tikhonov_matrix(
            z_grid,
            df_mol,
            k_n_per_m=k_n_per_m,
            f0_hz=f0_hz,
            amplitude_pm=amplitude_pm,
            z_out_a=z_grid,
            lam=1e-2,
            far_fn=zero_far,
            far_force_tail_a=0.0,
            z_blend_lo=5.0,
            z_blend_hi=9.0,
        )
        min_u_list.append(float(np.min(inv.potential_ev)))
        min_f_nn_list.append(float(np.min(inv.force_nn)))
        max_pos_df_list.append(float(np.max(df_mol)))

    return {
        "n_bare_sites": len(bare_indices),
        "bare_sites_xy_a": [(float(columns[idx].x_a), float(columns[idx].y_a)) for idx in bare_indices],
        "deepest_molecule_minus_bare_u_ev": float(np.min(min_u_list)),
        "deepest_molecule_minus_bare_u_mev": float(np.min(min_u_list) * 1000.0),
        "strongest_attractive_force_nn": float(np.min(min_f_nn_list)),
        "max_repulsive_df_contrast_hz": float(np.max(max_pos_df_list)),
    }


# ---------------------------------------------------------------------------
# 4. Equal-Dwell Sampling Strategies (zero overlap with 16 test+guard tiles)
# ---------------------------------------------------------------------------

def uniform_4x4_sites() -> list[tuple[float, float]]:
    """Serpentine 4x4 uniform lattice on interior [1.0, 18.9]^2."""
    axis = np.linspace(INTERIOR_XY_BOUNDS_A[0], INTERIOR_XY_BOUNDS_A[1], 4, dtype=float)
    sites: list[tuple[float, float]] = []
    for row, y in enumerate(axis):
        xs = axis if row % 2 == 0 else axis[::-1]
        for x in xs:
            sites.append((float(x), float(y)))
    assert_zero_test_overlap(sites)
    return sites


def random_16_sites(seed: int, n_sites: int = 16) -> list[tuple[float, float]]:
    """Random XY sites without replacement from the 43x43 interior candidate mesh."""
    mesh = candidate_mesh_43()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(mesh.size * mesh.size, size=n_sites, replace=False)
    sites = [(float(mesh[idx % mesh.size]), float(mesh[idx // mesh.size])) for idx in chosen]
    assert_zero_test_overlap(sites)
    return sites


def coarse_stage1_sites() -> list[tuple[float, float]]:
    """8 coarse anchor sites: 4 corners + 4 central {14, 28}^2 nodes on 43x43 mesh."""
    mesh = candidate_mesh_43()
    # Ordered for compact serpentine travel starting near corner
    idx_pairs = [
        (0, 0),
        (42, 0),
        (42, 42),
        (0, 42),
        (14, 28),
        (28, 28),
        (28, 14),
        (14, 14),
    ]
    sites = [(float(mesh[ix]), float(mesh[iy])) for ix, iy in idx_pairs]
    assert_zero_test_overlap(sites)
    return sites


def _order_nearest_neighbor(
    sites: list[tuple[float, float]], start_xy: tuple[float, float]
) -> list[tuple[float, float]]:
    """Greedy nearest-neighbor tour for tidy XY ordering."""
    remaining = list(sites)
    ordered: list[tuple[float, float]] = []
    cur = start_xy
    while remaining:
        j = min(range(len(remaining)), key=lambda i: math.hypot(remaining[i][0] - cur[0], remaining[i][1] - cur[1]))
        cur = remaining.pop(j)
        ordered.append(cur)
    return ordered


def select_coarse_to_fine_stage2_sites(
    stage1_columns: Sequence[DeconvolvedColumn],
    n_select: int = 8,
    min_spacing_a: float = 1.2,
    coverage_every: int = 4,
) -> list[tuple[float, float]]:
    """Pure deterministic biophysical Stage-2 adaptive selector over the 43x43 mesh.

    Uses ONLY Stage-1 deconvolved observations (df_eq and current_na):
    - Computes thin-plate-spline RBF fields of short-range df contrast (df_min and
      near-surface repulsive turn-up) and log-current across the 43x43 mesh.
    - Scores unvisited nodes by normalized |grad(df_sr)| + |laplacian(df_sr)| +
      |grad(log I)| weighted by maximin spacing distance, reserving every 4th pick
      for pure maximin coverage.
    - Enforces zero overlap with the 16 interstitial test+guard tiles.
    """
    mesh = candidate_mesh_43()
    gx, gy = np.meshgrid(mesh, mesh, indexing="ij")
    cand_xy = np.column_stack([gx.ravel(), gy.ravel()])  # (1849, 2)

    visited_xy = np.array([(c.x_a, c.y_a) for c in stage1_columns], dtype=float)
    n_s1 = len(stage1_columns)

    # Extract per-site physical contrast scalars (observation-only!)
    df_min_feat = np.empty(n_s1, dtype=float)
    df_rep_feat = np.empty(n_s1, dtype=float)
    log_i_feat = np.empty(n_s1, dtype=float)
    for i, col in enumerate(stage1_columns):
        near = col.z_act_a <= 4.5
        far = col.z_act_a >= 8.0
        far_ref = float(np.mean(col.df_eq_hz[far])) if np.any(far) else 0.0
        df_near = col.df_eq_hz[near] if np.any(near) else col.df_eq_hz
        j_closest = int(np.argmin(col.z_act_a))
        df_min_val = float(np.min(df_near))
        df_min_feat[i] = df_min_val - far_ref
        df_rep_feat[i] = float(col.df_eq_hz[j_closest]) - df_min_val
        log_i_feat[i] = math.log1p(max(float(col.current_na[j_closest]), 0.0) / 0.002)

    # Interpolate each physical feature onto 43x43 mesh via smooth TPS RBF
    def _rbf_grid(vals: np.ndarray) -> np.ndarray:
        if float(np.ptp(vals)) < 1e-9:
            return np.zeros((MESH_N, MESH_N), dtype=float)
        rbf = RBFInterpolator(visited_xy, vals, kernel="thin_plate_spline", smoothing=1e-4)
        return np.asarray(rbf(cand_xy), dtype=float).reshape(MESH_N, MESH_N)

    step = float(mesh[1] - mesh[0])

    def _norm_grad_and_curv(grid2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gx_f, gy_f = np.gradient(grid2d, step, step)
        gmag = np.hypot(gx_f, gy_f)
        gxx = np.gradient(gx_f, step, axis=0)
        gyy = np.gradient(gy_f, step, axis=1)
        lap = np.abs(gxx + gyy)
        g_norm = gmag / (float(np.max(gmag)) + 1e-12)
        l_norm = lap / (float(np.max(lap)) + 1e-12)
        return g_norm, l_norm

    g_min, l_min = _norm_grad_and_curv(_rbf_grid(df_min_feat))
    g_rep, l_rep = _norm_grad_and_curv(_rbf_grid(df_rep_feat))
    g_cur, _ = _norm_grad_and_curv(_rbf_grid(log_i_feat))

    # Combined physics contrast + curvature priority field (non-negative, smooth)
    contrast_score = (0.40 * g_min + 0.25 * l_min + 0.20 * (0.6 * g_rep + 0.4 * l_rep) + 0.15 * g_cur).ravel()
    contrast_score = 0.20 + contrast_score  # Positive floor so maximin always breaks ties cleanly

    # Candidate validity mask (never in test+guard, never already visited)
    valid = ~np.asarray(is_in_test_or_guard(cand_xy[:, 0], cand_xy[:, 1]), dtype=bool)
    selected_xy = [tuple(row) for row in visited_xy]
    chosen_stage2: list[tuple[float, float]] = []

    for pick_idx in range(n_select):
        sel_arr = np.asarray(selected_xy, dtype=float)
        # Distance from every candidate node to nearest already-selected site
        d2 = (cand_xy[:, None, 0] - sel_arr[None, :, 0]) ** 2 + (cand_xy[:, None, 1] - sel_arr[None, :, 1]) ** 2
        d_min = np.sqrt(np.min(d2, axis=1))
        eligible = valid & (d_min >= min_spacing_a)
        if not np.any(eligible):
            eligible = valid & (d_min > 1e-6)

        if coverage_every > 0 and ((pick_idx + 1) % coverage_every == 0):
            # Pure maximin coverage guard
            score = np.where(eligible, d_min, -1.0)
        else:
            # Physics gradient/curvature score weighted by spatial spacing
            d_norm = d_min / (float(np.max(d_min[eligible])) + 1e-12)
            score = np.where(eligible, contrast_score * (d_norm ** 1.35), -1.0)

        best_idx = int(np.argmax(score))
        pt = (float(cand_xy[best_idx, 0]), float(cand_xy[best_idx, 1]))
        selected_xy.append(pt)
        chosen_stage2.append(pt)

    assert_zero_test_overlap(chosen_stage2)
    return _order_nearest_neighbor(chosen_stage2, start_xy=selected_xy[n_s1 - 1])


def make_schedule_from_sites(
    sites: Sequence[tuple[float, float]],
    z_levels: Sequence[float] | None = None,
    dwell_s: float = DEFAULT_DWELL_S,
) -> list[dict[str, float]]:
    """Expand XY sites into descending cubic Z commands (16 steps per site)."""
    zl = descending_cubic_z_levels() if z_levels is None else tuple(float(z) for z in z_levels)
    return [
        {"x_a": float(x), "y_a": float(y), "z_a": float(z), "dwell_s": float(dwell_s)}
        for x, y in sites
        for z in zl
    ]


# ---------------------------------------------------------------------------
# 5. Empirical Noise Loader & Known-Potential SyntheticAFMTwin
# ---------------------------------------------------------------------------

def load_empirical_noise_profile(
    csv_path: str | Path | None = None,
) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], str]:
    """Load PCHIP-interpolated empirical sigma_df(z) and sigma_I(z) from aligned CSV.

    If csv_path is None or absent (e.g. standalone unit tests without git-ignored data/),
    falls back cleanly to a constant synthetic noise floor without vendoring HDF5 values.
    """
    if csv_path is not None and Path(csv_path).is_file():
        z_rows, sig_i_rows, sig_df_rows = [], [], []
        with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("level_type") == "integer_angstrom":
                    z_rows.append(float(row["z_a"]))
                    sig_i_rows.append(float(row["noise_current_sigma_na"]))
                    sig_df_rows.append(float(row["noise_df_sigma_hz"]))
        if len(z_rows) >= 2:
            za = np.asarray(z_rows, dtype=float)
            order = np.argsort(za)
            za = za[order]
            si = np.asarray(sig_i_rows, dtype=float)[order]
            sdf = np.asarray(sig_df_rows, dtype=float)[order]
            p_df = PchipInterpolator(za, sdf, extrapolate=False)
            p_i = PchipInterpolator(za, si, extrapolate=False)

            def sigma_df(z: np.ndarray | float) -> np.ndarray:
                zc = np.clip(np.asarray(z, dtype=float), za[0], za[-1])
                return np.asarray(p_df(zc), dtype=float)

            def sigma_i(z: np.ndarray | float) -> np.ndarray:
                zc = np.clip(np.asarray(z, dtype=float), za[0], za[-1])
                return np.asarray(p_i(zc), dtype=float)

            return sigma_df, sigma_i, "empirical_csv"

    # Generic synthetic fallback (no CC-BY-NC values embedded)
    return (
        lambda z: np.full_like(np.asarray(z, dtype=float), 0.04, dtype=float),
        lambda z: np.full_like(np.asarray(z, dtype=float), 0.00025, dtype=float),
        "synthetic_fallback",
    )


@dataclass(frozen=True)
class SyntheticTruth:
    """Known ground-truth 3D Morse apex + Gaussian defects + bulk vdW + tunneling fields."""

    seed: int
    d0_ev: float
    bg_amp: float
    bg_phase_x: float
    bg_phase_y: float
    alpha_inv_a: float
    z_eq0_a: float
    z_eq_mod_a: float
    defect1_xy: tuple[float, float]   # sigma = 1.0 A
    defect1_amp_ev: float
    defect2_xy: tuple[float, float]   # sigma = 0.3 A
    defect2_amp_ev: float
    bulk_c0: float
    bulk_cx: float
    bulk_cy: float
    bulk_delta_a: float
    bulk_p: int
    i0_base_na: float
    kappa_base_inv_a: float

    def apex_depth_ev(self, x_a: np.ndarray, y_a: np.ndarray) -> np.ndarray:
        x = np.asarray(x_a, dtype=float)
        y = np.asarray(y_a, dtype=float)
        bg = self.d0_ev * (
            1.0 + self.bg_amp * np.cos(2.0 * math.pi * x / 18.0 + self.bg_phase_x)
            * np.cos(2.0 * math.pi * y / 18.0 + self.bg_phase_y)
        )
        g1 = self.defect1_amp_ev * np.exp(-((x - self.defect1_xy[0]) ** 2 + (y - self.defect1_xy[1]) ** 2) / (2.0 * 1.0**2))
        g2 = self.defect2_amp_ev * np.exp(-((x - self.defect2_xy[0]) ** 2 + (y - self.defect2_xy[1]) ** 2) / (2.0 * 0.3**2))
        return bg + g1 + g2

    def z_eq_a(self, x_a: np.ndarray, y_a: np.ndarray) -> np.ndarray:
        x = np.asarray(x_a, dtype=float)
        y = np.asarray(y_a, dtype=float)
        return self.z_eq0_a + self.z_eq_mod_a * np.sin(2.0 * math.pi * x / 19.0) * np.cos(2.0 * math.pi * y / 19.0)

    def bulk_model(self) -> BulkVdWModel:
        return BulkVdWModel(
            p=self.bulk_p,
            c0=self.bulk_c0,
            cx=self.bulk_cx,
            cy=self.bulk_cy,
            delta_a=self.bulk_delta_a,
        )

    def potentials_ev(
        self, x_a: np.ndarray, y_a: np.ndarray, z_a: np.ndarray, z_far_a: float | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (u_total_ev, u_apex_ev, u_bulk_ev)."""
        d = self.apex_depth_ev(x_a, y_a)
        zeq = self.z_eq_a(x_a, y_a)
        m = np.exp(-self.alpha_inv_a * (z_a - zeq))
        u_apex = d * (m**2 - 2.0 * m)
        if z_far_a is not None:
            mf = np.exp(-self.alpha_inv_a * (float(z_far_a) - zeq))
            u_apex = u_apex - d * (mf**2 - 2.0 * mf)
        u_bulk = self.bulk_model().potential_ev(x_a, y_a, z_a, z_far_a=z_far_a)
        return u_apex + u_bulk, u_apex, u_bulk

    def force_ev_per_a(self, x_a: np.ndarray, y_a: np.ndarray, z_a: np.ndarray) -> np.ndarray:
        """Exact analytic F = -dU/dz in eV/A."""
        d = self.apex_depth_ev(x_a, y_a)
        zeq = self.z_eq_a(x_a, y_a)
        m = np.exp(-self.alpha_inv_a * (z_a - zeq))
        f_apex = 2.0 * self.alpha_inv_a * d * m * (m - 1.0)
        f_bulk = self.bulk_model().force_ev_per_a(x_a, y_a, z_a)
        return f_apex + f_bulk

    def df_eq_hz(
        self,
        x_a: np.ndarray | float,
        y_a: np.ndarray | float,
        z_a: np.ndarray | float,
        k_n_per_m: float = COPC_K_N_PER_M,
        f0_hz: float = COPC_F0_HZ,
        amplitude_pm: float = COPC_AMPLITUDE_PM,
        n_quad: int = 32,
    ) -> np.ndarray:
        """Exact finite-amplitude equilibrium frequency shift in Hz."""
        u_q = np.cos((np.arange(n_quad) + 0.5) * np.pi / n_quad)
        amp_a = amplitude_pm * PM_TO_A
        xa = np.expand_dims(np.asarray(x_a, dtype=float), axis=-1)
        ya = np.expand_dims(np.asarray(y_a, dtype=float), axis=-1)
        za = np.expand_dims(np.asarray(z_a, dtype=float), axis=-1) + amp_a * u_q
        f_n = self.force_ev_per_a(xa, ya, za) * EV_PER_A_TO_N
        return -f0_hz * np.mean(f_n * u_q, axis=-1) / (k_n_per_m * amp_a * A_TO_M)

    def current_eq_na(self, x_a: np.ndarray | float, y_a: np.ndarray | float, z_a: np.ndarray | float) -> np.ndarray:
        """Site-specific tunneling current (different decay over defects vs substrate, per F-60)."""
        x = np.asarray(x_a, dtype=float)
        y = np.asarray(y_a, dtype=float)
        z = np.asarray(z_a, dtype=float)
        g1 = np.exp(-((x - self.defect1_xy[0]) ** 2 + (y - self.defect1_xy[1]) ** 2) / (2.0 * 1.2**2))
        g2 = np.exp(-((x - self.defect2_xy[0]) ** 2 + (y - self.defect2_xy[1]) ** 2) / (2.0 * 0.5**2))
        bg_mol = np.exp(-((x - 9.95) ** 2 + (y - 9.95) ** 2) / (2.0 * 4.5**2))
        pref = self.i0_base_na * (0.15 + 1.8 * bg_mol + 2.0 * g1 + 1.2 * g2)
        kappa = self.kappa_base_inv_a * (1.0 - 0.12 * g1 + 0.08 * bg_mol)
        return pref * np.exp(-kappa * np.maximum(z, 0.0))


def make_synthetic_truth(seed: int, bulk_p: int = 1) -> SyntheticTruth:
    """Create a deterministic CoPc-scale synthetic ground-truth potential field."""
    rng = np.random.default_rng(seed)
    d0 = float(rng.uniform(0.11, 0.15))  # ~110-150 meV (Wang et al. 2024 CoPc scale)
    c1 = (float(rng.uniform(4.0, 15.9)), float(rng.uniform(4.0, 15.9)))
    while True:
        c2 = (float(rng.uniform(4.0, 15.9)), float(rng.uniform(4.0, 15.9)))
        if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) >= 3.5:
            break
    bulk_c0 = float(rng.uniform(4.2, 5.4)) if bulk_p == 1 else float(rng.uniform(24.0, 34.0))
    return SyntheticTruth(
        seed=seed,
        d0_ev=d0,
        bg_amp=float(rng.uniform(0.18, 0.28)),
        bg_phase_x=float(rng.uniform(0.0, 2.0 * math.pi)),
        bg_phase_y=float(rng.uniform(0.0, 2.0 * math.pi)),
        alpha_inv_a=float(rng.uniform(0.76, 0.86)),
        z_eq0_a=float(rng.uniform(-0.18, -0.04)),
        z_eq_mod_a=float(rng.uniform(0.03, 0.06)),
        defect1_xy=c1,
        defect1_amp_ev=0.50 * d0,
        defect2_xy=c2,
        defect2_amp_ev=0.50 * d0,
        bulk_c0=bulk_c0,
        bulk_cx=float(rng.uniform(-0.12, 0.12) * bulk_c0),
        bulk_cy=float(rng.uniform(-0.12, 0.12) * bulk_c0),
        bulk_delta_a=float(rng.uniform(4.3, 5.1)),
        bulk_p=bulk_p,
        i0_base_na=0.018,
        kappa_base_inv_a=1.75,
    )


class SyntheticAFMTwin:
    """Evaluator-side stateful known-potential AFM/STM twin with exact ODE dynamics."""

    def __init__(
        self,
        truth: SyntheticTruth,
        *,
        params: ProbeDynamicsParams = ProbeDynamicsParams(),
        noise_scale: float = 0.0,
        noise_seed: int | None = None,
        noise_csv_path: str | Path | None = None,
        drift_velocity_a_per_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
        ode_method: str = "exp_midpoint",
    ) -> None:
        self._truth = truth
        self.params = params
        self.noise_scale = float(noise_scale)
        self.drift_velocity = tuple(float(v) for v in drift_velocity_a_per_s)
        self.ode_method = ode_method
        self._sigma_df_fn, self._sigma_i_fn, self.noise_source = load_empirical_noise_profile(noise_csv_path)
        self._noise_seed = int(truth.seed * 10007 + 31) if noise_seed is None else int(noise_seed)
        self._rng = np.random.default_rng(self._noise_seed)

        self._initialized = False
        self._u = 1.0 + 0j
        self._b = 0.0
        self._z_s = ANCHOR_XYZ[2]
        self._last_cmd = ANCHOR_XYZ
        self._time_s = 0.0
        self._index = 0
        self._history: list[ProbeMeasurement] = []

    def _noise_draw(self, x_a: float, y_a: float, z_a: float, step_idx: int) -> tuple[float, float]:
        if self.noise_scale <= 0.0:
            return 0.0, 0.0
        # Deterministic coordinate- and step-independent stream per (seed, step_idx)
        sdf = float(np.asarray(self._sigma_df_fn(z_a)).item()) * self.noise_scale
        si = float(np.asarray(self._sigma_i_fn(z_a)).item()) * self.noise_scale
        return float(self._rng.normal(0.0, sdf)), float(self._rng.normal(0.0, si))

    def reset(self, x_a: float = ANCHOR_XYZ[0], y_a: float = ANCHOR_XYZ[1], z_a: float = ANCHOR_XYZ[2]) -> ProbeMeasurement:
        if self._initialized:
            raise RuntimeError("Extra reset denied (single reset per episode)")
        self._initialized = True
        self._time_s = 0.0
        self._index = 0
        self._z_s = float(z_a)
        self._last_cmd = (float(x_a), float(y_a), float(z_a))
        df_eq = float(
            np.asarray(
                self._truth.df_eq_hz(
                    x_a, y_a, z_a,
                    k_n_per_m=self.params.k_n_per_m,
                    f0_hz=self.params.f0_hz,
                    amplitude_pm=self.params.amplitude_pm,
                )
            ).item()
        )
        cur_eq = float(np.asarray(self._truth.current_eq_na(x_a, y_a, z_a)).item())
        self._u = 1.0 + 0j
        self._b = df_eq
        n_df, n_i = self._noise_draw(x_a, y_a, z_a, 0)
        obs = ProbeMeasurement(
            measurement_index=0,
            time_s=0.0,
            dwell_s=0.0,
            command_x_a=float(x_a),
            command_y_a=float(y_a),
            command_z_a=float(z_a),
            current_na=max(0.0, cur_eq + n_i),
            frequency_shift_hz=df_eq + n_df,
            amplitude_pm=float(self.params.amplitude_pm),
            phase_error_rad=0.0,
        )
        self._history = [obs]
        return obs

    def measure(self, x_a: float, y_a: float, z_a: float, dwell_s: float = DEFAULT_DWELL_S) -> ProbeMeasurement:
        if not self._initialized:
            raise RuntimeError("Call reset() before measure()")
        if dwell_s <= 0.0 or not math.isfinite(dwell_s):
            raise ValueError("dwell_s must be finite and positive")
        if not (FULL_XY_BOUNDS_A[0] <= x_a <= FULL_XY_BOUNDS_A[1] and FULL_XY_BOUNDS_A[0] <= y_a <= FULL_XY_BOUNDS_A[1]
                and FULL_Z_BOUNDS_A[0] <= z_a <= FULL_Z_BOUNDS_A[1]):
            raise ValueError("Commanded coordinates out of bounds")

        t_start = self._time_s
        vx, vy, vz = self.drift_velocity
        z_s0 = self._z_s

        # Evaluate df_eq along the drifted Z trajectory inside the dwell
        def df_along_dwell(zs_val: np.ndarray | float) -> np.ndarray:
            zs_arr = np.asarray(zs_val, dtype=float)
            # Recover elapsed local time inside dwell when drift is nonzero
            if vx != 0.0 or vy != 0.0 or vz != 0.0:
                t_eff = t_start + 0.5 * dwell_s
            else:
                t_eff = t_start
            x_act = x_a + vx * t_eff
            y_act = y_a + vy * t_eff
            z_act = np.clip(zs_arr + vz * t_eff, FULL_Z_BOUNDS_A[0], FULL_Z_BOUNDS_A[1])
            return self._truth.df_eq_hz(
                x_act, y_act, z_act,
                k_n_per_m=self.params.k_n_per_m,
                f0_hz=self.params.f0_hz,
                amplitude_pm=self.params.amplitude_pm,
            )

        u_end, b_end, z_end, df_drive, amp_pm, phi_rad = simulate_probe_step(
            self._u,
            self._b,
            z_s0,
            float(z_a),
            float(dwell_s),
            df_along_dwell,
            params=self.params,
            method=self.ode_method,
            n_sub=40,
        )
        self._u = u_end
        self._b = b_end
        self._z_s = z_end
        self._time_s += float(dwell_s)
        self._index += 1
        self._last_cmd = (float(x_a), float(y_a), float(z_a))

        x_act_end = x_a + vx * self._time_s
        y_act_end = y_a + vy * self._time_s
        z_act_end = float(np.clip(z_end + vz * self._time_s, FULL_Z_BOUNDS_A[0], FULL_Z_BOUNDS_A[1]))
        cur_eq = float(np.asarray(self._truth.current_eq_na(x_act_end, y_act_end, z_act_end)).item())
        n_df, n_i = self._noise_draw(x_act_end, y_act_end, z_act_end, self._index)

        obs = ProbeMeasurement(
            measurement_index=self._index,
            time_s=float(self._time_s),
            dwell_s=float(dwell_s),
            command_x_a=float(x_a),
            command_y_a=float(y_a),
            command_z_a=float(z_a),
            current_na=max(0.0, cur_eq + n_i),
            frequency_shift_hz=float(df_drive + n_df),
            amplitude_pm=float(amp_pm),
            phase_error_rad=float(phi_rad),
        )
        self._history.append(obs)
        return obs

    def hold(self, dwell_s: float = DEFAULT_DWELL_S) -> ProbeMeasurement:
        return self.measure(*self._last_cmd, dwell_s=dwell_s)

    def get_history(self) -> tuple[ProbeMeasurement, ...]:
        return tuple(self._history)

    def score_reconstruction(
        self,
        recon: Reconstruction3D,
        n_xy: int = 31,
        n_z: int = 101,
    ) -> dict[str, float | bool]:
        """Evaluator-side hidden scoring on a dense 3D interior grid in far-zero gauge."""
        axis_xy = np.linspace(INTERIOR_XY_BOUNDS_A[0], INTERIOR_XY_BOUNDS_A[1], n_xy, dtype=float)
        z_eval = np.linspace(0.1, 29.0, n_z, dtype=float)
        z_far = float(z_eval[-1])
        gx, gy = np.meshgrid(axis_xy, axis_xy, indexing="ij")
        qxy = np.column_stack([gx.ravel(), gy.ravel()])  # (n_xy^2, 2)

        u_tot_t, u_apx_t, u_blk_t = self._truth.potentials_ev(
            qxy[:, 0:1], qxy[:, 1:2], z_eval[None, :], z_far_a=z_far
        )
        preds = recon.predict_potentials(qxy, z_eval)

        def _nrmse(est: np.ndarray, tru: np.ndarray) -> float:
            rmse = float(np.sqrt(np.mean((est - tru) ** 2)))
            span = float(np.ptp(tru))
            return rmse / span if span > 1e-12 else rmse

        total_nrmse = _nrmse(preds["u_total_ev"], u_tot_t)
        apex_nrmse = _nrmse(preds["u_apex_ev"], u_apx_t)
        bulk_nrmse = _nrmse(preds["u_bulk_ev"], u_blk_t)

        # Clean observable forward consistency on the hidden dense grid
        obs_pred = recon.predict_observables(qxy, z_eval)
        df_true = self._truth.df_eq_hz(
            qxy[:, 0:1], qxy[:, 1:2], z_eval[None, :],
            k_n_per_m=self.params.k_n_per_m,
            f0_hz=self.params.f0_hz,
            amplitude_pm=self.params.amplitude_pm,
        )
        cur_true = self._truth.current_eq_na(qxy[:, 0:1], qxy[:, 1:2], z_eval[None, :])
        df_rmse = float(np.sqrt(np.mean((obs_pred["df_hz"] - df_true) ** 2)))
        cur_rmse = float(np.sqrt(np.mean((obs_pred["current_na"] - cur_true) ** 2)))

        # Defect localization & depth error for the sigma = 1.0 A chemical defect
        # Look at peak apex binding depth (-min_z U_apex(x, y, z)) inside 3 A of true defect1
        est_depth_map = -np.min(preds["u_apex_ev"], axis=1)
        tru_depth_map = -np.min(u_apx_t, axis=1)
        d1x, d1y = self._truth.defect1_xy
        dist_to_d1 = np.hypot(qxy[:, 0] - d1x, qxy[:, 1] - d1y)
        local_mask = dist_to_d1 <= 4.0
        local_idx = np.where(local_mask)[0]
        j_est = local_idx[int(np.argmax(est_depth_map[local_idx]))]
        j_tru = local_idx[int(np.argmax(tru_depth_map[local_idx]))]
        loc_err_a = float(math.hypot(qxy[j_est, 0] - qxy[j_tru, 0], qxy[j_est, 1] - qxy[j_tru, 1]))
        depth_err_ev = float(abs(est_depth_map[j_est] - tru_depth_map[j_tru]))

        # Spatial coverage hole (max distance from any interior point to nearest sampled site)
        sampled_xy = np.array([(c.x_a, c.y_a) for c in recon.columns], dtype=float)
        d_mat = np.hypot(qxy[:, None, 0] - sampled_xy[None, :, 0], qxy[:, None, 1] - sampled_xy[None, :, 1])
        max_hole_a = float(np.max(np.min(d_mat, axis=1)))

        return {
            "total_nrmse": total_nrmse,
            "apex_nrmse": apex_nrmse,
            "bulk_nrmse": bulk_nrmse,
            "h2_gate_pass": bool(total_nrmse <= H2_NRMSE_GATE),
            "split_gate_pass": bool(apex_nrmse <= H2_NRMSE_GATE and bulk_nrmse <= H2_NRMSE_GATE),
            "df_clean_rmse_hz": df_rmse,
            "current_clean_rmse_na": cur_rmse,
            "defect1_loc_err_a": loc_err_a,
            "defect1_depth_err_ev": depth_err_ev,
            "coverage_max_hole_a": max_hole_a,
        }


def run_synthetic_episode(
    twin: SyntheticAFMTwin,
    strategy: str,
    *,
    strategy_seed: int = 0,
    dwell_s: float = DEFAULT_DWELL_S,
    nominal_params: ProbeDynamicsParams = ProbeDynamicsParams(),
    correct_dynamics: bool = True,
    inversion_method: str = "tikhonov",
    bulk_p: int = 1,
    tik_lam: float = 1e-2,
    spatial_method: str = "tps_rbf",
    subtract_bulk_before_inversion: bool = True,
    sigma_df_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[Reconstruction3D, dict[str, float | int | bool], dict[str, float | bool]]:
    """Run one complete equal-dwell episode on SyntheticAFMTwin and score against hidden truth."""
    z_levels = descending_cubic_z_levels()
    obs_list: list[ProbeMeasurement] = [twin.reset(*ANCHOR_XYZ)]

    if strategy == "uniform_4x4":
        sites = uniform_4x4_sites()
        for cmd in make_schedule_from_sites(sites, z_levels, dwell_s):
            obs_list.append(twin.measure(cmd["x_a"], cmd["y_a"], cmd["z_a"], cmd["dwell_s"]))
    elif strategy == "random_16":
        sites = random_16_sites(strategy_seed, n_sites=16)
        for cmd in make_schedule_from_sites(sites, z_levels, dwell_s):
            obs_list.append(twin.measure(cmd["x_a"], cmd["y_a"], cmd["z_a"], cmd["dwell_s"]))
    elif strategy == "coarse_to_fine_physics":
        s1_sites = coarse_stage1_sites()
        for cmd in make_schedule_from_sites(s1_sites, z_levels, dwell_s):
            obs_list.append(twin.measure(cmd["x_a"], cmd["y_a"], cmd["z_a"], cmd["dwell_s"]))
        # Online Stage-1 deconvolution (observation-only!) to choose Stage-2 sites
        s1_cols = deconvolve_sequence_dynamics(
            obs_list, params=nominal_params, correct_dynamics=correct_dynamics
        )
        s2_sites = select_coarse_to_fine_stage2_sites(s1_cols, n_select=8)
        for cmd in make_schedule_from_sites(s2_sites, z_levels, dwell_s):
            obs_list.append(twin.measure(cmd["x_a"], cmd["y_a"], cmd["z_a"], cmd["dwell_s"]))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    ledger = verify_dwell_ledger(
        obs_list,
        expected_paid_steps=16 * len(z_levels),
        expected_dwell_s=16 * len(z_levels) * dwell_s,
    )
    cols = deconvolve_sequence_dynamics(obs_list, params=nominal_params, correct_dynamics=correct_dynamics)
    assert_zero_test_overlap([(c.x_a, c.y_a) for c in cols])

    recon = reconstruct_3d_potentials(
        cols,
        k_n_per_m=nominal_params.k_n_per_m,
        f0_hz=nominal_params.f0_hz,
        amplitude_pm=nominal_params.amplitude_pm,
        inversion_method=inversion_method,
        bulk_p=bulk_p,
        tik_lam=tik_lam,
        spatial_method=spatial_method,
        subtract_bulk_before_inversion=subtract_bulk_before_inversion,
        sigma_df_fn=sigma_df_fn,
    )
    scores = twin.score_reconstruction(recon)
    scores["mean_phase_residual_rms_rad"] = float(np.mean([c.phase_residual_rms_rad for c in cols]))
    return recon, ledger, scores
