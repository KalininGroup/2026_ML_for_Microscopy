# SPDX-License-Identifier: MIT
"""Challenge 3.5 primary pure-physics contender ``adaptive_z_physics`` (family ``z_adaptive_physics``).

Design (``bench/AFM_3_5_PROTOCOL.md`` section 3.2 arm 5; shared defaults of section 3.1)
-------------------------------------------------------------------------------------------
Step 3.0 on the frozen ``uniform_4x4_tik`` baseline showed that the error is dominated by the pooled bulk
power law extrapolated from ``z >= 8 A`` only (5 far points per column, the decay offset ``delta`` poorly
identified), and that a later cutoff loses robustness. This arm removes that bias with *data-only joint
full-curve modelling through the exact finite-amplitude operator*, and spends the 12.8 s on a schedule that
makes the joint model identifiable.

Schedule (two stages, exact ``candidate_mesh_43()`` nodes from integer indices, no snapping)
  Stage 1, scaffold: 11 fixed XY sites (3x3 lattice on mesh indices {0, 21, 42} plus (31, 10), (10, 31)),
  toured nearest-neighbour from the anchor node (21, 21). Each site gets one strictly descending sweep of 9 far
  levels (log-spaced 8..29 A) and 6 mid/near levels (6.5..0.1 A), i.e. 99 far commands and 165 paid steps.
  Every sweep (scaffold and stage 2) descends by default (``sweep_mode="descending"``). Every sweep ends at
  0.1 A, so after each XY jump the stage rises from 0.1 A to the new column's top through heights that the new
  column itself covers: the dynamics model never extrapolates across a cross-column jump. Cost: the first
  command after a jump carries the predicted settling lag (about 3.6 % of the jump, ~1.0 A for 0.1 -> 29 A), so
  it is usually not "settled" and is excluded from the far fit (88 settled far points by default); it is still
  deconvolved and used for the column inversion. ``sweep_mode="zigzag"`` (alternating, every jump at equal Z)
  is an explicit ablation option only and is never used by default.
  Stage 2, adaptive near-contact sweeps: the scaffold is reconstructed (deconvolution + joint fit, below);
  from the pooled observed short-range trend the arm picks the onset height ``z_top`` (largest z where the
  trend exceeds ``short_onset_snr * sigma_df(z)``, clipped to ``short_z_top_bounds_a``) and places
  ``n_short_levels`` levels on ``[0.1, z_top]`` by equal mass of ``sqrt(|d trend/dz| / sigma_df) + floor``.
  The remaining 91 steps become 13 short strictly descending sweeps at XY nodes chosen greedily by maximin spacing
  weighted by observed short-range / log-current contrast (every ``coverage_every``-th pick is pure maximin).
  Result: 24 unique XY columns, max coverage hole well below the 4.219 A of the uniform 4x4 lattice.

EIG: before each paid batch, ``afm_3_5_phase2_runner.NominalEIGObserver(sigma_df_fn=...).commit(batch)``
(command locations only), exactly as for the fixed arms. Two paid batches (165 + 91).

Reconstruction (``reconstruct(obs, config=None)``; works on any prefix of whole columns and on arbitrary
schedules with revisits / uneven non-contiguous sweeps)
  1. Sequential, time-ordered dynamics deconvolution over the *whole* trace with nominal
     ``ProbeDynamicsParams()`` (first-order Z settling + PI-PLL envelope, frozen ``simulate_probe_step``).
     Observations are grouped by unique XY; each step's equilibrium curve is that site's current PCHIP
     estimate over the site's own supported heights, clamped (constant) outside support (no extrapolation).
     Fixed-point update ``est += damping * (obs - sim)`` as in the frozen baseline.
  2. Settled points: predicted stage lag ``|z_act - z_cmd| <= settle_tol_a`` (nominal tau only).
     Bulk-eligible columns: ``>= min_far_points`` settled points with ``z_act >= far_z_min_a``. Columns with
     fewer far points are NEVER used in the pooled bulk fit (no fallback); they still get a short-range field.
  3. Far scaffold (``z >= 8 A``, eligible columns): pooled ``df = C(x, y) * g_delta(z)`` with the bulk plane
     ``C = C0 + Cx tx + Cy ty`` (``p = 1``), ``g_delta`` the exact 32-node Gauss-Chebyshev df of a unit
     ``-1/(z + delta)`` potential. Variable projection: (C0, Cx, Cy) linear, ``delta`` nonlinear.
  4. Joint full-curve fit (eligible columns, settled points with ``z >= joint_z_min_a``, default 1.0 A, i.e.
     every settled point from 1.0 to 29 A): the same bulk plane
     plus a per-site short-range force ``a1_s exp(-b1 z) + a2_s exp(-b2 z)`` with pooled decays
     ``b1``, ``b2 = rho * b1`` mapped to df by the same exact quadrature. Per-site amplitudes and the plane are
     profiled out by weighted linear least squares (weights ``1 / sigma_df(z)``, tiny ridge on the tilt);
     only ``(delta, b1, rho)`` are nonlinear (multi-start over ``delta_starts_a``, seeded by the far fit).
     Optional ``model_rel_err`` (default 0, i.e. off) inflates the joint-fit sigma to
     ``hypot(sigma_df, model_rel_err * |df|)``.
     Robustness monitor: if the joint fit explains the settled far points worse than the far-only fit by
     ``chi2_far_joint > guard_far_chi2_ratio * chi2_far_only + 1`` (per-point, in sigma units) the far-only
     bulk is used and ``fit_info['bulk_source'] = 'far_only_guard'`` is reported.
     Why the default starts at 1.0 A and not 0.1 A: below ~1 A the repulsive wall gives the steepest df(z), so
     the predicted stage lag times the gradient and the PLL deconvolution error are largest there, and a
     two-exponential trend is least able to represent a non-Morse wall; those points then pull ``delta`` and
     ``C0`` (the bulk-only parameters this fit exists to de-bias). The full 0.1..29 A curve is numerically
     valid and available as the ablation ``joint_z_min_a=0.1``; contact points always enter the per-column
     inversion. (An earlier author-side fixture diagnostic found 0.1 A worse on one of two seeds; no new
     experiment was run for this choice.)
  5. Per column: ``df_sr = df_eq - df_bulk``; optional analytic short-range trend (amplitudes from the joint
     fit, or for non-eligible columns a local linear fit with the pooled decays) is removed and the residual
     is inverted with the frozen ``invert_tikhonov_matrix(lam=1e-2)`` (zero far tail, 4.5..9 A taper, exactly
     the shared ``subtract_bulk_before_inversion=True`` path). Its internal Makima blend would extrapolate a
     cubic outside the measured support of truncated columns, so the residual is first given explicit
     bounded continuation knots spanning 0.1..29 A (``residual_continuation_knots``): constant hold below the
     lowest sample, short hold then linear ramp to exactly 0 over ``residual_taper_a`` above the highest
     sample, zero to 29 A. The inversion refuses knots that do not span the output grid. Force / potential = analytic trend +
     Tikhonov residual. No functional form is imposed on the final apex curve where data exist.
  6. Lateral: thin-plate-spline RBF (``tps_rbf``, smoothing 1e-6) over unique columns; bulk is analytic.
     Gauge: every potential is far-zero at exactly ``z = 29.0 A`` for any requested z subset.

Not used: hidden inputs, case id, split, condition, seeds, twin constants (period, sigmas, kappa, bulk ranges),
GP or ML training, bare-Au penalty (lambda_Au = 0), phase or amplitude conditioning (phase is only reported as
``phase_residual_rms_rad``), artificial precision.

Diagnostics (``recon.fit_info``): bulk source, far-only and joint bulk parameters, decays, chi2 per point,
eligible / excluded columns, number of fit points, schedule levels. ``recon.site_obs_indices`` lists the
observation indices (into ``obs``) of every unique site, i.e. explicit site boundaries.

Geometry guard: XY nodes come from the full 43 x 43 ``candidate_mesh_43()`` grid without any eligibility
filter; every command passes ``afm_3_5_phase2_eval.assert_real_xy_allowed`` before it is issued and any refusal
raises (``assert_full_mesh_allowed`` checks all 1849 nodes). No tile-dependent branching or silent exclusion.

Hyperparameters: ``DEFAULT_CONFIG`` (JSON below). Validation refuses ``min_far_points < 2`` (or non-integer),
``far_z_min_a < 8``, ``joint_z_min_a < 0.1``, unknown ``sweep_mode``, levels outside [0.1, 29] A and far
levels below ``far_z_min_a``. Config keys accepted by ``execute`` / ``reconstruct``:
``sigma_df_fn`` (callable, from the verified CSV via the runner; default constant 0.04 Hz like the runner
observer), ``observer_prior`` (passed to the observer) and any ``DEFAULT_CONFIG`` key. Unknown keys raise.

Author-side checks, fixture registry only (900000-900009, S1 fixture evaluator, clean; never design_dev or any
protected split; DEFAULT_CONFIG chosen by reasoning, not searched): clean 10/10 paired wins over
``uniform_4x4_tik`` on total, apex and bulk NRMSE (e.g. seed 900001 total 0.00175 vs 0.00522). With
policy-side injected constant sigma 0.04 Hz df noise (an assumption, not the empirical CSV) results are mixed
(about 5/10 total and 7/10 apex wins, single noise draw per arm), and on 4 seeds x 8 draws the joint bulk was
not better than the far-only scaffold on the same schedule (near-z bulk potential rms 0.024 vs 0.021 eV):
the joint fit removes the clean short-range-tail bias but adds nuisance variance under noise. Policy cost
about 0.65 s CPU per episode (single thread). These numbers were measured on the earlier zig-zag schedule
(commit 8fa31ea) and have NOT been re-run for the descending default or the bounded continuation.

Tests: ``tests/test_afm_3_5_adaptive_physics.py`` (forward operator vs independent quadrature, joint-fit
recovery and mismatch monitor on analytic data, EIG = fresh observer, 256-step feasibility on exact mesh
nodes with the real guard, revisits / non-contiguous columns, prefix reuse, gauge at subsets, fixture
evaluator end to end).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.optimize import least_squares

from mic_agent.afm_3_5_baseline import (
    ANCHOR_XYZ,
    EV_PER_A_TO_N,
    N_TO_NN,
    PM_TO_A,
    A_TO_M,
    BulkVdWModel,
    DeconvolvedColumn,
    InversionDiagnostic,
    ProbeDynamicsParams,
    ProbeMeasurement,
    candidate_mesh_43,
    inflection_point_diagnostic,
    invert_tikhonov_matrix,
    predict_stage_z_trajectory,
    simulate_probe_step,
)

ARM_NAME = "adaptive_z_physics"
Z_FAR_A = 29.0
PAID_STEPS = 256
STEP_DWELL_S = 0.05
N_QUAD = 32

# Shared frozen defaults (protocol 3.1). Not overridable.
SHARED_DEFAULTS: dict[str, Any] = {
    "correct_dynamics": True,
    "bulk_p": 1,
    "tik_lam": 1e-2,
    "spatial_method": "tps_rbf",
    "subtract_bulk_before_inversion": True,
}

DEFAULT_CONFIG: dict[str, Any] = json.loads(
    """
{
  "scaffold_mesh_indices": [[21, 21], [0, 0], [0, 21], [0, 42], [21, 0], [21, 42],
                            [42, 0], [42, 21], [42, 42], [31, 10], [10, 31]],
  "scaffold_far_levels_a": [29.0, 24.6, 20.9, 17.8, 15.2, 12.9, 11.0, 9.4, 8.0],
  "scaffold_near_levels_a": [6.5, 4.8, 3.4, 2.2, 1.1, 0.1],
  "n_short_levels": 7,
  "short_z_min_a": 0.1,
  "short_z_top_bounds_a": [4.0, 9.0],
  "short_onset_snr": 1.0,
  "short_level_floor": 0.5,
  "short_min_level_gap_a": 0.15,
  "min_spacing_a": 1.2,
  "coverage_every": 3,
  "contrast_floor": 0.2,
  "spacing_power": 1.35,
  "far_z_min_a": 8.0,
  "min_far_points": 2,
  "settle_tol_a": 0.25,
  "joint_z_min_a": 1.0,
  "delta_bounds_a": [0.5, 25.0],
  "delta_starts_a": [2.0, 4.5, 8.0, 14.0],
  "decay_b1_bounds_inv_a": [0.3, 4.0],
  "decay_b1_init_inv_a": 0.8,
  "decay_ratio_bounds": [1.2, 5.0],
  "decay_ratio_init": 2.0,
  "tilt_ridge": 1e-3,
  "guard_far_chi2_ratio": 1.5,
  "model_rel_err": 0.0,
  "use_trend": true,
  "sweep_mode": "descending",
  "residual_taper_a": 1.5,
  "deconv_n_iter": 10,
  "deconv_damping": 0.75,
  "deconv_tol_hz": 5e-4,
  "default_sigma_df_hz": 0.04,
  "sigma_df_floor_hz": 1e-3,
  "z_internal_n": 290
}
"""
)

_RUNTIME_KEYS = {"sigma_df_fn", "observer_prior"}


class AdaptivePhysicsError(RuntimeError):
    """Contract breach or unidentifiable reconstruction (fail closed)."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def resolve_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge ``config`` over ``DEFAULT_CONFIG``; unknown keys raise. Returns a fresh dict."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    user = dict(config or {})
    unknown = set(user) - set(DEFAULT_CONFIG) - _RUNTIME_KEYS
    if unknown:
        raise AdaptivePhysicsError(f"unknown config keys {sorted(unknown)}")
    cfg.update(user)
    if cfg.get("sigma_df_fn") is not None and not callable(cfg["sigma_df_fn"]):
        raise AdaptivePhysicsError("sigma_df_fn must be callable")
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: Mapping[str, Any]) -> None:
    """Refuse settings that would silently weaken the frozen eligibility rules or the geometry contract."""
    mfp = cfg["min_far_points"]
    if isinstance(mfp, bool) or not isinstance(mfp, int) or mfp < 2:
        raise AdaptivePhysicsError("min_far_points must be an integer >= 2")
    if not float(cfg["far_z_min_a"]) >= 8.0:
        raise AdaptivePhysicsError("far_z_min_a must be >= 8.0 A")
    jz = float(cfg["joint_z_min_a"])
    if not jz >= 0.1:
        raise AdaptivePhysicsError("joint_z_min_a must be >= 0.1 A (values above 29 A select the far-only bulk)")
    if cfg["sweep_mode"] not in ("descending", "zigzag"):
        raise AdaptivePhysicsError("sweep_mode must be 'descending' (default) or 'zigzag' (ablation only)")
    if not float(cfg["residual_taper_a"]) > 0.0:
        raise AdaptivePhysicsError("residual_taper_a must be > 0")
    if not 0.0 < float(cfg["settle_tol_a"]) <= 1.0:
        raise AdaptivePhysicsError("settle_tol_a must be in (0, 1] A")
    for key in ("scaffold_far_levels_a", "scaffold_near_levels_a"):
        if any(not (0.1 <= float(z) <= Z_FAR_A) for z in cfg[key]):
            raise AdaptivePhysicsError(f"{key} must lie in [0.1, 29.0] A")
    if any(float(z) < float(cfg["far_z_min_a"]) for z in cfg["scaffold_far_levels_a"]):
        raise AdaptivePhysicsError("scaffold_far_levels_a must be >= far_z_min_a")
    lo, hi = (float(v) for v in cfg["short_z_top_bounds_a"])
    if not (0.1 < lo <= hi <= Z_FAR_A) or float(cfg["short_z_min_a"]) < 0.1:
        raise AdaptivePhysicsError("short sweep bounds must lie in [0.1, 29.0] A")
    if int(cfg["n_short_levels"]) < 2:
        raise AdaptivePhysicsError("n_short_levels must be >= 2")


def _sigma_fn(cfg: Mapping[str, Any]) -> Callable[[np.ndarray], np.ndarray]:
    fn = cfg.get("sigma_df_fn")
    floor = float(cfg["sigma_df_floor_hz"])
    if fn is None:
        const = float(cfg["default_sigma_df_hz"])
        return lambda z: np.full_like(np.asarray(z, dtype=float), max(const, floor), dtype=float)

    def sig(z: np.ndarray) -> np.ndarray:
        za = np.asarray(z, dtype=float)
        s = np.asarray(fn(za.reshape(-1)), dtype=float).reshape(za.shape)
        s = np.where(np.isfinite(s), s, floor)
        return np.maximum(s, floor)

    return sig


# ---------------------------------------------------------------------------
# Exact finite-amplitude forward operator (32-node Gauss-Chebyshev)
# ---------------------------------------------------------------------------

def _gc_nodes(n_quad: int = N_QUAD) -> np.ndarray:
    return np.cos((np.arange(n_quad) + 0.5) * np.pi / n_quad)


def df_from_force(z_a: np.ndarray, force_fn: Callable[[np.ndarray], np.ndarray],
                  params: ProbeDynamicsParams = ProbeDynamicsParams()) -> np.ndarray:
    """df(z) [Hz] = -f0/(k A) * <F(z + A u) u> over 32 Gauss-Chebyshev nodes; F in eV/A."""
    z = np.asarray(z_a, dtype=float)
    amp_a = params.amplitude_pm * PM_TO_A
    u = _gc_nodes()
    zz = z[..., None] + amp_a * u
    f_n = np.asarray(force_fn(zz), dtype=float) * EV_PER_A_TO_N
    return -params.f0_hz * np.mean(f_n * u, axis=-1) / (params.k_n_per_m * amp_a * A_TO_M)


def bulk_unit_df(z_a: np.ndarray, delta_a: float, params: ProbeDynamicsParams = ProbeDynamicsParams()) -> np.ndarray:
    """df of a unit-C p=1 bulk potential U = -1/(z + delta) (force -1/(z + delta)^2)."""
    return df_from_force(z_a, lambda s: -1.0 / np.power(s + delta_a, 2), params)


def exp_unit_df(z_a: np.ndarray, decay_inv_a: float, params: ProbeDynamicsParams = ProbeDynamicsParams()) -> np.ndarray:
    """df of a unit short-range force F = exp(-b z) (eV/A)."""
    return df_from_force(z_a, lambda s: np.exp(-decay_inv_a * s), params)


def _tilt(x_a: np.ndarray, y_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = BulkVdWModel(p=1, c0=1.0, cx=0.0, cy=0.0, delta_a=1.0)
    return ((np.asarray(x_a, dtype=float) - m.xy_center[0]) / m.xy_scale,
            (np.asarray(y_a, dtype=float) - m.xy_center[1]) / m.xy_scale)


# ---------------------------------------------------------------------------
# Geometry: exact mesh nodes and the dual-set real guard
# ---------------------------------------------------------------------------

def assert_command_allowed(x_a: float, y_a: float) -> None:
    """S1 dual-set real guard (exact mesh node, L-inf rule) on every command; raises, never filters."""
    from mic_agent.afm_3_5_phase2_eval import GuardViolation, assert_real_xy_allowed

    try:
        assert_real_xy_allowed(float(x_a), float(y_a))
    except GuardViolation as exc:
        raise AdaptivePhysicsError(f"real guard refuses ({x_a!r}, {y_a!r}): {exc}") from exc


def assert_full_mesh_allowed() -> int:
    """Every one of the 43 x 43 = 1849 candidate nodes must pass the guard; any refusal raises."""
    mesh = candidate_mesh_43()
    for xv in mesh:
        for yv in mesh:
            assert_command_allowed(float(xv), float(yv))
    return int(mesh.size * mesh.size)


def node_xy(ix: int, iy: int) -> tuple[float, float]:
    mesh = candidate_mesh_43()
    return float(mesh[int(ix)]), float(mesh[int(iy)])


def _nn_tour(idx: Sequence[tuple[int, int]], start: tuple[float, float]) -> list[tuple[int, int]]:
    remaining = list(idx)
    out: list[tuple[int, int]] = []
    cur = start
    while remaining:
        j = min(range(len(remaining)),
                key=lambda k: (math.hypot(node_xy(*remaining[k])[0] - cur[0], node_xy(*remaining[k])[1] - cur[1]), k))
        nxt = remaining.pop(j)
        out.append(nxt)
        cur = node_xy(*nxt)
    return out


def _sweep(levels_desc: Sequence[float], descending: bool) -> list[float]:
    lv = sorted((float(z) for z in levels_desc), reverse=True)
    return lv if descending else lv[::-1]


def _descending_flags(n: int, mode: str, first_descending: bool = True) -> list[bool]:
    """Default ``descending``: every sweep strictly descends. ``zigzag`` alternates (explicit ablation only)."""
    if mode == "descending":
        return [True] * n
    return [(k % 2 == 0) == first_descending for k in range(n)]


def _commands(ix: int, iy: int, zs: Sequence[float]) -> list[dict[str, float]]:
    x, y = node_xy(ix, iy)
    assert_command_allowed(x, y)  # before the command is ever issued
    return [{"x_a": x, "y_a": y, "z_a": float(z), "dwell_s": STEP_DWELL_S} for z in zs]


def scaffold_plan(config: Mapping[str, Any] | None = None) -> tuple[list[tuple[int, int]], list[dict[str, float]]]:
    """Stage-1 site order (mesh indices) and paid commands (descending sweeps by default, from the anchor)."""
    cfg = resolve_config(config)
    idx = [tuple(int(v) for v in p) for p in cfg["scaffold_mesh_indices"]]
    if len(set(idx)) != len(idx):
        raise AdaptivePhysicsError("scaffold sites must be unique")
    order = _nn_tour(idx, (ANCHOR_XYZ[0], ANCHOR_XYZ[1]))
    levels = sorted(set(float(z) for z in cfg["scaffold_far_levels_a"]) |
                    set(float(z) for z in cfg["scaffold_near_levels_a"]), reverse=True)
    cmds: list[dict[str, float]] = []
    flags = _descending_flags(len(order), cfg["sweep_mode"])
    for (ix, iy), desc in zip(order, flags):
        cmds.extend(_commands(ix, iy, _sweep(levels, descending=desc)))
    return order, cmds


# ---------------------------------------------------------------------------
# Sequential dynamics deconvolution by unique site
# ---------------------------------------------------------------------------

def _site_keys(paid: Sequence[ProbeMeasurement]) -> tuple[list[tuple[float, float]], np.ndarray]:
    sites: list[tuple[float, float]] = []
    lookup: dict[tuple[float, float], int] = {}
    sid = np.empty(len(paid), dtype=int)
    for i, o in enumerate(paid):
        key = (float(o.command_x_a), float(o.command_y_a))
        if key not in lookup:
            lookup[key] = len(sites)
            sites.append(key)
        sid[i] = lookup[key]
    return sites, sid


def _unique_z(z: np.ndarray, v: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(z, kind="stable")
    zs, vs = z[order], v[order]
    out_z: list[float] = []
    out_v: list[float] = []
    acc: list[float] = []
    for zi, vi in zip(zs, vs):
        if out_z and zi - out_z[-1] <= tol:
            acc.append(vi)
            out_v[-1] = float(np.mean(acc))
        else:
            out_z.append(float(zi))
            out_v.append(float(vi))
            acc = [vi]
    return np.asarray(out_z), np.asarray(out_v)


def _clamped_interp(z: np.ndarray, v: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    zu, vu = _unique_z(z, v)
    if len(zu) == 1:
        c = float(vu[0])
        return lambda s: np.full_like(np.asarray(s, dtype=float), c)
    p = PchipInterpolator(zu, vu, extrapolate=False)
    lo, hi = float(zu[0]), float(zu[-1])
    return lambda s: np.asarray(p(np.clip(np.asarray(s, dtype=float), lo, hi)), dtype=float)


@dataclass
class DeconvolvedTrace:
    sites: list[tuple[float, float]]
    site_id: np.ndarray          # (n_paid,)
    z_cmd: np.ndarray
    z_act: np.ndarray
    df_obs: np.ndarray
    df_eq: np.ndarray
    current: np.ndarray
    phase_obs: np.ndarray
    phase_pred: np.ndarray
    n_iter_used: int


def deconvolve_trace(obs: Sequence[ProbeMeasurement], params: ProbeDynamicsParams = ProbeDynamicsParams(), *,
                     n_iter: int = 10, damping: float = 0.75, tol_hz: float = 5e-4) -> DeconvolvedTrace:
    """Time-ordered deconvolution of Z settling + PI-PLL over the whole trace (reset first)."""
    if len(obs) < 2:
        raise AdaptivePhysicsError("need the reset plus at least one paid observation")
    reset, paid = obs[0], list(obs[1:])
    sites, sid = _site_keys(paid)
    z_cmd = np.array([o.command_z_a for o in paid], dtype=float)
    dw = np.array([o.dwell_s for o in paid], dtype=float)
    df_obs = np.array([o.frequency_shift_hz for o in paid], dtype=float)
    cur = np.array([o.current_na for o in paid], dtype=float)
    ph = np.array([o.phase_error_rad for o in paid], dtype=float)
    z_act = predict_stage_z_trajectory(z_cmd, dw, z0=float(reset.command_z_a), tau_z_s=params.tau_z_s)
    est = df_obs.copy()
    ph_pred = np.zeros_like(ph)
    used = 0
    members = [np.nonzero(sid == s)[0] for s in range(len(sites))]
    for it in range(max(1, int(n_iter))):
        used = it + 1
        fns = [_clamped_interp(z_act[m], est[m]) for m in members]
        sim = np.empty_like(df_obs)
        u, b, zs = 1.0 + 0j, float(reset.frequency_shift_hz), float(reset.command_z_a)
        for i in range(len(paid)):
            u, b, zs, dd, _, pp = simulate_probe_step(u, b, zs, float(z_cmd[i]), float(dw[i]), fns[sid[i]],
                                                      params, method="exp_midpoint", n_sub=25)
            sim[i] = dd
            ph_pred[i] = pp
        resid = df_obs - sim
        est = est + damping * resid
        if float(np.max(np.abs(resid))) < tol_hz:
            break
    return DeconvolvedTrace(sites, sid, z_cmd, z_act, df_obs, est, cur, ph, ph_pred, used)


# ---------------------------------------------------------------------------
# Pooled far scaffold and joint full-curve bulk + short-range fit (variable projection)
# ---------------------------------------------------------------------------

@dataclass
class BulkFit:
    model: BulkVdWModel
    b1: float
    b2: float
    amps: dict[int, np.ndarray]          # site id -> (a1, a2) for joint-fit sites
    chi2_far: float
    cost: float
    n_points: int
    success: bool


def _plane_design(gd: np.ndarray, tx: np.ndarray, ty: np.ndarray) -> np.ndarray:
    return np.column_stack([gd, gd * tx, gd * ty])


def _lin_solve(a: np.ndarray, y: np.ndarray, w: np.ndarray, ridge_cols: Sequence[int], ridge: float
               ) -> tuple[np.ndarray, np.ndarray]:
    aw = a * w[:, None]
    yw = y * w
    if ridge > 0 and ridge_cols:
        scale = float(np.linalg.norm(aw[:, 0])) if aw.shape[1] else 1.0
        rows = np.zeros((len(ridge_cols), a.shape[1]))
        for r, c in enumerate(ridge_cols):
            rows[r, c] = ridge * max(scale, 1e-12)
        aw = np.vstack([aw, rows])
        yw = np.concatenate([yw, np.zeros(len(ridge_cols))])
    coef, *_ = np.linalg.lstsq(aw, yw, rcond=None)
    return coef, yw - aw @ coef


def _finish_plane(c0: float, cx: float, cy: float, delta: float) -> BulkVdWModel:
    max_tilt = abs(cx) + abs(cy)
    if max_tilt >= 0.85 * c0 and max_tilt > 0 and c0 > 0:
        s = 0.85 * c0 / max_tilt
        cx, cy = cx * s, cy * s
    return BulkVdWModel(p=1, c0=float(max(c0, 1e-8)), cx=float(cx), cy=float(cy), delta_a=float(delta))


def fit_far_bulk(x: np.ndarray, y: np.ndarray, z: np.ndarray, df: np.ndarray, sig: np.ndarray,
                 cfg: Mapping[str, Any], params: ProbeDynamicsParams = ProbeDynamicsParams()) -> BulkFit:
    """Pooled p=1 bulk plane from far points only (VarPro: plane linear, delta nonlinear)."""
    tx, ty = _tilt(x, y)
    w = 1.0 / sig
    lo, hi = (float(v) for v in cfg["delta_bounds_a"])

    def res(theta: np.ndarray) -> np.ndarray:
        a = _plane_design(bulk_unit_df(z, float(theta[0]), params), tx, ty)
        return _lin_solve(a, df, w, [1, 2], float(cfg["tilt_ridge"]))[1]

    best = None
    for d0 in cfg["delta_starts_a"]:
        r = least_squares(res, x0=[float(np.clip(d0, lo, hi))], bounds=([lo], [hi]), max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
    delta = float(best.x[0])
    a = _plane_design(bulk_unit_df(z, delta, params), tx, ty)
    coef, rr = _lin_solve(a, df, w, [1, 2], float(cfg["tilt_ridge"]))
    chi2 = float(np.mean(rr[: len(z)] ** 2))
    return BulkFit(_finish_plane(*map(float, coef), delta), float("nan"), float("nan"), {}, chi2,
                   float(best.cost), int(len(z)), bool(best.success))


def fit_joint_bulk(x: np.ndarray, y: np.ndarray, z: np.ndarray, df: np.ndarray, sig: np.ndarray,
                   site: np.ndarray, far_mask: np.ndarray, cfg: Mapping[str, Any], delta_seed: float,
                   params: ProbeDynamicsParams = ProbeDynamicsParams()) -> BulkFit:
    """Joint pooled bulk plane + per-site two-exponential short-range force over full settled curves.

    Linear (profiled): C0, Cx, Cy and (a1_s, a2_s) per site. Nonlinear: delta, b1, rho (b2 = rho * b1)."""
    tx, ty = _tilt(x, y)
    w = 1.0 / sig
    usites = np.unique(site)
    pos = {int(s): k for k, s in enumerate(usites)}
    col = np.array([pos[int(s)] for s in site], dtype=int)
    n_s = len(usites)
    ridge = float(cfg["tilt_ridge"])

    def design(theta: np.ndarray) -> np.ndarray:
        delta, b1, rho = (float(v) for v in theta)
        a = np.zeros((len(z), 3 + 2 * n_s))
        a[:, :3] = _plane_design(bulk_unit_df(z, delta, params), tx, ty)
        h1 = exp_unit_df(z, b1, params)
        h2 = exp_unit_df(z, b1 * rho, params)
        rows = np.arange(len(z))
        a[rows, 3 + 2 * col] = h1
        a[rows, 4 + 2 * col] = h2
        return a

    def res(theta: np.ndarray) -> np.ndarray:
        return _lin_solve(design(theta), df, w, [1, 2], ridge)[1]

    dlo, dhi = (float(v) for v in cfg["delta_bounds_a"])
    blo, bhi = (float(v) for v in cfg["decay_b1_bounds_inv_a"])
    rlo, rhi = (float(v) for v in cfg["decay_ratio_bounds"])
    starts = [float(delta_seed)] + [float(d) for d in cfg["delta_starts_a"]]
    b_init = float(np.clip(cfg["decay_b1_init_inv_a"], blo, bhi))
    r_init = float(np.clip(cfg["decay_ratio_init"], rlo, rhi))
    best = None
    for d0 in starts:
        x0 = [float(np.clip(d0, dlo, dhi)), b_init, r_init]
        r = least_squares(res, x0=x0, bounds=([dlo, blo, rlo], [dhi, bhi, rhi]), max_nfev=200, x_scale=[1.0, 0.1, 0.3])
        if best is None or r.cost < best.cost:
            best = r
    theta = best.x
    coef, rr = _lin_solve(design(theta), df, w, [1, 2], ridge)
    rr = rr[: len(z)]
    chi2_far = float(np.mean(rr[far_mask] ** 2)) if np.any(far_mask) else float("nan")
    amps = {int(s): coef[3 + 2 * k: 5 + 2 * k].copy() for s, k in pos.items()}
    return BulkFit(_finish_plane(float(coef[0]), float(coef[1]), float(coef[2]), float(theta[0])),
                   float(theta[1]), float(theta[1] * theta[2]), amps, chi2_far, float(best.cost), int(len(z)),
                   bool(best.success))


@dataclass
class PooledFit:
    bulk: BulkVdWModel
    b1: float | None
    b2: float | None
    amps: dict[int, np.ndarray]
    info: dict[str, Any]


def pooled_fit(tr: DeconvolvedTrace, cfg: Mapping[str, Any], params: ProbeDynamicsParams = ProbeDynamicsParams()
               ) -> PooledFit:
    """Eligibility, far scaffold, joint fit and the far-chi2 robustness monitor."""
    sig_fn = _sigma_fn(cfg)
    settled = np.abs(tr.z_act - tr.z_cmd) <= float(cfg["settle_tol_a"])
    far = settled & (tr.z_act >= float(cfg["far_z_min_a"]))
    n_far = np.bincount(tr.site_id, weights=far.astype(float), minlength=len(tr.sites))
    eligible = np.nonzero(n_far >= int(cfg["min_far_points"]))[0]
    excluded = [int(s) for s in range(len(tr.sites)) if s not in set(eligible.tolist())]
    if eligible.size == 0:
        raise AdaptivePhysicsError("no column has >= min_far_points settled far points: pooled bulk unidentifiable")
    in_el = np.isin(tr.site_id, eligible)
    xs = np.array([tr.sites[s][0] for s in tr.site_id])
    ys = np.array([tr.sites[s][1] for s in tr.site_id])
    fm = far & in_el
    far_fit = fit_far_bulk(xs[fm], ys[fm], tr.z_act[fm], tr.df_eq[fm], sig_fn(tr.z_act[fm]), cfg, params)
    info: dict[str, Any] = {
        "n_sites": len(tr.sites),
        "eligible_sites": [int(s) for s in eligible],
        "excluded_sites": excluded,
        "n_far_points": int(np.sum(fm)),
        "far_only": {"c0": far_fit.model.c0, "cx": far_fit.model.cx, "cy": far_fit.model.cy,
                     "delta_a": far_fit.model.delta_a, "chi2_far": far_fit.chi2_far, "success": far_fit.success},
        "deconv_iterations": tr.n_iter_used,
    }
    jm = settled & in_el & (tr.z_act >= float(cfg["joint_z_min_a"]))
    joint = None
    if np.sum(jm) >= 3 + 2 * eligible.size + 1:
        sig_j = np.hypot(sig_fn(tr.z_act[jm]), float(cfg["model_rel_err"]) * np.abs(tr.df_eq[jm]))
        joint = fit_joint_bulk(xs[jm], ys[jm], tr.z_act[jm], tr.df_eq[jm], sig_j, tr.site_id[jm],
                               tr.z_act[jm] >= float(cfg["far_z_min_a"]), cfg, far_fit.model.delta_a, params)
        info["joint"] = {"c0": joint.model.c0, "cx": joint.model.cx, "cy": joint.model.cy,
                         "delta_a": joint.model.delta_a, "b1_inv_a": joint.b1, "b2_inv_a": joint.b2,
                         "chi2_far": joint.chi2_far, "n_points": joint.n_points, "success": joint.success}
    use_joint = (joint is not None and math.isfinite(joint.chi2_far) and
                 joint.chi2_far <= float(cfg["guard_far_chi2_ratio"]) * far_fit.chi2_far + 1.0)
    if use_joint:
        info["bulk_source"] = "joint"
        return PooledFit(joint.model, joint.b1, joint.b2, joint.amps, info)
    info["bulk_source"] = "far_only_guard" if joint is not None else "far_only_insufficient_joint_points"
    return PooledFit(far_fit.model, joint.b1 if joint else None, joint.b2 if joint else None, {}, info)


# ---------------------------------------------------------------------------
# Reconstruction object
# ---------------------------------------------------------------------------

def _lateral(xy: np.ndarray, vals: np.ndarray, qxy: np.ndarray) -> np.ndarray:
    """Thin-plate-spline RBF (smoothing 1e-6, as the frozen baseline); constant mean below 3 sites."""
    if len(xy) >= 3:
        try:
            rbf = RBFInterpolator(xy, vals, kernel="thin_plate_spline", smoothing=1e-6)
            return np.asarray(rbf(qxy), dtype=float)
        except (np.linalg.LinAlgError, ValueError):
            pass
    return np.repeat(np.mean(vals, axis=0, keepdims=True), len(qxy), axis=0)


def _interp_rows(z_grid: np.ndarray, rows: np.ndarray, z_q: np.ndarray) -> np.ndarray:
    if z_q.shape == z_grid.shape and np.array_equal(z_q, z_grid):
        return rows
    return np.stack([np.interp(z_q, z_grid, r) for r in rows]) if len(rows) else np.zeros((0, len(z_q)))


@dataclass
class AdaptivePhysicsReconstruction:
    columns: list[DeconvolvedColumn]
    bulk_model: BulkVdWModel
    z_grid_a: np.ndarray
    col_u_apex_ev: np.ndarray
    col_f_apex_ev_a: np.ndarray
    col_df_sr_hz: np.ndarray
    col_current_na: np.ndarray
    diagnostics: list[InversionDiagnostic]
    site_obs_indices: list[list[int]]
    fit_info: dict[str, Any] = field(default_factory=dict)
    params: ProbeDynamicsParams = ProbeDynamicsParams()
    spatial_method: str = "tps_rbf"
    inversion_method: str = "tikhonov"
    bulk_p: int = 1

    def _xy(self) -> np.ndarray:
        return np.array([(c.x_a, c.y_a) for c in self.columns], dtype=float)

    @staticmethod
    def _q(query_xy: np.ndarray) -> np.ndarray:
        q = np.asarray(query_xy, dtype=float)
        if q.ndim != 2 or q.shape[1] != 2:
            raise ValueError("query_xy must have shape (M, 2)")
        return q

    def predict_potentials(self, query_xy: np.ndarray, z_query_a: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """(M, L) u_total_ev, u_apex_ev, u_bulk_ev, far-zero gauged at exactly 29.0 A for any z subset."""
        q = self._q(query_xy)
        z = self.z_grid_a if z_query_a is None else np.asarray(z_query_a, dtype=float).reshape(-1)
        apex_grid = _lateral(self._xy(), self.col_u_apex_ev, q)
        apex_grid = apex_grid - apex_grid[:, -1:]  # grid ends at exactly 29.0 A
        u_apex = _interp_rows(self.z_grid_a, apex_grid, z)
        u_bulk = self.bulk_model.potential_ev(q[:, 0:1], q[:, 1:2], z[None, :], z_far_a=Z_FAR_A)
        return {"u_total_ev": u_apex + u_bulk, "u_apex_ev": u_apex, "u_bulk_ev": np.asarray(u_bulk, dtype=float)}

    def predict_observables(self, query_xy: np.ndarray, z_query_a: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """(M, L) clean equilibrium df_hz (analytic bulk + lateral short-range) and current_na."""
        q = self._q(query_xy)
        z = self.z_grid_a if z_query_a is None else np.asarray(z_query_a, dtype=float).reshape(-1)
        xy = self._xy()
        df_sr = _interp_rows(self.z_grid_a, _lateral(xy, self.col_df_sr_hz, q), z)
        p = self.params
        df_bulk = self.bulk_model.df_hz(q[:, 0:1], q[:, 1:2], z[None, :], k_n_per_m=p.k_n_per_m, f0_hz=p.f0_hz,
                                        amplitude_pm=p.amplitude_pm)
        i_scale = 1e-3
        log_i = _lateral(xy, np.log1p(np.maximum(self.col_current_na, 0.0) / i_scale), q)
        cur = _interp_rows(self.z_grid_a, np.maximum(np.expm1(log_i) * i_scale, 0.0), z)
        return {"df_hz": df_sr + df_bulk, "current_na": np.maximum(cur, 0.0)}


def _trend_force(a: np.ndarray, b1: float, b2: float) -> Callable[[np.ndarray], np.ndarray]:
    return lambda s: a[0] * np.exp(-b1 * np.asarray(s, dtype=float)) + a[1] * np.exp(-b2 * np.asarray(s, dtype=float))


def _trend_potential(z: np.ndarray, a: np.ndarray, b1: float, b2: float) -> np.ndarray:
    """U(z) = int_z^29 F dz' for F = a1 e^{-b1 z} + a2 e^{-b2 z} (gauge 0 at 29 A)."""
    def prim(s):
        return a[0] / b1 * np.exp(-b1 * s) + a[1] / b2 * np.exp(-b2 * s)
    return prim(np.asarray(z, dtype=float)) - prim(Z_FAR_A)


def residual_continuation_knots(zu: np.ndarray, ru: np.ndarray, taper_a: float, z_lo: float = 0.1,
                                z_hi: float = Z_FAR_A, eps_a: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Explicit knots so the frozen Makima blend inside ``invert_tikhonov_matrix`` never extrapolates.

    The residual (``df_eq - df_bulk - trend``) is only known on ``[min zu, max zu]``. Below support it is held
    constant at the lowest measured value (no polynomial continuation towards contact); above support it is held
    for ``eps_a`` and then ramped linearly to exactly zero over ``taper_a`` A and kept at zero up to ``z_hi``
    (the short-range residual must vanish in the far field; bulk and the analytic trend carry the physics there).
    Knot values are bounded by the two edge values, so the dense curve outside support stays within them (up to
    Makima's local cubic between monotone knots). Knots always span ``[z_lo, z_hi]``. Works for a single point.
    """
    z = np.asarray(zu, dtype=float)
    r = np.asarray(ru, dtype=float)
    if z.size == 0 or z.size != r.size or not np.all(np.diff(z) > 0):
        raise AdaptivePhysicsError("residual knots need strictly increasing, non-empty support")
    kz, kr = list(z), list(r)
    zmin, zmax, r0, r1 = float(z[0]), float(z[-1]), float(r[0]), float(r[-1])
    if zmin > z_lo + 1e-9:
        lead = []
        if zmin - z_lo > 2.0 * eps_a:
            lead.append(zmin - eps_a)
        lead.insert(0, z_lo)
        kz = lead + kz
        kr = [r0] * len(lead) + kr
    if zmax < z_hi - 1e-9:
        z_end = min(zmax + taper_a, z_hi)
        tail_z: list[float] = []
        tail_r: list[float] = []
        if z_end - zmax > 2.0 * eps_a:
            tail_z.append(zmax + eps_a)
            tail_r.append(r1)
            z_mid = 0.5 * (zmax + eps_a + z_end)
            tail_z.append(z_mid)
            tail_r.append(r1 * (z_end - z_mid) / (z_end - zmax - eps_a))
        tail_z.append(z_end)
        tail_r.append(0.0)
        if z_hi - z_end > 2.0 * eps_a:
            tail_z += [z_end + eps_a, z_hi]
            tail_r += [0.0, 0.0]
        elif z_hi > z_end + 1e-9:
            tail_z.append(z_hi)
            tail_r.append(0.0)
        kz += tail_z
        kr += tail_r
    kz_a, kr_a = np.asarray(kz, dtype=float), np.asarray(kr, dtype=float)
    if not (np.all(np.diff(kz_a) > 0) and kz_a[0] <= z_lo + 1e-12 and kz_a[-1] >= z_hi - 1e-12):
        raise AdaptivePhysicsError("residual continuation knots do not span the output grid")
    return kz_a, kr_a


def invert_residual_tikhonov(kz: np.ndarray, kr: np.ndarray, z_grid: np.ndarray,
                             params: ProbeDynamicsParams = ProbeDynamicsParams()):
    """Frozen ``invert_tikhonov_matrix`` (lam = 1e-2, zero far tail, 4.5..9 A taper) on spanning knots only."""
    if kz[0] > z_grid[0] + 1e-12 or kz[-1] < z_grid[-1] - 1e-12:
        raise AdaptivePhysicsError("refusing a Tikhonov inversion that would extrapolate outside its knots")
    zero_far = lambda s: np.zeros_like(np.asarray(s, dtype=float))
    return invert_tikhonov_matrix(kz, kr, k_n_per_m=params.k_n_per_m, f0_hz=params.f0_hz,
                                  amplitude_pm=params.amplitude_pm, z_out_a=z_grid, lam=SHARED_DEFAULTS["tik_lam"],
                                  far_fn=zero_far, far_force_tail_a=0.0, z_blend_lo=4.5, z_blend_hi=9.0)


def reconstruct(obs: Sequence[ProbeMeasurement], *, config: Mapping[str, Any] | None = None
                ) -> AdaptivePhysicsReconstruction:
    """Full reconstruction from reset + any number of paid observations (any whole-column prefix)."""
    cfg = resolve_config(config)
    params = ProbeDynamicsParams()
    tr = deconvolve_trace(obs, params, n_iter=int(cfg["deconv_n_iter"]), damping=float(cfg["deconv_damping"]),
                          tol_hz=float(cfg["deconv_tol_hz"]))
    pf = pooled_fit(tr, cfg, params)
    sig_fn = _sigma_fn(cfg)
    z_grid = np.linspace(0.1, Z_FAR_A, int(cfg["z_internal_n"]))
    settled = np.abs(tr.z_act - tr.z_cmd) <= float(cfg["settle_tol_a"])
    use_trend = bool(cfg["use_trend"]) and pf.b1 is not None
    n = len(tr.sites)
    u_apex = np.empty((n, z_grid.size))
    f_apex = np.empty((n, z_grid.size))
    df_sr_d = np.empty((n, z_grid.size))
    cur_d = np.empty((n, z_grid.size))
    cols: list[DeconvolvedColumn] = []
    diags: list[InversionDiagnostic] = []
    site_idx: list[list[int]] = []
    trend_src: list[str] = []
    supports: list[list[float]] = []
    for s, (xs, ys) in enumerate(tr.sites):
        m = np.nonzero(tr.site_id == s)[0]
        site_idx.append([int(i) + 1 for i in m])
        za, dfe = tr.z_act[m], tr.df_eq[m]
        df_bulk = pf.bulk.df_hz(xs, ys, za, k_n_per_m=params.k_n_per_m, f0_hz=params.f0_hz,
                                amplitude_pm=params.amplitude_pm)
        sr = dfe - df_bulk
        amp = np.zeros(2)
        src = "none"
        if use_trend:
            if s in pf.amps:
                amp, src = pf.amps[s], "joint"
            else:
                sel = settled[m] & (za >= float(cfg["joint_z_min_a"]))
                if np.sum(sel) >= 3:
                    a = np.column_stack([exp_unit_df(za[sel], pf.b1, params), exp_unit_df(za[sel], pf.b2, params)])
                    w = 1.0 / sig_fn(za[sel])
                    amp, *_ = np.linalg.lstsq(a * w[:, None], sr[sel] * w, rcond=None)
                    src = "local"
        trend_src.append(src)
        if src != "none":
            ffn = _trend_force(amp, pf.b1, pf.b2)
            tr_df_pts = df_from_force(za, ffn, params)
            tr_df_grid = df_from_force(z_grid, ffn, params)
            tr_f = ffn(z_grid)
            tr_u = _trend_potential(z_grid, amp, pf.b1, pf.b2)
        else:
            tr_df_pts = np.zeros_like(za)
            tr_df_grid = tr_f = tr_u = np.zeros_like(z_grid)
        zu, ru = _unique_z(za, sr - tr_df_pts)
        kz, kr = residual_continuation_knots(zu, ru, float(cfg["residual_taper_a"]), float(z_grid[0]),
                                             float(z_grid[-1]))
        supports.append([float(zu[0]), float(zu[-1])])
        inv = invert_residual_tikhonov(kz, kr, z_grid, params)
        r_u, r_f, r_df = inv.potential_ev - inv.potential_ev[-1], inv.force_ev_per_a, inv.df_dense_hz
        u_apex[s] = (r_u + tr_u) - (r_u + tr_u)[-1]
        f_apex[s] = r_f + tr_f
        df_sr_d[s] = r_df + tr_df_grid
        f_tot = f_apex[s] + pf.bulk.force_ev_per_a(xs, ys, z_grid)
        df_tot = df_sr_d[s] + pf.bulk.df_hz(xs, ys, z_grid, k_n_per_m=params.k_n_per_m, f0_hz=params.f0_hz,
                                            amplitude_pm=params.amplitude_pm)
        diags.append(inflection_point_diagnostic(z_grid, df_tot, za, f_tot, k_n_per_m=params.k_n_per_m))
        zc, ic = _unique_z(za, np.maximum(tr.current[m], 0.0))
        cur_d[s] = np.maximum(_clamped_interp(zc, ic)(z_grid), 0.0)
        cols.append(DeconvolvedColumn(
            x_a=xs, y_a=ys, z_cmd_a=tr.z_cmd[m].copy(), z_act_a=za.copy(), df_obs_hz=tr.df_obs[m].copy(),
            df_eq_hz=dfe.copy(), current_na=tr.current[m].copy(), phase_obs_rad=tr.phase_obs[m].copy(),
            phase_pred_rad=tr.phase_pred[m].copy(),
            phase_residual_rms_rad=float(np.sqrt(np.mean((tr.phase_obs[m] - tr.phase_pred[m]) ** 2)))))
    info = dict(pf.info)
    info["trend_source"] = trend_src
    info["residual_support_a"] = supports
    info["use_trend"] = use_trend
    info["bulk_model"] = {"c0": pf.bulk.c0, "cx": pf.bulk.cx, "cy": pf.bulk.cy, "delta_a": pf.bulk.delta_a, "p": 1}
    return AdaptivePhysicsReconstruction(cols, pf.bulk, z_grid, u_apex, f_apex, df_sr_d, cur_d, diags, site_idx,
                                         info, params)


# ---------------------------------------------------------------------------
# Stage-2 adaptation (observation-only)
# ---------------------------------------------------------------------------

def short_levels_from_fit(tr: DeconvolvedTrace, pf: PooledFit, cfg: Mapping[str, Any],
                          params: ProbeDynamicsParams = ProbeDynamicsParams()) -> tuple[list[float], dict[str, Any]]:
    """Adaptive descending Z levels on [short_z_min_a, z_top] from the pooled observed short-range trend."""
    zmin = float(cfg["short_z_min_a"])
    lo, hi = (float(v) for v in cfg["short_z_top_bounds_a"])
    n = int(cfg["n_short_levels"])
    zz = np.linspace(zmin, hi, 400)
    info: dict[str, Any] = {}
    if pf.b1 is None or not pf.amps:
        z_top = hi
        lv = zmin + (z_top - zmin) * (1.0 - np.linspace(0.0, 1.0, n)) ** 3
        info["short_level_source"] = "cubic_fallback"
        return sorted((float(v) for v in lv), reverse=True), info
    curves = np.array([df_from_force(zz, _trend_force(a, pf.b1, pf.b2), params) for a in pf.amps.values()])
    trend = np.median(curves, axis=0)
    sig = _sigma_fn(cfg)(zz)
    above = np.nonzero(np.abs(trend) >= float(cfg["short_onset_snr"]) * sig)[0]
    z_on = float(zz[above[-1]]) if above.size else lo
    z_top = float(np.clip(z_on, lo, hi))
    keep = zz <= z_top
    zk = zz[keep]
    dens = np.sqrt(np.abs(np.gradient(trend[keep], zk)) / sig[keep])
    dens = dens / max(float(np.mean(dens)), 1e-12) + float(cfg["short_level_floor"])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(zk))])
    cum /= cum[-1]
    lv = np.interp(np.linspace(0.0, 1.0, n), cum, zk)
    lv[0], lv[-1] = zmin, z_top
    gap = float(cfg["short_min_level_gap_a"])
    for k in range(1, n):  # enforce a minimum spacing, pushing upward, never above z_top
        lv[k] = max(lv[k], lv[k - 1] + gap)
    if lv[-1] > z_top + 1e-12:
        lv = np.linspace(zmin, z_top, n)
    info.update({"short_level_source": "trend", "z_onset_a": z_on, "z_top_a": z_top})
    return sorted((round(float(v), 6) for v in lv), reverse=True), info


def select_short_sites(tr: DeconvolvedTrace, pf: PooledFit, n_select: int, z_top: float, cfg: Mapping[str, Any],
                       params: ProbeDynamicsParams = ProbeDynamicsParams()) -> list[tuple[int, int]]:
    """Greedy maximin over allowed mesh nodes weighted by observed short-range and log-current contrast."""
    mesh = candidate_mesh_43()
    n = mesh.size
    gi, gj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    cand_idx = np.column_stack([gi.ravel(), gj.ravel()])
    cand_xy = np.column_stack([mesh[cand_idx[:, 0]], mesh[cand_idx[:, 1]]])
    visited = np.array(tr.sites, dtype=float)
    feat_sr, feat_i = [], []
    for s, (xs, ys) in enumerate(tr.sites):
        m = tr.site_id == s
        za = tr.z_act[m]
        sr = tr.df_eq[m] - pf.bulk.df_hz(xs, ys, za, k_n_per_m=params.k_n_per_m, f0_hz=params.f0_hz,
                                         amplitude_pm=params.amplitude_pm)
        near = za <= z_top
        feat_sr.append(float(np.min(sr[near])) if np.any(near) else 0.0)
        feat_i.append(math.log1p(max(float(tr.current[m][int(np.argmin(za))]), 0.0) / 0.002))

    step = float(mesh[1] - mesh[0])

    def grad_norm(vals: list[float]) -> np.ndarray:
        v = np.asarray(vals, dtype=float)
        if len(v) < 3 or float(np.ptp(v)) < 1e-12:
            return np.zeros(n * n)
        g = _lateral(visited, v[:, None], cand_xy)[:, 0].reshape(n, n)
        gx, gy = np.gradient(g, step, step)
        mag = np.hypot(gx, gy).ravel()
        return mag / (float(np.max(mag)) + 1e-12)

    contrast = float(cfg["contrast_floor"]) + 0.6 * grad_norm(feat_sr) + 0.4 * grad_norm(feat_i)
    taken = {(float(x), float(y)) for x, y in tr.sites}
    free = np.array([(float(x), float(y)) not in taken for x, y in cand_xy])
    sel_xy = [tuple(p) for p in visited]
    chosen: list[tuple[int, int]] = []
    every = int(cfg["coverage_every"])
    for k in range(n_select):
        sa = np.asarray(sel_xy, dtype=float)
        d = np.sqrt(np.min((cand_xy[:, None, 0] - sa[None, :, 0]) ** 2 + (cand_xy[:, None, 1] - sa[None, :, 1]) ** 2,
                           axis=1))
        elig = free & (d >= float(cfg["min_spacing_a"]))
        if not np.any(elig):
            elig = free & (d > 1e-9)
        if not np.any(elig):
            raise AdaptivePhysicsError("no free allowed mesh node left")
        if every > 0 and (k + 1) % every == 0:
            score = np.where(elig, d, -1.0)
        else:
            dn = d / (float(np.max(d[elig])) + 1e-12)
            score = np.where(elig, contrast * dn ** float(cfg["spacing_power"]), -1.0)
        b = int(np.argmax(score))
        chosen.append((int(cand_idx[b, 0]), int(cand_idx[b, 1])))
        sel_xy.append((float(cand_xy[b, 0]), float(cand_xy[b, 1])))
        free[b] = False
    return chosen


def stage2_plan(obs: Sequence[ProbeMeasurement], n_steps: int, cfg: Mapping[str, Any]
                ) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Plan the remaining ``n_steps`` paid commands from stage-1 observations only."""
    params = ProbeDynamicsParams()
    tr = deconvolve_trace(obs, params, n_iter=int(cfg["deconv_n_iter"]), damping=float(cfg["deconv_damping"]),
                          tol_hz=float(cfg["deconv_tol_hz"]))
    pf = pooled_fit(tr, cfg, params)
    levels, info = short_levels_from_fit(tr, pf, cfg, params)
    n_lv = len(levels)
    n_cols = n_steps // n_lv
    extra = n_steps - n_cols * n_lv
    if n_cols < 1:
        raise AdaptivePhysicsError("remaining budget smaller than one short sweep")
    z_top = max(levels)
    sites = select_short_sites(tr, pf, n_cols, z_top, cfg, params)
    last = obs[-1]
    sites = _nn_tour(sites, (float(last.command_x_a), float(last.command_y_a)))
    z_prev = float(last.command_z_a)
    # zigzag ablation only: start at the end of the range nearest the last commanded Z.
    flags = _descending_flags(len(sites), cfg["sweep_mode"],
                              first_descending=abs(z_prev - levels[0]) <= abs(z_prev - levels[-1]))
    cmds: list[dict[str, float]] = []
    for k, (ix, iy) in enumerate(sites):
        lv = list(levels)
        if k < extra:  # spread any remainder as one extra mid level in the first columns
            mids = 0.5 * (np.asarray(lv[:-1]) + np.asarray(lv[1:]))
            gaps = -np.diff(lv)
            lv = sorted(lv + [float(mids[int(np.argmax(gaps))])], reverse=True)
        cmds.extend(_commands(ix, iy, _sweep(lv, flags[k])))
    info.update({"short_levels_a": levels, "n_short_sites": n_cols, "short_sites": [list(p) for p in sites],
                 "stage1_bulk_source": pf.info["bulk_source"]})
    return cmds, info


# ---------------------------------------------------------------------------
# Policy entry point
# ---------------------------------------------------------------------------

def execute(arm: str, reset: ProbeMeasurement, measure: Callable[[list[dict[str, float]]], list[ProbeMeasurement]],
            *, strategy_seed: int | None = None, config: Mapping[str, Any] | None = None
            ) -> tuple[list[ProbeMeasurement], list[float], AdaptivePhysicsReconstruction]:
    """Run the two-stage adaptive-Z schedule (exactly 256 x 50 ms after the given reset) and reconstruct."""
    from mic_agent import afm_3_5_phase2_runner as rn

    if arm != ARM_NAME:
        raise AdaptivePhysicsError(f"this module implements only {ARM_NAME!r}")
    if strategy_seed is not None:
        raise AdaptivePhysicsError("strategy_seed is refused (deterministic arm)")
    cfg = resolve_config(config)
    observer = rn.NominalEIGObserver(sigma_df_fn=cfg.get("sigma_df_fn"), prior=cfg.get("observer_prior"))
    obs: list[ProbeMeasurement] = [reset]
    eig: list[float] = []

    def paid(batch: list[dict[str, float]]) -> None:
        if len(eig) + len(batch) > PAID_STEPS:
            raise AdaptivePhysicsError("schedule exceeds 256 paid steps")
        eig.extend(observer.commit(batch))  # pre-measure, command locations only
        got = list(measure(batch))
        if len(got) != len(batch):
            raise AdaptivePhysicsError("measure returned a different number of observations")
        obs.extend(got)

    _, s1 = scaffold_plan(cfg)
    paid(s1)
    s2, plan_info = stage2_plan(obs, PAID_STEPS - len(s1), cfg)
    paid(s2)
    if len(obs) != PAID_STEPS + 1 or len(eig) != PAID_STEPS:
        raise AdaptivePhysicsError("schedule did not spend exactly 256 paid steps")
    recon = reconstruct(obs, config=cfg)
    recon.fit_info["schedule"] = {"stage1_steps": len(s1), "stage2_steps": len(s2), **plan_info}
    return obs, eig, recon
