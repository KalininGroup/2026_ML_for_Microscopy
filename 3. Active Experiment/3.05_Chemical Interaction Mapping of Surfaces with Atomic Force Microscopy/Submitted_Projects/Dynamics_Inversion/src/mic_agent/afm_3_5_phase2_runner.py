# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 (S2) fixed-baseline runner, nominal pre-measure EIG observer and P-2 leak precheck.

Scope (``bench/AFM_3_5_PROTOCOL.md`` sections 1, 3, 4 and ``bench/study_card_3_5.json``): this module runs
policies against the S1 isolated evaluator (:class:`mic_agent.afm_3_5_phase2_eval.EvaluatorClient`). It never
touches the frozen baseline module, never sees hidden truth and never scores inside a policy.

Policy interface (all arms, fixed and future)
--------------------------------------------
``execute(arm, reset, measure, *, strategy_seed=None, config=None) -> (obs, eig, recon)``

* ``reset`` is the single unpaid anchor :class:`ProbeMeasurement` (already taken by the runner).
* ``measure(batch)`` takes a list of command dicts with keys ``x_a, y_a, z_a, dwell_s`` (exactly as built by
  ``afm_3_5_baseline.make_schedule_from_sites``) and returns ``list[ProbeMeasurement]`` for that paid batch only.
* The policy owns ``obs = [reset]`` and extends it chronologically; exactly 256 paid steps of 0.05 s each.
* ``eig`` holds 256 finite, non-negative ``predicted_eig_per_s`` values in nat/s, one per paid step, computed by
  :class:`NominalEIGObserver` BEFORE the step's batch is measured (it conditions on command locations only, so it
  never uses a measured value, the target or any hidden field).
* ``recon`` implements ``predict_potentials(query_xy, z_query_a)`` -> dict of (M, L) arrays with ``u_total_ev``,
  ``u_apex_ev``, ``u_bulk_ev`` (optional ``sigma_total_ev``, ``sigma_apex_ev``) and
  ``predict_observables(query_xy, z_query_a)`` -> ``df_hz``, ``current_na``; ``recon.columns`` carries
  ``phase_residual_rms_rad`` and the sampled sites.
* ``strategy_seed`` is used only by ``random_16_tik`` and must equal ``10000 + case_seed``.
* No case id, split, condition or hidden input reaches a policy.

The four fixed registered arms use the frozen shared defaults (protocol 3.1): ``correct_dynamics=True``,
``nominal_params=ProbeDynamicsParams()`` (f0 28520 Hz, A 40 pm, k 2080 N/m, Q 3000, tau_z 0.015 s, PLL 8 / 300),
``bulk_p=1``, ``spatial_method="tps_rbf"``, ``subtract_bulk_before_inversion=True``, ``tik_lam=1e-2`` and the
16 descending cubic Z levels. ``uniform_4x4_sj`` uses ``inversion_method="sader_jarvis"``. The contenders
``adaptive_z_physics`` and ``physics_gp_adaptive_z`` are lazy-imported from ``.afm_3_5_adaptive_physics`` and
``.afm_3_5_adaptive_gp`` (``execute`` with the same signature); they are never imported at module level.

Scoring is evaluator-side and lazy: ``.afm_3_5_phase2_score.score_dev(case_seed, condition, obs, recon)`` ->
JSON-ready dict with at least ``total_nrmse``, ``apex_nrmse``, ``bulk_nrmse``. It is called only after the
evaluator episode is closed.

Dev-only CLI (coordinator runs it, only after C-1 is confirmed)::

    source ~/.venvs/mic_hackathon_3/bin/activate
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/src"
    python scripts/run_afm_3_5_phase2_dev.py --baseline \\
        --traces-dir runs/afm_3_5_phase2_dev/traces_<stamp> \\
        --out bench/results/<new-dir>

It runs ``design_dev`` seeds 10..19 only, conditions ``noisy`` and ``clean``, all four fixed arms.

Public trace JSON (one file per episode, ``<traces_dir>/<arm>__<condition>__<case_seed>.json``, git-ignored)::

    {"arm": str, "condition": str, "case_seed": int,                   # exactly these six keys
     "obs": [asdict(ProbeMeasurement) for reset + 256 paid steps],      # 257 rows, public fields only
     "predicted_eig_per_s": [256 floats, nat/s],
     "metrics": {...}}                                                  # score_dev output + runner metrics

Tracked summary (``<out>/summary.json``): run log (command, commit, versions, observer config hash), per-episode
records ``{arm, case_seed, condition, metrics:{total_nrmse, apex_nrmse, bulk_nrmse, static_ok, dynamic_ok,
force_ok, ...}, failed, error, timing}``, paired metrics vs ``uniform_4x4_tik`` and the P-2 result. It contains
no observation stream, no seed stream and no secret.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mic_agent.afm_3_5_baseline import (
    ANCHOR_XYZ,
    ProbeDynamicsParams,
    ProbeMeasurement,
    coarse_stage1_sites,
    deconvolve_sequence_dynamics,
    descending_cubic_z_levels,
    make_schedule_from_sites,
    random_16_sites,
    reconstruct_3d_potentials,
    select_coarse_to_fine_stage2_sites,
    uniform_4x4_sites,
)

RUNNER_VERSION = "mic_3_5_phase2_runner/1"
TRACE_KEYS = frozenset({"arm", "condition", "case_seed", "obs", "predicted_eig_per_s", "metrics"})
SUMMARY_SCHEMA = "mic_3_5_phase2_summary/1"

PAID_STEPS = 256
STEP_DWELL_S = 0.05
DWELL_TOL_S = 1e-9
TOTAL_DWELL_S = 12.8
TOTAL_TOL_S = 1e-6
RANDOM_SEED_OFFSET = 10000

FIXED_ARMS = ("uniform_4x4_tik", "uniform_4x4_sj", "random_16_tik", "coarse_to_fine_physics")
CONTENDER_MODULES = {
    "adaptive_z_physics": "mic_agent.afm_3_5_adaptive_physics",
    "physics_gp_adaptive_z": "mic_agent.afm_3_5_adaptive_gp",
}
ALL_ARMS = FIXED_ARMS + tuple(CONTENDER_MODULES)
REFERENCE_ARM = "uniform_4x4_tik"
SCORE_MODULE = "mic_agent.afm_3_5_phase2_score"

DEV_SPLIT = "design_dev"
DEV_SEEDS = tuple(range(10, 20))
DEV_CONDITIONS = ("noisy", "clean")

# Study-card P-2 field names (bench/study_card_3_5.json roles). Order is the row-column order.
P2_INPUTS = (
    "command_x_a",
    "command_y_a",
    "command_z_a",
    "dwell_s",
    "frequency_shift_hz",
    "current_na",
    "amplitude_pm",
    "phase_error_rad",
    "predicted_eig_per_s",
)
P2_GROUP = "case_seed"
P2_TARGET = "total_nrmse"
P2_TOL = 1e-9
REQUIRED_SCORE_KEYS = ("total_nrmse", "apex_nrmse", "bulk_nrmse")
PUBLIC_OBS_FIELDS = tuple(f.name for f in dataclasses.fields(ProbeMeasurement))

SHARED_DEFAULTS: dict[str, Any] = {
    "correct_dynamics": True,
    "bulk_p": 1,
    "tik_lam": 1e-2,
    "spatial_method": "tps_rbf",
    "subtract_bulk_before_inversion": True,
}
ARM_INVERSION = {
    "uniform_4x4_tik": "tikhonov",
    "uniform_4x4_sj": "sader_jarvis",
    "random_16_tik": "tikhonov",
    "coarse_to_fine_physics": "tikhonov",
}


class RunnerError(RuntimeError):
    """Any contract breach. Episodes that raise it are failed, never partially accepted."""


# ---------------------------------------------------------------------------
# Nominal pre-measure EIG observer
# ---------------------------------------------------------------------------

# Frozen observer-only nominal prior. These constants are fixed design choices (not fitted to any case, target or
# measured value). Units: Hz for the df field, Angstrom for lengths.
OBSERVER_PRIOR: dict[str, float] = {
    "near_amp_hz": 5.0,        # prior SD scale of df at contact (z -> 0)
    "near_decay_a": 2.0,       # e-folding of the prior SD with z
    "far_amp_hz": 0.05,        # prior SD floor far from the surface
    "len_xy_a": 1.0,           # lateral squared-exponential length scale
    "len_z_a": 1.0,            # vertical squared-exponential length scale of the point field
    "probe_amp_a": 0.40,       # finite oscillation amplitude A = 40 pm (public calibration)
    "noise_floor_hz": 1e-3,    # readout floor added to the nominal sigma_df(z) so noise variance is never zero
}


def _const_sigma_df(z: Any) -> np.ndarray:
    """Default nominal sigma_df(z) when no noise model is supplied (matches the baseline synthetic fallback)."""
    return np.full_like(np.asarray(z, dtype=float), 0.04, dtype=float)


def observer_config_sha256(prior: Mapping[str, float] = OBSERVER_PRIOR) -> str:
    return hashlib.sha256(json.dumps(dict(prior), sort_keys=True).encode()).hexdigest()


class NominalEIGObserver:
    """Gaussian-process prior over the frequency-shift field df(x, y, z); predicts EIG of the next probe.

    Prior: ``df ~ GP(0, k)`` with ``k(p, p') = s(z) s(z') r_xy r_z`` where ``s(z) = near_amp*exp(-z/near_decay)
    + far_amp`` (Hz), ``r_xy = exp(-|dxy|^2 / (2 l_xy^2))``. The finite probe averages the point field over its
    oscillation; approximating the sinusoid (RMS A/sqrt(2)) by a Gaussian and convolving both arguments gives
    ``r_z = l_z / sqrt(l_z^2 + A^2) * exp(-(z - z')^2 / (2 (l_z^2 + A^2)))`` (variance factor applied to every
    pair, including the diagonal, so k stays positive semi-definite).

    Noise: ``n(z) = sigma_df(z)^2 + noise_floor^2`` (Hz^2) from the observer's nominal noise model, not from the
    evaluator condition.

    Conditioning: the posterior variance of a Gaussian process depends only on the input locations, so step t is
    conditioned explicitly on the anchor reset and all earlier paid command locations ``p_0 .. p_{t-1}`` (never on
    measured values). Then

        EIG_t = 0.5 * ln(1 + var_post(p_t) / n(z_t))     [nat]  (mutual information of y_t with the field)
        predicted_eig_per_s_t = EIG_t / dwell_s_t        [nat/s]

    Commands are committed with :meth:`commit` before they are measured; the observer can be reused by future
    controls (call :meth:`commit` with any command list, or :meth:`peek` for a non-committing prediction).
    """

    def __init__(
        self,
        sigma_df_fn: Callable[[Any], Any] | None = None,
        prior: Mapping[str, float] | None = None,
        anchor_xyz: Sequence[float] = ANCHOR_XYZ,
    ) -> None:
        self.prior = dict(OBSERVER_PRIOR if prior is None else prior)
        self.sigma_df_fn = _const_sigma_df if sigma_df_fn is None else sigma_df_fn
        self._pts = np.empty((0, 3), dtype=float)
        self._L = np.empty((0, 0), dtype=float)
        self._add(np.asarray(anchor_xyz, dtype=float))

    # -- kernel --------------------------------------------------------
    def _s(self, z: np.ndarray) -> np.ndarray:
        p = self.prior
        return p["near_amp_hz"] * np.exp(-np.asarray(z, dtype=float) / p["near_decay_a"]) + p["far_amp_hz"]

    def _k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        p = self.prior
        a = np.atleast_2d(a)
        b = np.atleast_2d(b)
        lz2 = p["len_z_a"] ** 2 + p["probe_amp_a"] ** 2
        zfac = p["len_z_a"] / math.sqrt(lz2)
        dxy2 = (a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2
        dz2 = (a[:, None, 2] - b[None, :, 2]) ** 2
        return (self._s(a[:, 2])[:, None] * self._s(b[:, 2])[None, :]
                * np.exp(-dxy2 / (2.0 * p["len_xy_a"] ** 2)) * zfac * np.exp(-dz2 / (2.0 * lz2)))

    def _noise(self, z: float) -> float:
        sd = float(np.asarray(self.sigma_df_fn(np.asarray([z], dtype=float)), dtype=float).reshape(-1)[0])
        n = sd * sd + self.prior["noise_floor_hz"] ** 2
        if not (math.isfinite(n) and n > 0.0):
            raise RunnerError("observer noise variance must be finite and positive")
        return n

    def _post_var(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        kss = float(self._k(p, p)[0, 0])
        if self._pts.shape[0] == 0:
            return kss, np.empty(0)
        ks = self._k(self._pts, p)[:, 0]
        v = np.linalg.solve(self._L, ks) if self._L.size else np.empty(0)
        return kss - float(v @ v), v

    def _add(self, p: np.ndarray) -> None:
        var, v = self._post_var(p)
        n = self._noise(float(p[2]))
        d2 = max(var, 0.0) + n  # Schur complement of the new (K + N) row
        d = math.sqrt(d2)
        m = self._pts.shape[0]
        L = np.zeros((m + 1, m + 1), dtype=float)
        L[:m, :m] = self._L
        L[m, :m] = v
        L[m, m] = d
        self._L = L
        self._pts = np.vstack([self._pts, p[None, :]])

    # -- public --------------------------------------------------------
    @property
    def n_conditioned(self) -> int:
        return int(self._pts.shape[0])

    def _eig_one(self, cmd: Mapping[str, float]) -> tuple[float, np.ndarray]:
        p = np.array([cmd["x_a"], cmd["y_a"], cmd["z_a"]], dtype=float)
        dwell = float(cmd["dwell_s"])
        if not (np.all(np.isfinite(p)) and math.isfinite(dwell) and dwell > 0.0):
            raise RunnerError("observer needs finite commands and a positive dwell")
        var, _ = self._post_var(p)
        var = max(var, 0.0)
        eig = 0.5 * math.log1p(var / self._noise(float(p[2]))) / dwell
        if not (math.isfinite(eig) and eig >= 0.0):
            raise RunnerError("non-finite predicted EIG")
        return eig, p

    def peek(self, cmd: Mapping[str, float]) -> float:
        """Predicted EIG (nat/s) of one command given the current conditioning set; does not commit it."""
        return self._eig_one(cmd)[0]

    def commit(self, batch: Sequence[Mapping[str, float]]) -> list[float]:
        """Predict EIG (nat/s) for each command in order, conditioning each on all earlier ones; then commit."""
        out = []
        for cmd in batch:
            eig, p = self._eig_one(cmd)
            out.append(eig)
            self._add(p)
        return out


# ---------------------------------------------------------------------------
# Fixed registered arms
# ---------------------------------------------------------------------------

def _cfg(config: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg = dict(config or {})
    unknown = set(cfg) - {"sigma_df_fn", "observer_prior"}
    if unknown:
        raise RunnerError(f"unknown config keys {sorted(unknown)}")
    return cfg


def _paid(batch_cmds: list[dict[str, float]], measure: Callable, obs: list, eig: list,
          observer: NominalEIGObserver) -> None:
    eig.extend(observer.commit(batch_cmds))  # pre-measure: computed before the batch is sent
    got = list(measure(batch_cmds))
    if len(got) != len(batch_cmds):
        raise RunnerError("measure returned a different number of observations than commands")
    obs.extend(got)


def _reconstruct(obs: Sequence[ProbeMeasurement], inversion_method: str, sigma_df_fn: Callable | None) -> Any:
    nominal = ProbeDynamicsParams()
    cols = deconvolve_sequence_dynamics(obs, params=nominal, correct_dynamics=SHARED_DEFAULTS["correct_dynamics"])
    return reconstruct_3d_potentials(
        cols,
        k_n_per_m=nominal.k_n_per_m,
        f0_hz=nominal.f0_hz,
        amplitude_pm=nominal.amplitude_pm,
        inversion_method=inversion_method,
        bulk_p=SHARED_DEFAULTS["bulk_p"],
        tik_lam=SHARED_DEFAULTS["tik_lam"],
        spatial_method=SHARED_DEFAULTS["spatial_method"],
        subtract_bulk_before_inversion=SHARED_DEFAULTS["subtract_bulk_before_inversion"],
        sigma_df_fn=sigma_df_fn,
    )


REAL_UNIFORM_MESH_INDICES = (0, 14, 28, 42)


def real_uniform_4x4_sites() -> list[tuple[float, float]]:
    """Real-route uniform 4x4 sites taken directly from the exact 43x43 mesh nodes ``[0, 14, 28, 42]``.

    Same geographic layout and serpentine order as ``afm_3_5_baseline.uniform_4x4_sites()``, but the frozen
    ``np.linspace(1.0, 18.9, 4)`` axis differs from mesh nodes 14 and 28 by up to 1.78e-15 A, which the bitwise real
    mesh guard refuses. No snapping or tolerance: the values ARE ``candidate_mesh_43()`` entries.
    (G-1 note bench/results/2026-12-16-afm-3-5-design-baseline/2026-12-16-real-mesh-check.md.)
    """
    from mic_agent.afm_3_5_baseline import assert_zero_test_overlap, candidate_mesh_43

    axis = candidate_mesh_43()[list(REAL_UNIFORM_MESH_INDICES)]
    sites: list[tuple[float, float]] = []
    for row, y in enumerate(axis):
        xs = axis if row % 2 == 0 else axis[::-1]
        for x in xs:
            sites.append((float(x), float(y)))
    assert_zero_test_overlap(sites)
    return sites


def _real_guard_sites(sites: Sequence[tuple[float, float]]) -> None:
    """Policy-side pre-check with the S1 real guard (exact mesh node, dual-set tile distance) before any batch."""
    from mic_agent.afm_3_5_phase2_eval import GuardViolation, assert_real_xy_allowed

    for x, y in sites:
        try:
            assert_real_xy_allowed(x, y)
        except GuardViolation as exc:
            raise RunnerError(f"real guard refuses site ({x!r}, {y!r}): {exc}") from None


def _execute_fixed_impl(
    arm: str,
    reset: ProbeMeasurement,
    measure: Callable[[list[dict[str, float]]], list[ProbeMeasurement]],
    *,
    strategy_seed: int | None,
    config: Mapping[str, Any] | None,
    real: bool,
) -> tuple[list[ProbeMeasurement], list[float], Any]:
    if arm not in FIXED_ARMS:
        raise RunnerError(f"not a fixed arm: {arm}")
    cfg = _cfg(config)
    if (arm == "random_16_tik") != (strategy_seed is not None):
        raise RunnerError("strategy_seed is required for random_16_tik and refused for every other arm")
    sigma_df_fn = cfg.get("sigma_df_fn")
    observer = NominalEIGObserver(sigma_df_fn=sigma_df_fn, prior=cfg.get("observer_prior"))
    z_levels = descending_cubic_z_levels()
    obs: list[ProbeMeasurement] = [reset]
    eig: list[float] = []

    def sites_ok(sites: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if real:
            _real_guard_sites(sites)  # before any EIG computation or sent batch
        return sites

    if arm in ("uniform_4x4_tik", "uniform_4x4_sj"):
        sites = real_uniform_4x4_sites() if real else uniform_4x4_sites()
        _paid(make_schedule_from_sites(sites_ok(sites), z_levels, STEP_DWELL_S), measure, obs, eig, observer)
    elif arm == "random_16_tik":
        sites = random_16_sites(int(strategy_seed), n_sites=16)
        _paid(make_schedule_from_sites(sites_ok(sites), z_levels, STEP_DWELL_S), measure, obs, eig, observer)
    else:  # coarse_to_fine_physics
        _paid(make_schedule_from_sites(sites_ok(coarse_stage1_sites()), z_levels, STEP_DWELL_S),
              measure, obs, eig, observer)
        s1_cols = deconvolve_sequence_dynamics(
            obs, params=ProbeDynamicsParams(), correct_dynamics=SHARED_DEFAULTS["correct_dynamics"])
        s2 = select_coarse_to_fine_stage2_sites(s1_cols, n_select=8)
        _paid(make_schedule_from_sites(sites_ok(s2), z_levels, STEP_DWELL_S), measure, obs, eig, observer)
    recon = _reconstruct(obs, ARM_INVERSION[arm], sigma_df_fn)
    return obs, eig, recon


def execute_fixed(
    arm: str,
    reset: ProbeMeasurement,
    measure: Callable[[list[dict[str, float]]], list[ProbeMeasurement]],
    *,
    strategy_seed: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[list[ProbeMeasurement], list[float], Any]:
    """Execute one of the four fixed registered arms (synthetic route) with the frozen baseline schedules."""
    return _execute_fixed_impl(arm, reset, measure, strategy_seed=strategy_seed, config=config, real=False)


def execute_fixed_real(
    arm: str,
    reset: ProbeMeasurement,
    measure: Callable[[list[dict[str, float]]], list[ProbeMeasurement]],
    *,
    strategy_seed: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[list[ProbeMeasurement], list[float], Any]:
    """Real-route variant of :func:`execute_fixed` (same signature, solver, schedules and Z levels).

    Only the uniform arms differ: their XY sites come from :func:`real_uniform_4x4_sites` (exact mesh nodes
    ``[0, 14, 28, 42]``, same serpentine order). Every arm's sites pass the S1 real guard before any EIG is
    computed or any batch is sent. ``random_16_tik`` and ``coarse_to_fine_physics`` already use exact mesh nodes
    and are unchanged. Not run on real data by this module's author.
    """
    return _execute_fixed_impl(arm, reset, measure, strategy_seed=strategy_seed, config=config, real=True)


def resolve_execute(arm: str) -> Callable:
    """Fixed arms -> :func:`execute_fixed`; contenders -> lazy ``execute`` from their own module."""
    if arm in FIXED_ARMS:
        return execute_fixed
    if arm in CONTENDER_MODULES:
        try:
            mod = importlib.import_module(CONTENDER_MODULES[arm])
        except ImportError as exc:
            raise RunnerError(f"contender module for {arm} is not available: {exc}") from None
        return mod.execute
    raise RunnerError(f"unregistered arm {arm!r}")


def strategy_seed_for(arm: str, case_seed: int) -> int | None:
    return RANDOM_SEED_OFFSET + int(case_seed) if arm == "random_16_tik" else None


# ---------------------------------------------------------------------------
# Strict result validation
# ---------------------------------------------------------------------------

def validate_policy_output(
    obs: Any, eig: Any, recon: Any, reset: ProbeMeasurement, measured: Sequence[ProbeMeasurement]
) -> None:
    """Reject anything but reset + exactly the 256 measured observations, 256 finite EIGs and a usable recon."""
    if not isinstance(obs, list) or len(obs) != PAID_STEPS + 1:
        raise RunnerError("obs must be a list of reset + 256 paid observations")
    if obs[0] is not reset and obs[0] != reset:
        raise RunnerError("obs[0] must be the anchor reset")
    if len(measured) != PAID_STEPS or any(a != b for a, b in zip(obs[1:], measured)):
        raise RunnerError("obs[1:] must equal the measured observations in chronological order")
    if not all(isinstance(o, ProbeMeasurement) for o in obs):
        raise RunnerError("obs entries must be ProbeMeasurement")
    dw = [o.dwell_s for o in obs[1:]]
    if any(abs(d - STEP_DWELL_S) > DWELL_TOL_S for d in dw) or abs(math.fsum(dw) - TOTAL_DWELL_S) > TOTAL_TOL_S:
        raise RunnerError("dwell ledger violated")
    arr = np.asarray(eig, dtype=float) if isinstance(eig, (list, tuple)) else None
    if arr is None or arr.shape != (PAID_STEPS,) or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise RunnerError("eig must be 256 finite non-negative predicted_eig_per_s values")
    for meth in ("predict_potentials", "predict_observables"):
        if not callable(getattr(recon, meth, None)):
            raise RunnerError(f"recon lacks {meth}")
    if not getattr(recon, "columns", None):
        raise RunnerError("recon lacks columns")


def recon_metrics(recon: Any) -> dict[str, Any]:
    """Policy-side public metrics from the reconstruction (no truth)."""
    cols = recon.columns
    out: dict[str, Any] = {
        "n_sampled_sites": len(cols),
        "mean_phase_residual_rms_rad": float(np.mean([c.phase_residual_rms_rad for c in cols])),
    }
    diags = getattr(recon, "diagnostics", None)
    if diags:
        out["recon_static_stable_all"] = bool(all(d.cantilever_stable for d in diags))
        out["recon_force_5nn_ok_all"] = bool(all(d.force_bound_5nn_ok for d in diags))
    return out


# ---------------------------------------------------------------------------
# Episode execution against the S1 evaluator
# ---------------------------------------------------------------------------

def _to_measurement(d: Mapping[str, Any]) -> ProbeMeasurement:
    if set(d) != set(PUBLIC_OBS_FIELDS):
        raise RunnerError("evaluator observation fields differ from ProbeMeasurement")
    vals = {k: (int(d[k]) if k == "measurement_index" else float(d[k])) for k in PUBLIC_OBS_FIELDS}
    if not all(math.isfinite(float(v)) for v in vals.values()):
        raise RunnerError("non-finite observation")
    return ProbeMeasurement(**vals)


class _MeasureChannel:
    """measure(batch) callback bound to one evaluator episode. Records every paid observation in order."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.measured: list[ProbeMeasurement] = []

    def __call__(self, batch: Sequence[Mapping[str, float]]) -> list[ProbeMeasurement]:
        batch = list(batch)
        if not batch or len(self.measured) + len(batch) > PAID_STEPS:
            raise RunnerError("batch empty or beyond the 256 paid steps")
        pts = []
        for c in batch:
            if set(c) != {"x_a", "y_a", "z_a", "dwell_s"}:
                raise RunnerError("command dicts need exactly x_a, y_a, z_a, dwell_s")
            pts.append([float(c["x_a"]), float(c["y_a"]), float(c["z_a"]), float(c["dwell_s"])])
        resp = self.client.rpc({"cmd": "measure_batch", "points": pts})
        if resp.get("ok") is not True:
            raise RunnerError(f"evaluator refused batch: {resp.get('error')}")
        got = [_to_measurement(o) for o in resp["obs_list"]]
        if len(got) != len(pts):
            raise RunnerError("evaluator returned a different batch length")
        for m, p in zip(got, pts):
            if (m.command_x_a, m.command_y_a, m.command_z_a, m.dwell_s) != tuple(p):
                raise RunnerError("evaluator echo differs from the command")
        if resp["measurement_count"] != len(self.measured) + len(got):
            raise RunnerError("evaluator paid-step count out of sync")
        self.measured.extend(got)
        return list(got)


def _cpu_seconds() -> tuple[float, float]:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime, c.ru_utime + c.ru_stime


def load_score_fn() -> Callable:
    try:
        mod = importlib.import_module(SCORE_MODULE)
    except ImportError as exc:
        raise RunnerError(f"score module not available: {exc}") from None
    return mod.score_dev


def run_episode(
    arm: str,
    case_seed: int,
    condition: str,
    *,
    split: str,
    client_factory: Callable[[], Any],
    score_fn: Callable[[int, str, list, Any], Mapping[str, Any]],
    config: Mapping[str, Any] | None = None,
    score_seed: int | None = None,
) -> dict[str, Any]:
    """One isolated episode: fresh evaluator, anchor reset, policy execute, close check, then evaluator-side score.

    ``score_seed`` lets fixture tests score with a seed different from the evaluator case id; production passes
    ``case_seed``. Returns ``{"record": ..., "trace": ... or None}``; on any failure the record has
    ``failed=True`` and no trace is produced.
    """
    from mic_agent.afm_3_5_phase2_eval import anchor_reset  # S1 canonical request builder

    t0 = time.perf_counter()
    cpu0 = _cpu_seconds()
    rec: dict[str, Any] = {"arm": arm, "case_seed": int(case_seed), "condition": condition,
                           "failed": True, "error": None, "metrics": {}, "timing": {}}
    trace = None
    client = None
    try:
        execute = resolve_execute(arm)
        client = client_factory()
        resp = client.rpc(anchor_reset(split, int(case_seed), condition))
        if resp.get("ok") is not True:
            raise RunnerError(f"evaluator refused reset: {resp.get('error')}")
        reset = _to_measurement(resp["obs"])
        if (reset.command_x_a, reset.command_y_a, reset.command_z_a) != tuple(ANCHOR_XYZ):
            raise RunnerError("reset is not at the anchor")
        channel = _MeasureChannel(client)
        t_pol = time.perf_counter()
        obs, eig, recon = execute(arm, reset, channel, strategy_seed=strategy_seed_for(arm, case_seed),
                                  config=config)
        policy_wall = time.perf_counter() - t_pol
        validate_policy_output(obs, eig, recon, reset, channel.measured)
        closed = client.rpc({"cmd": "close"})
        led = closed.get("ledger") if closed.get("ok") is True else None
        if not led or not led["complete"] or led["poisoned"] or led["resets"] != 1 or led["paid_steps"] != PAID_STEPS:
            raise RunnerError(f"evaluator ledger incomplete or poisoned: {led}")
        rc = client.close_process()
        client = None
        if rc != 0:
            raise RunnerError(f"evaluator exited with {rc}")
        # Evaluator-side scoring only after the episode is closed.
        score = dict(score_fn(int(case_seed if score_seed is None else score_seed), condition, list(obs), recon))
        if "status" in score and score["status"] != "ok":
            raise RunnerError(f"scorer status {score['status']!r}")
        for k in REQUIRED_SCORE_KEYS:
            v = score.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise RunnerError(f"score {k} missing or non-finite")
        json.dumps(score, allow_nan=False)
        rm = recon_metrics(recon)
        metrics = {**score, **rm}
        metrics.setdefault("static_ok", rm.get("recon_static_stable_all"))
        metrics.setdefault("force_ok", rm.get("recon_force_5nn_ok_all"))
        metrics.setdefault("dynamic_ok", None)
        metrics["eig_sum_nat"] = float(np.sum(eig) * STEP_DWELL_S)
        metrics["eig_mean_per_s"] = float(np.mean(eig))
        rec["metrics"] = metrics
        rec["failed"] = False
        rec["timing"]["policy_wall_s"] = policy_wall
        trace = {
            "arm": arm,
            "condition": condition,
            "case_seed": int(case_seed),
            "obs": [dataclasses.asdict(o) for o in obs],
            "predicted_eig_per_s": [float(e) for e in eig],
            "metrics": metrics,
        }
        if set(trace) != TRACE_KEYS:
            raise RunnerError("trace keys differ from the fixed public contract")
        json.dumps(trace, allow_nan=False)
    except Exception as exc:  # fail closed: the episode is failed, never partially accepted
        rec["failed"] = True
        rec["error"] = f"{type(exc).__name__}: {exc}"[:500]
        rec["metrics"] = {}
        trace = None
    finally:
        if client is not None:
            try:
                client.close_process()
            except Exception:
                pass
    cpu1 = _cpu_seconds()
    rec["timing"].update({"wall_s": time.perf_counter() - t0, "cpu_self_s": cpu1[0] - cpu0[0],
                          "cpu_children_s": cpu1[1] - cpu0[1]})
    return {"record": rec, "trace": trace}


# ---------------------------------------------------------------------------
# P-2 identity precheck (g_preflight.scan_identities, tol 1e-9)
# ---------------------------------------------------------------------------

def p2_rows_from_traces(traces: Sequence[Mapping[str, Any]], target_key: str = P2_TARGET) -> dict[str, Any]:
    """Per-step pooled rows (9 card inputs, group case_seed, target repeated per step) and episode aggregates.

    ``predicted_eig_per_s`` is the actual per-step value stored in each trace (the information gain the policy
    predicted, not a proxy). Use :func:`p2_rescan` with GP-selected EIG traces later.
    """
    X, y, g = [], [], []
    AX, Ay, Ag = [], [], []
    for t in traces:
        obs = t["obs"][1:]  # paid steps only; the reset row has no predicted EIG
        eig = t["predicted_eig_per_s"]
        if len(obs) != PAID_STEPS or len(eig) != PAID_STEPS:
            raise RunnerError("P-2 needs complete traces (no partial episodes)")
        tgt = float(t["metrics"][target_key])
        rows = np.array([[float(o[k]) for k in P2_INPUTS[:-1]] + [float(e)] for o, e in zip(obs, eig)], dtype=float)
        X.append(rows)
        y.extend([tgt] * PAID_STEPS)
        g.extend([int(t["case_seed"])] * PAID_STEPS)
        agg = [
            rows[:, 0].mean(), rows[:, 1].mean(), rows[:, 2].mean(), rows[:, 3].mean(),
            rows[:, 4].min(), rows[:, 5].max(), rows[:, 6].mean(), float(np.sqrt(np.mean(rows[:, 7] ** 2))),
            rows[:, 8].mean(),
        ]
        AX.append(agg)
        Ay.append(tgt)
        Ag.append(int(t["case_seed"]))
    return {"step_X": np.vstack(X) if X else np.empty((0, len(P2_INPUTS))), "step_y": np.asarray(y, float),
            "step_group": np.asarray(g, int), "episode_X": np.asarray(AX, float), "episode_y": np.asarray(Ay, float),
            "episode_group": np.asarray(Ag, int)}


def p2_scan(traces: Sequence[Mapping[str, Any]], *, tol: float = P2_TOL) -> dict[str, Any]:
    """Run scan_identities on all 9 inputs for pooled per-step rows and episode aggregates. Fails closed."""
    from mic_agent.g_preflight import scan_identities

    rows = p2_rows_from_traces(traces)
    out: dict[str, Any] = {"inputs": list(P2_INPUTS), "group": P2_GROUP, "target": P2_TARGET, "tol": tol,
                           "n_traces": len(traces), "passes": {}, "identities": [], "status": "fail",
                           "ml_allowed": False}
    for name, X, y, g in (("per_step_pooled", rows["step_X"], rows["step_y"], rows["step_group"]),
                          ("episode_aggregate", rows["episode_X"], rows["episode_y"], rows["episode_group"])):
        if X.shape[0] < 4 or not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise RunnerError(f"P-2 {name}: too few rows or non-finite values (fail closed before ML)")
        found = scan_identities(X, y, list(P2_INPUTS), tol=tol)
        const = [P2_INPUTS[i] for i in range(X.shape[1]) if float(np.ptp(X[:, i])) == 0.0]
        out["passes"][name] = {"rows": int(X.shape[0]), "groups": int(len(np.unique(g))),
                               "constant_inputs": const, "n_identities": len(found)}
        out["identities"].extend({"pass": name, **f} for f in found)
    out["status"] = "pass" if not out["identities"] else "fail"
    out["ml_allowed"] = out["status"] == "pass"
    return out


def p2_rescan(traces: Sequence[Mapping[str, Any]], eig_by_key: Mapping[tuple[str, str, int], Sequence[float]]
              | None = None, *, tol: float = P2_TOL) -> dict[str, Any]:
    """Re-run P-2 with replacement per-step EIG arrays (e.g. the actual GP-selected EIG), keyed by
    ``(arm, condition, case_seed)``. Every replaced array must be 256 finite non-negative values."""
    new = []
    for t in traces:
        t2 = dict(t)
        key = (t["arm"], t["condition"], int(t["case_seed"]))
        if eig_by_key is not None and key in eig_by_key:
            arr = np.asarray(eig_by_key[key], dtype=float)
            if arr.shape != (PAID_STEPS,) or not np.all(np.isfinite(arr)) or np.any(arr < 0):
                raise RunnerError(f"replacement EIG for {key} must be 256 finite non-negative values")
            t2["predicted_eig_per_s"] = arr.tolist()
        new.append(t2)
    return p2_scan(new, tol=tol)


def load_traces(traces_dir: str | Path) -> list[dict[str, Any]]:
    """Read and verify every trace file (exact keys, name, 257 obs, 256 EIG)."""
    out = []
    for p in sorted(Path(traces_dir).glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(t, dict) or set(t) != TRACE_KEYS or p.name != trace_name(t["arm"], t["condition"], t["case_seed"]):
            raise RunnerError(f"bad trace {p.name}")
        if len(t["obs"]) != PAID_STEPS + 1 or len(t["predicted_eig_per_s"]) != PAID_STEPS:
            raise RunnerError(f"incomplete trace {p.name}")
        out.append(t)
    return out


def trace_name(arm: str, condition: str, case_seed: int) -> str:
    return f"{arm}__{condition}__{int(case_seed)}.json"


# ---------------------------------------------------------------------------
# P-2 card confirmation, paired metrics, provenance
# ---------------------------------------------------------------------------

def confirm_p2_card(repo_root: Path) -> dict[str, Any]:
    """Confirm the frozen card's hash, that its 9 input fields equal P2_INPUTS, and that g_preflight passes."""
    from mic_agent.afm_3_5_phase2_eval import STUDY_CARD_SHA256
    from mic_agent.g_preflight import check_card

    path = repo_root / "bench" / "study_card_3_5.json"
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != STUDY_CARD_SHA256:
        raise RunnerError("study card SHA-256 differs from the frozen pin")
    card = json.loads(data)
    inputs = tuple(f["name"] for f in card["fields"] if f["role"] == "input")
    groups = [f["name"] for f in card["fields"] if f["role"] == "group"]
    targets = [f["name"] for f in card["fields"] if f["role"] == "target"]
    if set(inputs) != set(P2_INPUTS) or groups != [P2_GROUP] or targets != [P2_TARGET]:
        raise RunnerError("card P-2 fields differ from the runner's")
    res = check_card(card)
    if res["status"] != "pass":
        raise RunnerError(f"g_preflight card check failed: {res['failures']}")
    return {"card_sha256": sha, "preflight_status": res["status"], "must_report": res["must_report"]}


def paired_metrics(records: Sequence[Mapping[str, Any]], reference: str = REFERENCE_ARM) -> dict[str, Any]:
    """Per condition and arm: paired differences vs the reference arm on total/apex/bulk nrmse (dev-only)."""
    out: dict[str, Any] = {}
    ok = [r for r in records if not r["failed"]]
    for cond in sorted({r["condition"] for r in ok}):
        ref = {r["case_seed"]: r["metrics"] for r in ok if r["condition"] == cond and r["arm"] == reference}
        out[cond] = {}
        for arm in sorted({r["arm"] for r in ok if r["condition"] == cond}):
            if arm == reference:
                continue
            cand = {r["case_seed"]: r["metrics"] for r in ok if r["condition"] == cond and r["arm"] == arm}
            seeds = sorted(set(ref) & set(cand))
            row: dict[str, Any] = {"n_pairs": len(seeds), "seeds": seeds}
            for k in REQUIRED_SCORE_KEYS:
                b = np.array([ref[s][k] for s in seeds], float)
                c = np.array([cand[s][k] for s in seeds], float)
                if not seeds:
                    row[k] = None
                    continue
                rel = (b - c) / np.where(b != 0, b, np.nan)
                row[k] = {"ref_mean": float(b.mean()), "arm_mean": float(c.mean()),
                          "mean_diff_ref_minus_arm": float((b - c).mean()),
                          "mean_relative_reduction": float(np.nanmean(rel)) if np.any(np.isfinite(rel)) else None,
                          "wins": int(np.sum(c < b)), "losses": int(np.sum(c > b)), "ties": int(np.sum(c == b))}
            out[cond][arm] = row
    return out


def _git(repo_root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def provenance(repo_root: Path, argv: Sequence[str]) -> dict[str, Any]:
    """Command, commit and versions. No environment values, secrets or derived seed streams."""
    import scipy

    return {
        "runner_version": RUNNER_VERSION,
        "command": " ".join(["python", *argv]),
        "commit": _git(repo_root, "rev-parse", "HEAD"),
        "worktree_dirty": bool(_git(repo_root, "status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "thread_env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "observer_prior": dict(OBSERVER_PRIOR),
        "observer_prior_sha256": observer_config_sha256(),
        "shared_defaults": dict(SHARED_DEFAULTS),
        "arm_inversion": dict(ARM_INVERSION),
    }


def _write_new(path: Path, obj: Any) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(obj, fh, allow_nan=False, indent=1, sort_keys=True)
        fh.write("\n")


def run_matrix(
    *,
    arms: Sequence[str],
    seeds: Sequence[int],
    conditions: Sequence[str],
    split: str,
    client_factory: Callable[[], Any],
    score_fn: Callable,
    traces_dir: Path,
    out_dir: Path,
    config: Mapping[str, Any] | None = None,
    provenance_info: Mapping[str, Any] | None = None,
    p2_card: Mapping[str, Any] | None = None,
    score_seed_map: Callable[[int], int] | None = None,
    abort_on_failure: bool = False,
) -> dict[str, Any]:
    """Run every (condition, seed, arm) episode, write traces and the summary, then P-2 if nothing failed.

    On the production ``design_dev`` split (or with ``abort_on_failure=True``) the first failed episode aborts the
    run immediately: no later episode is started, no identity scan runs, and the summary records the abort.
    """
    abort = bool(abort_on_failure) or split == DEV_SPLIT
    for d in (traces_dir, out_dir):
        if d.exists():
            raise RunnerError(f"{d} already exists; give a new directory")
    traces_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    t0 = time.perf_counter()
    cpu0 = _cpu_seconds()
    records, traces = [], []
    aborted_at = None
    plan = [(c, s, a) for c in conditions for s in seeds for a in arms]
    for cond, seed, arm in plan:
        res = run_episode(arm, seed, cond, split=split, client_factory=client_factory, score_fn=score_fn,
                          config=config, score_seed=None if score_seed_map is None else score_seed_map(seed))
        records.append(res["record"])
        if res["trace"] is not None:
            _write_new(traces_dir / trace_name(arm, cond, seed), res["trace"])
            traces.append(res["trace"])
        elif abort:
            aborted_at = {"arm": arm, "condition": cond, "case_seed": int(seed)}
            break
    cpu1 = _cpu_seconds()
    failed = [r for r in records if r["failed"]]
    if aborted_at is not None:
        p2 = {"status": "not_run", "ml_allowed": False,
              "reason": "run aborted at the first failed episode; no identity scan"}
    elif failed:
        p2 = {"status": "not_run", "ml_allowed": False,
              "reason": f"{len(failed)} failed episode(s); partial successes are rejected"}
    else:
        try:
            p2 = p2_scan(traces)
        except Exception as exc:
            p2 = {"status": "fail", "ml_allowed": False, "reason": f"{type(exc).__name__}: {exc}"[:500]}
    per_arm: dict[str, dict[str, float]] = {}
    for r in records:
        a = per_arm.setdefault(r["arm"], {"wall_s": 0.0, "cpu_self_s": 0.0, "cpu_children_s": 0.0, "episodes": 0})
        for k in ("wall_s", "cpu_self_s", "cpu_children_s"):
            a[k] += r["timing"].get(k, 0.0)
        a["episodes"] += 1
    summary = {
        "schema": SUMMARY_SCHEMA,
        "dev_only": True,
        "split": split,
        "seeds": list(seeds),
        "conditions": list(conditions),
        "arms": list(arms),
        "status": "pass" if not failed and p2.get("status") == "pass" else "fail",
        "n_episodes": len(records),
        "n_failed": len(failed),
        "n_planned": len(plan),
        "aborted": aborted_at is not None,
        "aborted_at": aborted_at,
        "records": records,
        "paired_vs_reference": {"reference": REFERENCE_ARM, "by_condition": paired_metrics(records)},
        "p2": p2,
        "p2_card": dict(p2_card) if p2_card else None,
        "timing": {"elapsed_wall_s": time.perf_counter() - t0, "workers": 1,
                   "cpu_self_s": cpu1[0] - cpu0[0], "cpu_children_s": cpu1[1] - cpu0[1],
                   "cpu_total_s": (cpu1[0] - cpu0[0]) + (cpu1[1] - cpu0[1]), "per_arm": per_arm},
        "provenance": dict(provenance_info or {}),
        "traces_dir_name": traces_dir.name,
    }
    _write_new(out_dir / "summary.json", summary)
    return summary


def main_check_dev_guards(seeds: Sequence[int], conditions: Sequence[str], arms: Sequence[str]) -> None:
    """Dev-only guard: design_dev 10..19, noisy/clean, fixed arms. Anything else is refused."""
    if tuple(seeds) != DEV_SEEDS or tuple(conditions) != DEV_CONDITIONS or tuple(arms) != FIXED_ARMS:
        raise RunnerError("dev CLI runs exactly design_dev 10..19 x noisy/clean x the four fixed arms")
    if "MIC_3_5_SALT" in os.environ:  # presence only; the value is never read
        raise RunnerError("policy-side process must not carry MIC_3_5_SALT")


__all__ = [
    "ALL_ARMS", "FIXED_ARMS", "NominalEIGObserver", "OBSERVER_PRIOR", "P2_INPUTS", "RunnerError",
    "confirm_p2_card", "execute_fixed", "execute_fixed_real", "real_uniform_4x4_sites", "load_traces", "p2_rescan", "p2_scan", "paired_metrics",
    "resolve_execute", "run_episode", "run_matrix", "trace_name", "validate_policy_output",
]

if __name__ == "__main__":  # pragma: no cover
    sys.exit("use scripts/run_afm_3_5_phase2_dev.py")
