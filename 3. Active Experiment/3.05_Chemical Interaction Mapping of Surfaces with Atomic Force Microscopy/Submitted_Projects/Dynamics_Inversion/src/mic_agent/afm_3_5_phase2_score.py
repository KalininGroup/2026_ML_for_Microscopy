# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 trusted scorer (S2 ``design_dev``) and Step 3.0 oracle diagnostics.

Two layers:

* ``score_arrays(truth_f, preds, ...)`` is a pure, generic scorer. It takes evaluator-side truth arrays
  (``truth_fields``) and prediction-only arrays on the frozen ``31 x 31 x 101`` grid and returns the
  ``bench/AFM_3_5_PROTOCOL.md`` section 4.1 metrics with the exact Phase-1 definitions from
  ``SyntheticAFMTwin.score_reconstruction`` (NRMSE = RMSE / ptp(truth), 4.0 A defect-1 radius, max
  coverage hole) plus the static/dynamic Giessibl and 5 nN checks, clean forward errors, NRMSE
  components and interval statistics. A trusted protected launcher can reuse it unchanged.
* ``score_dev(case_seed, condition, obs, recon)`` is the runner entry point. Predictions are computed
  here, in the policy process, from the reconstruction object (which holds no truth). Only float64
  prediction arrays are written to a private temporary NPZ. A separate ``python -I -B`` evaluator
  subprocess loads it with ``allow_pickle=False``, re-checks the seed gate, runs the pinned S1
  ``verify_state`` and the ``design_dev`` stage lock, rebuilds the exact S1 truth stream with the
  existing helpers and returns JSON scalars only. No truth array, derived seed or salt ever leaves it.

Step 3.0 (``step30_case``) is a dev-only decomposition of the frozen ``uniform_4x4_tik`` baseline on its
public observations: dynamics ON vs OFF, bulk ``z_fit_min`` 8 vs 11, oracle pooled true bulk, the
true-column TPS interpolation floor, at-site error, and the deconvolution check. It also runs only in
the evaluator subprocess and returns scalars only. It implements no contender.

This module never reads ``MIC_3_5_SALT``. Salted splits stay unreachable here: only ``design_dev``
(public label) and the test-only ``fixture`` registry are accepted.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest import mock

import numpy as np
from scipy.interpolate import RBFInterpolator

from mic_agent import afm_3_5_baseline as _bl
from mic_agent.afm_3_5_baseline import (
    A_TO_M,
    EV_PER_A_TO_N,
    H2_NRMSE_GATE,
    N_TO_NN,
    INTERIOR_XY_BOUNDS_A,
    ProbeDynamicsParams,
    ProbeMeasurement,
    SyntheticTruth,
    deconvolve_sequence_dynamics,
    load_empirical_noise_profile,
    make_synthetic_truth,
    predict_stage_z_trajectory,
    reconstruct_3d_potentials,
)
from mic_agent.afm_3_5_phase2_eval import (
    ANCHOR_XYZ,
    CONDITIONS,
    FIXTURE_SPLIT,
    PAID_STEPS,
    PUBLIC_CALIBRATION,
    GuardViolation,
    LedgerError,
    _stream_key,
    assert_env_salt_free,
    check_seed,
    derive_stream_seed,
    evaluator_env,
    production_layout,
    require_stage,
    strict_dumps,
    strict_loads,
    verify_noise_csv,
    verify_state,
)

SCORE_SCHEMA = "mic_3_5_phase2_score/1"
STEP30_SCHEMA = "mic_3_5_step3_0_case/1"
DEV_SPLIT = "design_dev"
N_XY = 31
N_Z = 101
Z_FAR_A = 29.0
Z90 = 1.6448536
K_N_PER_M = PUBLIC_CALIBRATION["k_n_per_m"]
KA_NN = K_N_PER_M * PUBLIC_CALIBRATION["amplitude_pm"] * 1e-12 * N_TO_NN  # 83.2 nN
FORCE_BOUND_NN = 5.0
Z_BANDS = ("near", "mid", "far")  # near: z <= 3 A, mid: 3 < z < 8 A, far: z >= 8 A
REQUIRED_PRED = ("u_total_ev", "u_apex_ev", "u_bulk_ev", "df_hz", "current_na")
OPTIONAL_PRED = ("sigma_total_ev", "sigma_apex_ev")
EXTRA_KEYS = ("sampled_xy", "phase_rms_rad", "obs_cmd", "col_xyz_df")
TRACE_KEY = "trace"  # step30 payload: the (257, 10) public trace only
SUBPROCESS_TIMEOUT_S = 600.0
STEP30_VARIANTS = ("base", "dyn_off", "zfit11", "oracle_bulk")
BASELINE_ARM = "uniform_4x4_tik"
BASELINE_ARM_CFG = {"inversion_method": "tikhonov", "bulk_p": 1, "tik_lam": 1e-2, "spatial_method": "tps_rbf",
                    "subtract_bulk_before_inversion": True}


# ---------------------------------------------------------------------------
# Frozen evaluation grid and truth arrays (evaluator side)
# ---------------------------------------------------------------------------

def eval_grid() -> tuple[np.ndarray, np.ndarray]:
    """(qxy (961, 2), z (101,)): axis linspace(1.0, 18.9, 31), meshgrid indexing='ij' flattened."""
    axis = np.linspace(INTERIOR_XY_BOUNDS_A[0], INTERIOR_XY_BOUNDS_A[1], N_XY, dtype=float)
    gx, gy = np.meshgrid(axis, axis, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()]), np.linspace(0.1, Z_FAR_A, N_Z, dtype=float)


def truth_fields(truth: SyntheticTruth, qxy: np.ndarray | None = None, z: np.ndarray | None = None,
                 params: ProbeDynamicsParams = ProbeDynamicsParams()) -> dict[str, Any]:
    """Evaluator-only truth arrays, far-zero gauged at exactly 29.0 A (the gauge is fixed even for subsets)."""
    g_xy, g_z = eval_grid()
    qxy = g_xy if qxy is None else np.asarray(qxy, dtype=float)
    z = g_z if z is None else np.asarray(z, dtype=float)
    x, y = qxy[:, 0:1], qxy[:, 1:2]
    u_tot, u_apx, u_blk = truth.potentials_ev(x, y, z[None, :], z_far_a=Z_FAR_A)
    df = truth.df_eq_hz(x, y, z[None, :], k_n_per_m=params.k_n_per_m, f0_hz=params.f0_hz,
                        amplitude_pm=params.amplitude_pm)
    cur = truth.current_eq_na(x, y, z[None, :])
    return {"qxy": qxy, "z": z, "u_total_ev": np.asarray(u_tot, float), "u_apex_ev": np.asarray(u_apx, float),
            "u_bulk_ev": np.asarray(u_blk, float), "df_hz": np.asarray(df, float),
            "current_na": np.asarray(cur, float), "defect1_xy": tuple(float(v) for v in truth.defect1_xy)}


# ---------------------------------------------------------------------------
# Metric helpers (exact Phase-1 definitions where one exists)
# ---------------------------------------------------------------------------

def _all_finite(a: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(a)))


def nrmse(est: np.ndarray, tru: np.ndarray) -> float:
    """Exact ``score_reconstruction`` definition; any non-finite prediction scores +inf."""
    if not _all_finite(est):
        return math.inf
    rmse = float(np.sqrt(np.mean((est - tru) ** 2)))
    span = float(np.ptp(tru))
    return rmse / span if span > 1e-12 else rmse


def z_band_masks(z: np.ndarray) -> dict[str, np.ndarray]:
    z = np.asarray(z, dtype=float)
    return {"near": z <= 3.0, "mid": (z > 3.0) & (z < 8.0), "far": z >= 8.0}


def nrmse_components(est: np.ndarray, tru: np.ndarray, z: np.ndarray, prefix: str) -> dict[str, float]:
    """NRMSE split into signed bias and centred parts (nrmse^2 = bias^2 + centred^2) and z bands.

    Band values use the global truth span, so they are directly comparable with the headline NRMSE."""
    span = float(np.ptp(tru))
    norm = span if span > 1e-12 else 1.0
    out: dict[str, float] = {}
    if not _all_finite(est):
        for k in ("bias", "centred", *(f"{b}" for b in Z_BANDS)):
            out[f"{prefix}_{k}_nrmse"] = math.inf
        return out
    err = est - tru
    out[f"{prefix}_bias_nrmse"] = float(np.mean(err)) / norm
    out[f"{prefix}_centred_nrmse"] = float(np.std(err)) / norm
    for band, m in z_band_masks(z).items():
        out[f"{prefix}_{band}_nrmse"] = float(np.sqrt(np.mean(err[:, m] ** 2))) / norm if np.any(m) else math.nan
    return out


def safety_metrics(u_total_ev: np.ndarray, z: np.ndarray) -> dict[str, Any]:
    """Static Giessibl (max +dF/dz < k), dynamic Giessibl (max|F| < kA = 83.2 nN) and |F| <= 5 nN.

    F = -dU/dz on the full 0.1-29.0 A grid (no z floor), with the conversions of
    ``inflection_point_diagnostic``."""
    if not _all_finite(u_total_ev):
        return {"max_pos_force_gradient_n_per_m": math.inf, "max_abs_force_nn": math.inf,
                "static_ok": False, "dynamic_ok": False, "force_ok": False}
    f_ev_a = -np.gradient(u_total_ev, z, axis=1)
    f_nn = f_ev_a * EV_PER_A_TO_N * N_TO_NN
    dfdz = np.gradient(f_ev_a * EV_PER_A_TO_N, z * A_TO_M, axis=1)
    max_grad = float(np.max(dfdz))
    max_f = float(np.max(np.abs(f_nn)))
    return {"max_pos_force_gradient_n_per_m": max_grad, "max_abs_force_nn": max_f,
            "static_ok": bool(max_grad < K_N_PER_M), "dynamic_ok": bool(max_f < KA_NN),
            "force_ok": bool(max_f <= FORCE_BOUND_NN)}


def defect_metrics(u_apex_pred: np.ndarray, u_apex_true: np.ndarray, qxy: np.ndarray,
                   defect1_xy: Sequence[float], radius_a: float = 4.0) -> dict[str, float]:
    """Exact ``score_reconstruction`` defect-1 localisation and depth error (4.0 A radius)."""
    if not _all_finite(u_apex_pred):
        return {"defect1_loc_err_a": math.inf, "defect1_depth_err_ev": math.inf}
    est = -np.min(u_apex_pred, axis=1)
    tru = -np.min(u_apex_true, axis=1)
    dist = np.hypot(qxy[:, 0] - defect1_xy[0], qxy[:, 1] - defect1_xy[1])
    idx = np.where(dist <= radius_a)[0]
    if idx.size == 0:  # unreachable on the frozen grid (defects lie in [4, 15.9]^2)
        return {"defect1_loc_err_a": math.nan, "defect1_depth_err_ev": math.nan}
    j_est = idx[int(np.argmax(est[idx]))]
    j_tru = idx[int(np.argmax(tru[idx]))]
    return {"defect1_loc_err_a": float(math.hypot(qxy[j_est, 0] - qxy[j_tru, 0], qxy[j_est, 1] - qxy[j_tru, 1])),
            "defect1_depth_err_ev": float(abs(est[j_est] - tru[j_tru]))}


def coverage_hole(qxy: np.ndarray, sampled_xy: np.ndarray) -> float:
    s = np.asarray(sampled_xy, dtype=float).reshape(-1, 2)
    if s.shape[0] == 0:
        return math.inf
    d = np.hypot(qxy[:, None, 0] - s[None, :, 0], qxy[:, None, 1] - s[None, :, 1])
    return float(np.max(np.min(d, axis=1)))


def nearest_rank(values: np.ndarray, q: float) -> float:
    v = np.sort(np.asarray(values, dtype=float).ravel())
    if v.size == 0:
        return math.inf
    return float(v[max(0, math.ceil(q * v.size) - 1)])


def interval_metrics(pred: np.ndarray, sigma: np.ndarray, tru: np.ndarray, prefix: str,
                     interval_scale: float | None = None) -> dict[str, Any]:
    """Protocol 4.2 ratios r = |err| / (1.6448536 sigma), matching ``afm_3_5_phase2_stats.coverage_summary``.

    Points with sigma <= 0, non-finite sigma or a non-finite mean keep r = +inf (never replaced) and count
    as NOT covered over the full denominator; ``invalid_fraction`` reports their share. Mean widths are
    arithmetic means over valid points only (None if there are none). Raw coverage uses c = 1; the
    nearest-rank p90 of r is this seed's would-be c (dev diagnostic only) and is None with
    ``r_p90_infinite = True`` when it is +inf. With a locked c, calibrated coverage and width are added;
    c = +inf leaves both None. Undefined interval-only quantities are None, so they never mark the
    reconstruction's finite accuracy metrics as non-finite."""
    sig = np.asarray(sigma, dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        ok = np.isfinite(sig) & (sig > 0.0) & np.isfinite(pred)
    r = np.full(sig.shape, math.inf)
    r[ok] = np.abs(pred[ok] - tru[ok]) / (Z90 * sig[ok])
    p90 = nearest_rank(r, 0.90)
    raw_width = float(np.mean(2.0 * Z90 * sig[ok])) if bool(np.any(ok)) else None
    out: dict[str, Any] = {
        f"{prefix}_coverage90_raw": float(np.mean(ok & (r <= 1.0))),
        f"{prefix}_invalid_fraction": float(1.0 - np.mean(ok)),
        f"{prefix}_r_p90": p90 if math.isfinite(p90) else None,
        f"{prefix}_r_p90_infinite": bool(not math.isfinite(p90)),
        f"{prefix}_width90_raw_ev": raw_width,
    }
    if interval_scale is not None:
        c = float(interval_scale)
        defined = math.isfinite(c)
        out[f"{prefix}_interval_defined"] = bool(defined)
        out[f"{prefix}_coverage90_cal"] = float(np.mean(ok & (r <= c))) if defined else None
        out[f"{prefix}_width90_cal_ev"] = c * raw_width if defined and raw_width is not None else None
    return out


def score_arrays(truth_f: Mapping[str, Any], preds: Mapping[str, np.ndarray], *,
                 sampled_xy: np.ndarray | None = None, phase_rms_rad: np.ndarray | None = None,
                 interval_scale: float | None = None) -> dict[str, Any]:
    """Generic section 4.1 scorer from evaluator truth arrays and prediction-only arrays."""
    qxy, z = truth_f["qxy"], truth_f["z"]
    shape = (len(qxy), len(z))
    p = {}
    for k in REQUIRED_PRED:
        if k not in preds:
            raise GuardViolation(f"prediction missing {k}")
        p[k] = np.asarray(preds[k], dtype=float)
        if p[k].shape != shape:
            raise GuardViolation(f"prediction {k} has shape {p[k].shape}, expected {shape}")
    for k in OPTIONAL_PRED:
        if k in preds and preds[k] is not None:
            p[k] = np.asarray(preds[k], dtype=float)
            if p[k].shape != shape:
                raise GuardViolation(f"prediction {k} has shape {p[k].shape}, expected {shape}")
    m: dict[str, Any] = {"predictions_finite": all(_all_finite(v) for v in p.values())}
    for fld, key in (("total", "u_total_ev"), ("apex", "u_apex_ev"), ("bulk", "u_bulk_ev")):
        m[f"{fld}_nrmse"] = nrmse(p[key], truth_f[key])
        m.update(nrmse_components(p[key], truth_f[key], z, fld))
    m["h2_gate_pass"] = bool(m["total_nrmse"] <= H2_NRMSE_GATE)
    m["split_gate_pass"] = bool(m["apex_nrmse"] <= H2_NRMSE_GATE and m["bulk_nrmse"] <= H2_NRMSE_GATE)
    near = z <= 3.0
    for key, name, unit in (("df_hz", "df_clean_rmse", "hz"), ("current_na", "current_clean_rmse", "na")):
        if _all_finite(p[key]):
            e = p[key] - truth_f[key]
            m[f"{name}_{unit}"] = float(np.sqrt(np.mean(e ** 2)))
            m[f"{name}_near_{unit}"] = float(np.sqrt(np.mean(e[:, near] ** 2)))
        else:
            m[f"{name}_{unit}"] = m[f"{name}_near_{unit}"] = math.inf
    m.update(defect_metrics(p["u_apex_ev"], truth_f["u_apex_ev"], qxy, truth_f["defect1_xy"]))
    m.update(safety_metrics(p["u_total_ev"], z))
    m["coverage_max_hole_a"] = coverage_hole(qxy, sampled_xy) if sampled_xy is not None else math.nan
    if phase_rms_rad is not None and np.asarray(phase_rms_rad).size:
        m["mean_phase_residual_rms_rad"] = float(np.mean(np.asarray(phase_rms_rad, dtype=float)))
    else:
        m["mean_phase_residual_rms_rad"] = math.nan
    if "sigma_total_ev" in p:
        m.update(interval_metrics(p["u_total_ev"], p["sigma_total_ev"], truth_f["u_total_ev"], "total",
                                  interval_scale))
    if "sigma_apex_ev" in p:
        m.update(interval_metrics(p["u_apex_ev"], p["sigma_apex_ev"], truth_f["u_apex_ev"], "apex",
                                  interval_scale))
    m["interval_emitted"] = "sigma_total_ev" in p
    return m


def score_truth(truth: SyntheticTruth, preds: Mapping[str, np.ndarray], **kw: Any) -> dict[str, Any]:
    return score_arrays(truth_fields(truth), preds, **kw)


def deconv_metrics(truth: SyntheticTruth, condition: str, obs_cmd: np.ndarray,
                   col_xyz_df: np.ndarray | None) -> dict[str, Any]:
    """Recon settled z vs ideal stage z (true tau_z of the condition) and deconvolved df_eq vs the
    clean equilibrium df at the true end-of-dwell position. Applicable only when the reconstruction's
    columns concatenate to the 256 paid steps in order (as the baseline deconvolution does)."""
    cond = CONDITIONS[condition]
    paid = obs_cmd[1:]
    z_true = predict_stage_z_trajectory(paid[:, 2], paid[:, 3], z0=float(obs_cmd[0, 2]), tau_z_s=cond["tau_z_s"])
    vx, vy, _vz = cond["drift"]
    x_true, y_true = paid[:, 0] + vx * paid[:, 4], paid[:, 1] + vy * paid[:, 4]
    df_clean = np.asarray(truth.df_eq_hz(x_true, y_true, z_true), dtype=float)
    out: dict[str, Any] = {"raw_df_vs_clean_eq_rmse_hz": float(np.sqrt(np.mean((paid[:, 5] - df_clean) ** 2)))}
    aligned = (col_xyz_df is not None and col_xyz_df.shape == (len(paid), 4)
               and np.allclose(col_xyz_df[:, 0], paid[:, 0], atol=1e-9, rtol=0)
               and np.allclose(col_xyz_df[:, 1], paid[:, 1], atol=1e-9, rtol=0))
    out["deconv_applicable"] = bool(aligned)
    if aligned:
        dz = col_xyz_df[:, 2] - z_true
        ddf = col_xyz_df[:, 3] - df_clean
        near = z_true <= 3.0
        fin = _all_finite(dz) and _all_finite(ddf)
        out["settled_z_rmse_a"] = float(np.sqrt(np.mean(dz ** 2))) if fin else math.inf
        out["deconv_df_vs_clean_eq_rmse_hz"] = float(np.sqrt(np.mean(ddf ** 2))) if fin else math.inf
        out["deconv_df_vs_clean_eq_near_rmse_hz"] = (float(np.sqrt(np.mean(ddf[near] ** 2)))
                                                      if fin and np.any(near) else math.nan)
    return out


# ---------------------------------------------------------------------------
# Policy side: predictions from a reconstruction object (no truth here)
# ---------------------------------------------------------------------------

_OBS_FIELDS = ("measurement_index", "time_s", "dwell_s", "command_x_a", "command_y_a", "command_z_a",
               "current_na", "frequency_shift_hz", "amplitude_pm", "phase_error_rad")


def as_measurements(obs: Sequence[Any]) -> list[ProbeMeasurement]:
    out = []
    for o in obs:
        if isinstance(o, ProbeMeasurement):
            out.append(o)
        elif isinstance(o, Mapping) and set(o) == set(_OBS_FIELDS):
            out.append(ProbeMeasurement(**{k: (int(o[k]) if k == "measurement_index" else float(o[k]))
                                           for k in _OBS_FIELDS}))
        else:
            raise GuardViolation("observation must be a ProbeMeasurement or its exact asdict()")
    return out


def check_obs_ledger(obs: Sequence[ProbeMeasurement]) -> None:
    """Exactly one anchor reset + 256 paid steps of 0.05 s (12.8 s total), all finite."""
    if len(obs) != PAID_STEPS + 1:
        raise GuardViolation(f"expected reset + {PAID_STEPS} paid observations, got {len(obs)}")
    r = obs[0]
    if (r.measurement_index != 0 or r.dwell_s != 0.0
            or (r.command_x_a, r.command_y_a, r.command_z_a) != tuple(float(v) for v in ANCHOR_XYZ)):
        raise GuardViolation("first observation must be the unpaid anchor reset")
    for o in obs:
        if not all(math.isfinite(float(getattr(o, k))) for k in _OBS_FIELDS):
            raise GuardViolation("non-finite observation")
    if any(abs(o.dwell_s - 0.05) > 1e-9 for o in obs[1:]):
        raise GuardViolation("paid dwell must be 0.05 s")
    if abs(sum(o.dwell_s for o in obs[1:]) - 12.8) > 1e-6:
        raise GuardViolation("cumulative dwell must be 12.8 s")


def obs_cmd_array(obs: Sequence[ProbeMeasurement]) -> np.ndarray:
    return np.array([[o.command_x_a, o.command_y_a, o.command_z_a, o.dwell_s, o.time_s, o.frequency_shift_hz]
                     for o in obs], dtype=np.float64)


def prediction_payload(obs: Sequence[ProbeMeasurement], recon: Any) -> dict[str, np.ndarray]:
    """Prediction-only float64 arrays for the evaluator. Computed in the policy process."""
    qxy, z = eval_grid()
    pots = recon.predict_potentials(qxy, z)
    obsv = recon.predict_observables(qxy, z)
    out: dict[str, np.ndarray] = {}
    for k in ("u_total_ev", "u_apex_ev", "u_bulk_ev"):
        out[k] = np.ascontiguousarray(np.asarray(pots[k], dtype=np.float64))
    for k in OPTIONAL_PRED:
        if pots.get(k) is not None:
            out[k] = np.ascontiguousarray(np.asarray(pots[k], dtype=np.float64))
    for k in ("df_hz", "current_na"):
        out[k] = np.ascontiguousarray(np.asarray(obsv[k], dtype=np.float64))
    for k, v in out.items():
        if v.shape != (len(qxy), len(z)):
            raise GuardViolation(f"recon returned {k} with shape {v.shape}")
    cols = list(getattr(recon, "columns", []) or [])
    out["sampled_xy"] = np.array([(float(c.x_a), float(c.y_a)) for c in cols], dtype=np.float64).reshape(-1, 2)
    out["phase_rms_rad"] = np.array([float(c.phase_residual_rms_rad) for c in cols], dtype=np.float64)
    out["obs_cmd"] = obs_cmd_array(obs)
    try:
        parts = [np.column_stack([np.full(len(c.z_act_a), float(c.x_a)), np.full(len(c.z_act_a), float(c.y_a)),
                                  np.asarray(c.z_act_a, dtype=float), np.asarray(c.df_eq_hz, dtype=float)])
                 for c in cols]
        out["col_xyz_df"] = np.vstack(parts).astype(np.float64) if parts else np.zeros((0, 4))
    except (AttributeError, TypeError, ValueError):
        out["col_xyz_df"] = np.zeros((0, 4))
    return out


def _payload_keys(task: str) -> tuple[set[str], set[str]]:
    """(allowed, required) payload keys for a task."""
    if task == "score":
        return set(REQUIRED_PRED) | set(OPTIONAL_PRED) | set(EXTRA_KEYS), set(REQUIRED_PRED)
    if task == "step30":
        return {TRACE_KEY}, {TRACE_KEY}
    raise GuardViolation("unknown task")


def write_payload_npz(path: Path, arrays: Mapping[str, np.ndarray], task: str = "score") -> None:
    allowed, required = _payload_keys(task)
    if set(arrays) - allowed or required - set(arrays):
        raise GuardViolation("payload keys refused")
    clean = {}
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype != np.float64:
            raise GuardViolation(f"payload {k} must be float64")
        clean[k] = a
    with open(path, "xb") as fh:
        np.savez(fh, **clean)


def load_payload_npz(path: str | Path, task: str = "score") -> dict[str, np.ndarray]:
    """allow_pickle=False, exact key set, float64 only (object arrays are refused by numpy and here)."""
    allowed, required = _payload_keys(task)
    out = {}
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if keys - allowed or required - keys:
            raise GuardViolation("payload keys refused")
        for k in keys:
            a = z[k]
            if a.dtype != np.float64:
                raise GuardViolation(f"payload {k} must be float64")
            out[k] = a
    return out


# ---------------------------------------------------------------------------
# JSON hygiene
# ---------------------------------------------------------------------------

def json_ready(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Non-finite floats become None and are listed under ``nonfinite_metrics`` (+inf loss downstream)."""
    out: dict[str, Any] = {}
    bad: list[str] = []
    for k, v in metrics.items():
        if isinstance(v, (bool, np.bool_)):
            out[k] = bool(v)
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        elif isinstance(v, (float, np.floating)):
            if math.isfinite(float(v)):
                out[k] = float(v)
            else:
                out[k] = None
                bad.append(k)
        elif isinstance(v, Mapping):
            out[k] = json_ready(v)
        elif v is None or isinstance(v, str):
            out[k] = v
        else:
            raise GuardViolation(f"metric {k} is not JSON-ready")
    if bad:
        out["nonfinite_metrics"] = sorted(bad)
    return out


# ---------------------------------------------------------------------------
# Evaluator subprocess (python -I -B)
# ---------------------------------------------------------------------------

_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from mic_agent.afm_3_5_phase2_score import evaluator_main; "
    "raise SystemExit(evaluator_main(sys.argv[2:]))"
)
_ARGS = {"--mode": "mode", "--task": "task", "--case-seed": "case_seed", "--condition": "condition",
         "--npz": "npz", "--interval-scale": "interval_scale"}


def _parse_args(argv: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    it = iter(argv)
    for flag in it:
        if flag not in _ARGS or _ARGS[flag] in out:
            raise GuardViolation("unknown or repeated scorer argument")
        out[_ARGS[flag]] = next(it)
    if out.get("mode") not in (DEV_SPLIT, FIXTURE_SPLIT) or out.get("task") not in ("score", "step30"):
        raise GuardViolation("bad scorer mode or task")
    if not {"case_seed", "condition", "npz"} <= set(out):
        raise GuardViolation("missing scorer argument")
    return out


def _gated_truth(mode: str, case_seed: int, condition: str) -> SyntheticTruth:
    """Seed gate, then (design_dev) pinned S1 verify_state + stage lock, then the exact S1 truth stream."""
    split, seed = check_seed(mode, case_seed, fixture=mode == FIXTURE_SPLIT)
    if condition not in CONDITIONS:
        raise GuardViolation("unknown condition")
    assert_env_salt_free(os.environ)
    if mode == DEV_SPLIT:
        try:
            ledger, _fm = verify_state(production_layout())
        except (LedgerError, OSError, KeyError) as exc:
            raise GuardViolation(f"ledger verification failed: {exc}") from None
        require_stage(list(ledger["completed_gates"]), "synthetic", DEV_SPLIT)
    key = _stream_key(split)  # public label only: design_dev or fixture (salted splits raise)
    truth_seed = derive_stream_seed(key, split, seed, "truth")
    truth = make_synthetic_truth(truth_seed, bulk_p=1)
    del truth_seed, key
    return truth


def _sigma_df_fn(mode: str):
    if mode == DEV_SPLIT:
        sig, _si, src = load_empirical_noise_profile(verify_noise_csv(production_layout().noise_csv))
        if src != "empirical_csv":
            raise GuardViolation("empirical noise profile required")
        return sig, "empirical_csv"
    return None, "none_fixture"


def evaluator_main(argv: Sequence[str]) -> int:
    out = sys.stdout
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        out.write(strict_dumps({"ok": False, "error": "scorer must run under python -I -B"}) + "\n")
        return 3
    try:
        a = _parse_args(argv)
        seed = int(a["case_seed"])
        truth = _gated_truth(a["mode"], seed, a["condition"])
        payload = load_payload_npz(a["npz"], a["task"])
        if a["task"] == "score":
            scale = float(a["interval_scale"]) if "interval_scale" in a else None
            m = score_truth(truth, payload, sampled_xy=payload.get("sampled_xy"),
                            phase_rms_rad=payload.get("phase_rms_rad"), interval_scale=scale)
            if "obs_cmd" in payload:
                m["deconv"] = deconv_metrics(truth, a["condition"], payload["obs_cmd"], payload.get("col_xyz_df"))
            res = {"ok": True, "metrics": json_ready(m)}
        else:
            sig, sig_src = _sigma_df_fn(a["mode"])
            res = {"ok": True, "metrics": json_ready(step30_case(truth, a["condition"], payload[TRACE_KEY], sig,
                                                                 sigma_source=sig_src))}
        del truth
    except (GuardViolation, AssertionError, ValueError) as exc:
        res = {"ok": False, "error": f"refused: {exc}"[:500]}
    except Exception as exc:  # fail closed without leaking values
        res = {"ok": False, "error": f"scorer error: {type(exc).__name__}"}
    out.write(strict_dumps(res) + "\n")
    out.flush()
    return 0 if res["ok"] else 2


def run_evaluator(mode: str, task: str, case_seed: int, condition: str, arrays: Mapping[str, np.ndarray], *,
                  interval_scale: float | None = None, timeout_s: float = SUBPROCESS_TIMEOUT_S) -> dict[str, Any]:
    """Write a private NPZ, run the isolated evaluator and return its JSON metrics. Always cleans up."""
    tmp = tempfile.mkdtemp(prefix="mic35_score_")
    os.chmod(tmp, 0o700)
    proc = None
    try:
        npz = Path(tmp) / "pred.npz"
        write_payload_npz(npz, arrays, task)
        src_dir = str(Path(__file__).resolve().parents[1])
        argv = ["--mode", mode, "--task", task, "--case-seed", str(int(case_seed)), "--condition", condition,
                "--npz", str(npz)]
        if interval_scale is not None:
            argv += ["--interval-scale", repr(float(interval_scale))]
        cmd = [sys.executable, "-I", "-B", "-c", _BOOT, src_dir, *argv]
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=evaluator_env(), cwd="/")
        stdout, _stderr = proc.communicate(timeout=timeout_s)
        lines = [ln for ln in stdout.splitlines() if ln.strip()]
        if len(lines) != 1:
            raise GuardViolation(f"scorer returned no result (exit {proc.returncode})")
        res = strict_loads(lines[0], max_depth=8)
        if not isinstance(res, dict) or res.get("ok") is not True:
            raise GuardViolation(str(res.get("error") if isinstance(res, dict) else "bad scorer reply"))
        return res["metrics"]
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        shutil.rmtree(tmp, ignore_errors=True)


def _failed(case_seed: int, condition: str, split: str, reason: str) -> dict[str, Any]:
    return {"schema": SCORE_SCHEMA, "split": split, "case_seed": int(case_seed), "condition": condition,
            "status": "failed", "error": reason[:500], "total_nrmse": None, "apex_nrmse": None, "bulk_nrmse": None,
            "static_ok": False, "dynamic_ok": False, "force_ok": False,
            "nonfinite_metrics": ["total_nrmse", "apex_nrmse", "bulk_nrmse"]}


def _score(split: str, case_seed: int, condition: str, obs: Sequence[Any], recon: Any,
           interval_scale: float | None) -> dict[str, Any]:
    check_seed(split, case_seed, fixture=split == FIXTURE_SPLIT)  # refuse before any work
    if condition not in CONDITIONS:
        raise GuardViolation("unknown condition")
    try:
        meas = as_measurements(obs)
        check_obs_ledger(meas)
        arrays = prediction_payload(meas, recon)
    except (GuardViolation, ValueError, TypeError, AttributeError, KeyError, np.linalg.LinAlgError) as exc:
        return _failed(case_seed, condition, split, f"prediction failed: {type(exc).__name__}: {exc}")
    try:
        metrics = run_evaluator(split, "score", case_seed, condition, arrays, interval_scale=interval_scale)
    except subprocess.TimeoutExpired:
        return _failed(case_seed, condition, split, "scorer timeout")
    except GuardViolation as exc:
        return _failed(case_seed, condition, split, f"scorer refused: {exc}")
    status = "ok" if not metrics.get("nonfinite_metrics") else "nonfinite"
    return {"schema": SCORE_SCHEMA, "split": split, "case_seed": int(case_seed), "condition": condition,
            "status": status, **metrics}


def score_dev(case_seed: int, condition: str, obs: Sequence[Any], recon: Any) -> dict[str, Any]:
    """Runner entry point for ``design_dev`` 10-19 only. Returns a JSON-ready dict.

    Seed/condition gate violations raise ``GuardViolation`` (a runner bug, never silently scored).
    Reconstruction or scorer failures return ``status="failed"`` with null losses (count as +inf).
    KeyboardInterrupt propagates after the evaluator subprocess is killed and the NPZ removed."""
    return _score(DEV_SPLIT, case_seed, condition, obs, recon, None)


def score_fixture(case_seed: int, condition: str, obs: Sequence[Any], recon: Any,
                  interval_scale: float | None = None) -> dict[str, Any]:
    """Test-only twin of ``score_dev`` on the fixture registry (900000-900009)."""
    return _score(FIXTURE_SPLIT, case_seed, condition, obs, recon, interval_scale)


# ---------------------------------------------------------------------------
# Step 3.0 oracle decomposition (evaluator side, dev diagnostics only)
# ---------------------------------------------------------------------------

def _measurements_from_cmd(obs_cmd: np.ndarray, extra: np.ndarray) -> list[ProbeMeasurement]:
    """Rebuild ProbeMeasurement from the public trace arrays: obs_cmd columns x,y,z,dwell,time,df and
    extra columns index,current,amplitude,phase."""
    return [ProbeMeasurement(measurement_index=int(e[0]), time_s=float(c[4]), dwell_s=float(c[3]),
                             command_x_a=float(c[0]), command_y_a=float(c[1]), command_z_a=float(c[2]),
                             current_na=float(e[1]), frequency_shift_hz=float(c[5]), amplitude_pm=float(e[2]),
                             phase_error_rad=float(e[3])) for c, e in zip(obs_cmd, extra)]


def trace_arrays(obs: Sequence[ProbeMeasurement]) -> np.ndarray:
    """(257, 10) float64 public trace: x,y,z,dwell,time,df,index,current,amplitude,phase."""
    return np.array([[o.command_x_a, o.command_y_a, o.command_z_a, o.dwell_s, o.time_s, o.frequency_shift_hz,
                      o.measurement_index, o.current_na, o.amplitude_pm, o.phase_error_rad] for o in obs],
                    dtype=np.float64)


def _recon(cols, sigma_df_fn, *, z_fit_min: float = 8.0, oracle_bulk=None):
    params = ProbeDynamicsParams()
    kw = dict(k_n_per_m=params.k_n_per_m, f0_hz=params.f0_hz, amplitude_pm=params.amplitude_pm,
              z_fit_min=z_fit_min, sigma_df_fn=sigma_df_fn, **BASELINE_ARM_CFG)
    if oracle_bulk is None:
        return reconstruct_3d_potentials(cols, **kw)
    # Evaluator-side only: replace the pooled bulk fit by the true bulk model for this call.
    with mock.patch.object(_bl, "fit_pooled_bulk_vdw", lambda *_a, **_k: oracle_bulk):
        return reconstruct_3d_potentials(cols, **kw)


def _core(m: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("total_nrmse", "apex_nrmse", "bulk_nrmse", "total_bias_nrmse", "total_centred_nrmse",
            "apex_bias_nrmse", "apex_centred_nrmse", "bulk_bias_nrmse", "total_near_nrmse", "total_mid_nrmse",
            "total_far_nrmse", "apex_near_nrmse", "apex_mid_nrmse", "apex_far_nrmse", "bulk_near_nrmse",
            "bulk_far_nrmse", "df_clean_rmse_hz", "defect1_loc_err_a", "defect1_depth_err_ev",
            "max_pos_force_gradient_n_per_m", "max_abs_force_nn", "static_ok", "dynamic_ok", "force_ok",
            "mean_phase_residual_rms_rad")
    return {k: m[k] for k in keys}


def step30_case(truth: SyntheticTruth, condition: str, trace: np.ndarray, sigma_df_fn=None, *,
                sigma_source: str = "none") -> dict[str, Any]:
    """Step 3.0 decomposition of the baseline on one public trace. Returns scalars only."""
    if trace.ndim != 2 or trace.shape != (PAID_STEPS + 1, 10):
        raise GuardViolation("step30 needs the (257, 10) public trace array")
    obs = _measurements_from_cmd(trace[:, :6], trace[:, 6:])
    check_obs_ledger(obs)
    tf = truth_fields(truth)
    qxy, z = tf["qxy"], tf["z"]
    params = ProbeDynamicsParams()
    cols_on = deconvolve_sequence_dynamics(obs, params=params, correct_dynamics=True)
    cols_off = deconvolve_sequence_dynamics(obs, params=params, correct_dynamics=False)
    recons = {"base": _recon(cols_on, sigma_df_fn), "dyn_off": _recon(cols_off, sigma_df_fn),
              "zfit11": _recon(cols_on, sigma_df_fn, z_fit_min=11.0),
              "oracle_bulk": _recon(cols_on, sigma_df_fn, oracle_bulk=truth.bulk_model())}
    out: dict[str, Any] = {"schema": STEP30_SCHEMA, "condition": condition, "sigma_df_source": sigma_source}
    sites = np.array([(c.x_a, c.y_a) for c in cols_on], dtype=float)
    for name, rec in recons.items():
        pred = {**rec.predict_potentials(qxy, z), **rec.predict_observables(qxy, z)}
        m = score_arrays(tf, pred, sampled_xy=sites,
                         phase_rms_rad=np.array([c.phase_residual_rms_rad for c in rec.columns]))
        out[name] = _core(m)
        cmd = obs_cmd_array(obs)
        colx = np.vstack([np.column_stack([np.full(len(c.z_act_a), c.x_a), np.full(len(c.z_act_a), c.y_a),
                                           c.z_act_a, c.df_eq_hz]) for c in rec.columns])
        out[name].update({(k if k.startswith("deconv") else f"deconv_{k}"): v
                          for k, v in deconv_metrics(truth, condition, cmd, colx).items()})
    # At-site error (no lateral interpolation): base recon at the sampled XY vs truth there,
    # normalised by the full-grid truth span so it is comparable with the headline NRMSE.
    ts = truth_fields(truth, qxy=sites, z=z)
    ps = recons["base"].predict_potentials(sites, z)
    site: dict[str, Any] = {}
    for fld, key in (("total", "u_total_ev"), ("apex", "u_apex_ev"), ("bulk", "u_bulk_ev")):
        span = float(np.ptp(tf[key])) or 1.0
        site[f"{fld}_at_site_nrmse"] = float(np.sqrt(np.mean((ps[key] - ts[key]) ** 2))) / span
    out["base_at_sites"] = site
    # True-column XY interpolation floor: TPS (as Reconstruction3D) of the TRUE profiles at the same sites.
    floor: dict[str, Any] = {}
    for fld, key in (("total", "u_total_ev"), ("apex", "u_apex_ev")):
        rbf = RBFInterpolator(sites, ts[key], kernel="thin_plate_spline", smoothing=1e-6)
        floor[f"{fld}_true_xy_interp_nrmse"] = nrmse(np.asarray(rbf(qxy), dtype=float), tf[key])
    out["true_xy_interp_floor"] = floor
    return out


def run_step30(mode: str, case_seed: int, condition: str, obs: Sequence[Any]) -> dict[str, Any]:
    check_seed(mode, case_seed, fixture=mode == FIXTURE_SPLIT)
    meas = as_measurements(obs)
    check_obs_ledger(meas)
    return run_evaluator(mode, "step30", case_seed, condition, {TRACE_KEY: trace_arrays(meas)})


def obs_dicts(obs: Sequence[ProbeMeasurement]) -> list[dict[str, Any]]:
    return [asdict(o) for o in obs]
