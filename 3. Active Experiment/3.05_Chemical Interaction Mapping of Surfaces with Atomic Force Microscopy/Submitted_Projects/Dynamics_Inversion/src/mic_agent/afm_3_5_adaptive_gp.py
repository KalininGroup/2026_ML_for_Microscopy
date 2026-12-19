# SPDX-License-Identifier: MIT
"""``physics_gp_adaptive_z`` (Challenge 3.5 S2 hybrid contender): exact operator-GP + A-optimal mini-sweeps.

Public interface (``afm_3_5_phase2_runner`` contract)
----------------------------------------------------
* ``execute(arm, reset, measure, *, strategy_seed=None, config=None) -> (obs, eig, recon)``
* ``reconstruct(obs, *, config=None) -> recon`` (deterministic; ``execute`` returns exactly ``reconstruct(obs)``;
  works on any prefix of whole columns, revisits and non-contiguous sweeps)
* ``predicted_eig_for_trace(obs, *, config=None) -> list[float]`` (one value per paid step, nat/s, using only
  observations strictly before each column; for the P-2 rescan of existing uniform traces)
* ``predicted_eig_for_execution(obs, *, config=None) -> list[float]`` (exact replay of the 256 EIGs ``execute``
  logged for a deployed trace of this arm, same chronology, refits and batches; used for deployed traces)
* ``DEFAULT_CONFIG`` (JSON-serialisable fixed hyper-parameters). ``config`` is flat: DEFAULT_CONFIG fields (all or
  a subset) plus ``sigma_df_fn`` (empirical sigma_df(z) supplied by the runner) and ``observer_prior`` (scaffold
  observer). A nested ``{"gp": {...}}`` override form is also accepted but never mixed with flat fields (``_cfg``).

Design
------
1. Dynamics: the frozen baseline PI-PLL + Z-settling deconvolution with *nominal* public parameters only
   (``deconvolve_column_dynamics``), run incrementally column by column in time order (contiguous same-XY steps
   form a column; a later revisit starts a new column from the carried state). Settled ``z_act`` is used for df
   and current. Single-step columns keep the raw df and still propagate the PLL/stage state.
2. Model: ``afm_3_5_adaptive_gp_model`` (exact Cholesky, N <= 256). Bulk ``C(x,y) b_delta(z)`` (p = 1 plane) +
   linearised log-delta direction; short-range ``sum_j g_j(x,y) psi_j(z)``: a 7-term exponential dictionary
   (l_j = lambda * geomspace(1/8, 2), each basis RMS-normalised over [0.1, 29] A) whose coefficients are shared
   trend (kappa0) + Matern-5/2 residual fields. Bulk coefficients are updated only by observations at settled
   z >= ``beta_z_min_a`` (8 A) of unique-XY sites with >= 2 settled z >= 8 A points (no fallback); every
   observation informs the short-range field, and the joint posterior covariance (incl. beta cross terms)
   feeds ``sigma_total_ev`` / ``sigma_apex_ev``.
3. Noise: heteroscedastic ``sigma_df(z)^2 + (rho_dyn |df_eq - df_obs|)^2 + (rho_model |df_eq|)^2 + floor^2``
   (rho_dyn = 0.3: the deconvolved value is trusted to 30% of its dynamics correction). Pre-measure EIG uses the
   predicted |df| and no correction term.
4. Hyper-parameters (delta, lambda, tau, l_xy) by two rounds of coordinate ascent of the log marginal likelihood
   on fixed public grids (delta on the beta-eligible observations only), then a two-pass C_hat for the log-delta
   direction (a Gauss-Newton/Laplace step, so delta uncertainty propagates jointly).
5. Giessibl regulariser: after the fit, any sampled site whose posterior mean violates
   ``-U'' >= giessibl_eta * k`` (static stability margin) gets a virtual curvature observation at its worst z
   (value ``-giessibl_eta * k``, SD ``giessibl_sd * k``), max ``giessibl_rounds`` rounds. Outputs are never clipped.
6. Schedule: scaffold of 9 exact mesh sites (3 x 3 at indices {5, 21, 37}) x the 16 public descending cubic levels
   (144 steps, observer EIG from ``NominalEIGObserver``), full refit, then 22 descending near-contact mini-sweeps
   (21 x [3.2, 1.8, 0.9, 0.4, 0.1] A + one 7-level sweep from 7.0 A to spend exactly 112 steps) at exact
   ``candidate_mesh_43()`` sites (indices 0, 3, ..., 42; 225 candidates) chosen greedily by the A-optimal block
   reduction of integrated posterior variance of U_total and U_apex (each normalised by its current predicted
   range) on an 11 x 11 x 25 quadrature grid (coarse quadrature, disclosed). Per-step EIG
   ``0.5 log1p(var_df / noise) / 0.05`` conditioned on all earlier probes is logged before each sweep is
   measured. Hyper-parameters are re-profiled every ``refit_every_sweeps`` sweeps, otherwise re-conditioned.
7. Predictions: U fields and SDs from the posterior over theta(x, y) (exact zero at 29 A for any z subset);
   df through the exact operator on the posterior mean; current by per-column log-current interpolation in
   settled z (constant beyond each column's measured support) and Matern-weighted XY smoothing.

Measured on the S1 fixture evaluator only (fixture seeds, clean, toy-independent truth stays evaluator-side):
policy wall ~2.3 s per episode single-thread; tests: forward operator vs independent quadrature and force
integration, exact budget/mesh/feasibility, gauge and bounds, revisits/non-contiguous/singleton columns,
incremental == batch, bulk-eligibility cut, EIG vs brute-force conditioning, past-only trace EIG, Giessibl
virtual constraints, one S1 fixture episode.

Fixed hyper-parameters: see ``DEFAULT_CONFIG``. No truth, seed, case id, condition, file name or twin constant
is read; lambda_Au = 0 (a low-signal site is only a sample).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mic_agent.afm_3_5_adaptive_gp_model import (
    K_EV_PER_A2,
    Z_FAR_A,
    Features,
    OperatorGP,
    matern52,
)
from mic_agent.afm_3_5_baseline import (
    ANCHOR_XYZ,
    FULL_XY_BOUNDS_A,
    FULL_Z_BOUNDS_A,
    DeconvolvedColumn,
    ProbeDynamicsParams,
    ProbeMeasurement,
    candidate_mesh_43,
    deconvolve_column_dynamics,
    group_observations_into_columns,
    load_empirical_noise_profile,
    make_schedule_from_sites,
    settle_first_order,
    simulate_probe_step,
)

ARM = "physics_gp_adaptive_z"
PAID_STEPS = 256
STEP_DWELL_S = 0.05

DEFAULT_CONFIG: dict[str, Any] = {
    "ratios": [0.125, 0.198, 0.315, 0.5, 0.794, 1.26, 2.0],  # geometric dictionary, l_j = lambda * ratio_j
    "tau_ratio_power": 0.0,  # tau_j = tau / ratio_j ** power (longer bases get less prior amplitude)
    "kappa0": 1.0,  # shared-trend variance relative to the Matern residual
    "prior_c_sd": 1000.0,  # eV A, vague prior on bulk plane coefficients
    "prior_logdelta_sd": 1.0,
    "delta_grid": [0.6, 0.9, 1.35, 2.0, 3.0, 4.5, 6.7, 10.0, 15.0, 22.0, 33.0],
    "lam_grid": [0.45, 0.6, 0.8],
    "tau_grid": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0],
    "lxy_grid": [1.0, 1.6, 2.5, 4.0],
    "hyp_init": {"delta": 4.5, "lam": 0.6, "tau": 0.01, "lxy": 2.5},
    "rho_dyn": 0.3,
    "rho_model": 0.002,
    "noise_floor_hz": 1e-3,
    "bulk_z_min_a": 8.0,
    "bulk_min_points": 2,
    "beta_z_min_a": 8.0,  # observations of bulk-eligible sites at settled z >= this update beta (all update g_j)
    "giessibl_eta": 0.5,
    "giessibl_sd": 0.1,
    "giessibl_rounds": 2,
    "scaffold_idx": [[5, 5], [21, 5], [37, 5], [37, 21], [21, 21], [5, 21], [5, 37], [21, 37], [37, 37]],
    "scaffold_levels": None,  # None = the public 16 descending cubic levels (afm_3_5_baseline)
    "sweep_master_levels": [13.0, 10.0, 7.0, 5.0, 3.2, 1.8, 0.9, 0.4, 0.1],
    "sweep_len": 5,
    "refit_every_sweeps": 8,
    "trace_refit_every_groups": 4,
    "cand_stride": 3,
    "quad_n_xy": 11,
    "quad_n_z": 25,
    "chunk": 256,
}
_RUNTIME_KEYS = {"sigma_df_fn", "observer_prior"}
_NESTED_KEY = "gp"


class GPPolicyError(RuntimeError):
    """Contract breach inside the contender (the runner fails the episode closed)."""


def _cfg(config: Mapping[str, Any] | None) -> tuple[dict[str, Any], Callable, Any]:
    """Validate a policy config. Returns (gp hyper-parameters, sigma_df_fn, observer_prior).

    Two accepted shapes, never mixed:

    * flat (integration contract): any subset of ``DEFAULT_CONFIG`` fields at top level plus optional
      ``sigma_df_fn`` / ``observer_prior``; consumers may pass ``{**DEFAULT_CONFIG, "sigma_df_fn": f}`` directly;
    * nested (unit tests): ``{"gp": {<DEFAULT_CONFIG overrides>}, "sigma_df_fn": ..., "observer_prior": ...}``.

    Unknown keys, a mix of ``gp`` with flat fields, ``bulk_min_points`` < 2 (or non-integer) and
    ``bulk_z_min_a`` < 8 A are refused. ``beta_z_min_a`` is a separate within-site cut in [0, 29] A (e.g. 0.1):
    it only limits which observations of an already bulk-eligible site update beta; site eligibility always
    needs >= ``bulk_min_points`` settled z >= ``bulk_z_min_a`` points.

    "Settled" z means ``z_act``: the end-of-dwell stage position predicted from the public command history by
    the nominal first-order Z-settling law ``z = z_cmd + (z_prev - z_cmd) exp(-dwell / tau_z)`` with the public
    nominal ``tau_z = 0.015 s`` (``afm_3_5_baseline.predict_stage_z_trajectory`` chained across columns). It is a
    model of the stage, never a measured or hidden value.
    """
    cfg = dict(config or {})
    gp_keys = set(DEFAULT_CONFIG)
    unknown = set(cfg) - _RUNTIME_KEYS - gp_keys - {_NESTED_KEY}
    if unknown:
        raise GPPolicyError(f"unknown config keys {sorted(unknown)}")
    flat = {k: cfg[k] for k in cfg if k in gp_keys}
    if _NESTED_KEY in cfg:
        if flat:
            raise GPPolicyError("config mixes nested 'gp' overrides with flat DEFAULT_CONFIG fields")
        over = dict(cfg.get(_NESTED_KEY) or {})
    else:
        over = flat
    bad = set(over) - gp_keys
    if bad:
        raise GPPolicyError(f"unknown gp config keys {sorted(bad)}")
    gp = copy.deepcopy(DEFAULT_CONFIG)
    gp.update(copy.deepcopy(over))
    bmp = gp["bulk_min_points"]
    if isinstance(bmp, bool) or not isinstance(bmp, int) or bmp < 2:
        raise GPPolicyError("bulk_min_points must be an integer >= 2")
    for key, lo in (("bulk_z_min_a", 8.0), ("beta_z_min_a", 0.0)):
        v = gp[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) \
                or float(v) < lo or float(v) > Z_FAR_A:
            raise GPPolicyError(f"{key} must be a finite number in [{lo}, {Z_FAR_A}] A")
    sig = cfg.get("sigma_df_fn")
    if sig is None:
        sig = load_empirical_noise_profile(None)[0]  # baseline generic fallback (no data values)
    elif not callable(sig):
        raise GPPolicyError("sigma_df_fn must be callable")
    return gp, sig, cfg.get("observer_prior")


# ---------------------------------------------------------------------------
# Incremental deconvolution and data assembly
# ---------------------------------------------------------------------------

def _deconvolve_group(grp: Sequence[ProbeMeasurement], state: tuple[complex, float, float],
                      params: ProbeDynamicsParams) -> tuple[DeconvolvedColumn, tuple[complex, float, float]]:
    u, b, z = state
    if len(grp) >= 2:
        col, u2, b2, z2 = deconvolve_column_dynamics(grp, u, b, z, params=params, correct_dynamics=True)
        return col, (u2, b2, z2)
    o = grp[0]
    df = float(o.frequency_shift_hz)
    u2, b2, z2, _d, _a, ph = simulate_probe_step(u, b, z, float(o.command_z_a), float(o.dwell_s),
                                                 lambda s: np.full_like(np.asarray(s, dtype=float), df), params,
                                                 method="exp_midpoint", n_sub=25)
    col = DeconvolvedColumn(
        x_a=float(o.command_x_a), y_a=float(o.command_y_a), z_cmd_a=np.array([o.command_z_a], float),
        z_act_a=np.array([settle_first_order(z, float(o.command_z_a), float(o.dwell_s), params.tau_z_s)]),
        df_obs_hz=np.array([df]), df_eq_hz=np.array([df]), current_na=np.array([o.current_na], float),
        phase_obs_rad=np.array([o.phase_error_rad], float), phase_pred_rad=np.array([ph]),
        phase_residual_rms_rad=float(abs(o.phase_error_rad - ph)))
    return col, (u2, b2, z2)


def _same_xy(a: ProbeMeasurement, b: ProbeMeasurement) -> bool:
    return abs(a.command_x_a - b.command_x_a) <= 1e-9 and abs(a.command_y_a - b.command_y_a) <= 1e-9


def _check_obs(obs: Sequence[ProbeMeasurement]) -> None:
    for o in obs:
        if not isinstance(o, ProbeMeasurement):
            raise GPPolicyError("observations must be ProbeMeasurement")
        vals = (o.time_s, o.dwell_s, o.command_x_a, o.command_y_a, o.command_z_a, o.current_na,
                o.frequency_shift_hz, o.amplitude_pm, o.phase_error_rad)
        if not all(math.isfinite(float(v)) for v in vals):
            raise GPPolicyError("non-finite observation")


class _Session:
    """Time-ordered observations, deconvolved columns, current hyper-parameters and the conditioned GP."""

    def __init__(self, reset: ProbeMeasurement, gp_cfg: dict[str, Any], sigma_df_fn: Callable) -> None:
        _check_obs([reset])
        self.cfg = gp_cfg
        self.sig = sigma_df_fn
        self.params = ProbeDynamicsParams()  # nominal public calibration only
        self.reset = reset
        self.groups: list[list[ProbeMeasurement]] = []
        self.cols: list[DeconvolvedColumn] = []
        self.starts: list[tuple[complex, float, float]] = []
        self.state = (1.0 + 0j, float(reset.frequency_shift_hz), float(reset.command_z_a))
        self.hyp = dict(gp_cfg["hyp_init"])
        self.c_hat: np.ndarray | None = None
        self.virtual: list[tuple[int, float]] = []  # (unique-site index, z) virtual Giessibl constraints
        self.diag: dict[str, Any] = {"n_refits": 0, "n_virtual": 0, "giessibl_rounds_used": 0}
        self.gp: OperatorGP | None = None
        self.feat: Features | None = None

    # ---------------------------------------------------------------- data
    def add(self, obs: Sequence[ProbeMeasurement]) -> None:
        """Append paid observations in time order. Contiguous same-XY steps (also across calls) form one column,
        deconvolved once from the PLL/stage state carried out of the previous column."""
        _check_obs(obs)
        chunks: list[list[ProbeMeasurement]] = []
        for o in obs:
            if chunks and _same_xy(chunks[-1][-1], o):
                chunks[-1].append(o)
            else:
                chunks.append([o])
        for chunk in chunks:
            if self.groups and _same_xy(self.groups[-1][-1], chunk[0]):
                grp = self.groups.pop() + chunk
                self.cols.pop()
                st = self.starts.pop()
            else:
                grp, st = list(chunk), self.state
            col, self.state = _deconvolve_group(grp, st, self.params)
            self.groups.append(grp)
            self.cols.append(col)
            self.starts.append(st)

    add_all = add

    @property
    def n_paid(self) -> int:
        return sum(len(g) for g in self.groups)

    def arrays(self) -> dict[str, np.ndarray]:
        keys: dict[tuple[float, float], int] = {}
        sites: list[tuple[float, float]] = []
        sidx, z, dfe, dfo, cur = [], [], [], [], []
        for c in self.cols:
            k = (round(float(c.x_a), 9), round(float(c.y_a), 9))
            if k not in keys:
                keys[k] = len(sites)
                sites.append((float(c.x_a), float(c.y_a)))
            n = len(c.z_act_a)
            sidx.extend([keys[k]] * n)
            z.extend(c.z_act_a.tolist())
            dfe.extend(c.df_eq_hz.tolist())
            dfo.extend(c.df_obs_hz.tolist())
            cur.extend(c.current_na.tolist())
        z_a = np.asarray(z, float)
        sidx_a = np.asarray(sidx, int)
        far = np.bincount(sidx_a, weights=(z_a >= self.cfg["bulk_z_min_a"]).astype(float),
                          minlength=len(sites)) if len(sites) else np.zeros(0)
        site_ok = far >= self.cfg["bulk_min_points"]
        beta_ok = (site_ok[sidx_a] & (z_a >= self.cfg["beta_z_min_a"])) if len(sites) else np.zeros(0, bool)
        return {"sites": np.asarray(sites, float).reshape(-1, 2), "sidx": sidx_a, "z": z_a,
                "df_eq": np.asarray(dfe, float), "df_obs": np.asarray(dfo, float), "cur": np.asarray(cur, float),
                "site_bulk_ok": site_ok, "bulk_ok": beta_ok}

    def noise_var(self, z: np.ndarray, df_ref: np.ndarray, corr: np.ndarray | None) -> np.ndarray:
        c = self.cfg
        sd = np.asarray(self.sig(np.asarray(z, float)), float).reshape(np.shape(z))
        v = sd ** 2 + (c["rho_model"] * np.abs(df_ref)) ** 2 + c["noise_floor_hz"] ** 2
        if corr is not None:
            v = v + (c["rho_dyn"] * np.abs(corr)) ** 2
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            raise GPPolicyError("noise variance must be finite and positive")
        return v

    # ---------------------------------------------------------------- model building
    def _taus(self, tau: float, D: int) -> np.ndarray:
        r = np.asarray(self.cfg["ratios"], float)
        return np.concatenate([[0.0, 0.0], tau / r ** self.cfg["tau_ratio_power"]])[:D]

    def _b_diag(self) -> np.ndarray:
        c = self.cfg
        return np.array([c["prior_c_sd"] ** 2] * 3 + [c["prior_logdelta_sd"] ** 2], float)

    def _build(self, hyp: Mapping[str, float], c_hat: np.ndarray | None, *, subset: np.ndarray | None = None,
               with_virtual: bool = True) -> tuple[OperatorGP, Features]:
        d = self.arrays()
        feat = Features(hyp["delta"], hyp["lam"], self.cfg["ratios"])
        O = feat.op(d["z"]) if len(d["z"]) else np.zeros((0, feat.D))
        y = d["df_eq"]
        nv = self.noise_var(d["z"], d["df_eq"], d["df_eq"] - d["df_obs"])
        sidx, ok = d["sidx"], d["bulk_ok"]
        if subset is not None:
            O, y, nv, sidx, ok = O[subset], y[subset], nv[subset], sidx[subset], ok[subset]
        if with_virtual and self.virtual and subset is None:
            vs = np.array([v[0] for v in self.virtual], int)
            vz = np.array([v[1] for v in self.virtual], float)
            eta, sd = self.cfg["giessibl_eta"], self.cfg["giessibl_sd"]
            O = np.vstack([O, feat.d2(vz)])
            y = np.concatenate([y, np.full(len(vs), -eta * K_EV_PER_A2)])
            nv = np.concatenate([nv, np.full(len(vs), (sd * K_EV_PER_A2) ** 2)])
            sidx = np.concatenate([sidx, vs])
            ok = np.concatenate([ok, np.zeros(len(vs), bool)])
        gp = OperatorGP(d["sites"], sidx, O, y, nv, ok, tau=self._taus(hyp["tau"], feat.D), lxy=hyp["lxy"],
                        kappa0=self.cfg["kappa0"], b_diag=self._b_diag(), c_hat=c_hat)
        return gp, feat

    def _lml(self, hyp: Mapping[str, float], subset: np.ndarray | None) -> float:
        try:
            gp, _ = self._build(hyp, None, subset=subset, with_virtual=False)
            v = gp.log_ml()
        except (np.linalg.LinAlgError, ValueError):
            return -math.inf
        return v if math.isfinite(v) else -math.inf

    def _ascend(self, hyp: dict[str, float], key: str, grid: Sequence[float], subset: np.ndarray | None) -> None:
        best, best_v = hyp[key], -math.inf
        for g in grid:
            h = dict(hyp, **{key: float(g)})
            v = self._lml(h, subset)
            if v > best_v + 1e-9:
                best, best_v = float(g), v
        hyp[key] = best

    def refit(self) -> None:
        """Profile hyper-parameters on all data so far, then condition (two-pass C_hat)."""
        c = self.cfg
        d = self.arrays()
        hyp = dict(self.hyp)
        if len(d["z"]):
            e = np.flatnonzero(d["bulk_ok"])
            for _ in range(2):
                if e.size:
                    self._ascend(hyp, "delta", c["delta_grid"], e)
                self._ascend(hyp, "lam", c["lam_grid"], None)
                self._ascend(hyp, "tau", c["tau_grid"], None)
                self._ascend(hyp, "lxy", c["lxy_grid"], None)
            self.diag["n_refits"] += 1
        self.hyp = hyp
        self.c_hat = None
        self.condition()
        if self.gp is not None and self.gp.n and np.any(self.gp.E):
            self.c_hat = np.array(self.gp.beta[:3], float)
            self.condition()

    def condition(self) -> None:
        self.gp, self.feat = self._build(self.hyp, self.c_hat)

    def giessibl_regularise(self) -> None:
        """Virtual static-stability observations where the posterior mean is too concave (see docstring)."""
        c = self.cfg
        zg = np.linspace(FULL_Z_BOUNDS_A[0] + 0.1, Z_FAR_A, 290)
        for _ in range(int(c["giessibl_rounds"])):
            d = self.arrays()
            if not len(d["sites"]):
                return
            mean, _cov = self.gp.posterior(d["sites"])
            u2 = mean @ self.feat.d2(zg).T  # (S, Z)
            bad = np.flatnonzero(np.min(u2, axis=1) <= -c["giessibl_eta"] * K_EV_PER_A2)
            if bad.size == 0:
                return
            for s in bad:
                self.virtual.append((int(s), float(zg[int(np.argmin(u2[s]))])))
            self.diag["n_virtual"] = len(self.virtual)
            self.diag["giessibl_rounds_used"] += 1
            self.condition()

    # ---------------------------------------------------------------- planning helpers
    def settle_chain(self, z_cmds: Sequence[float]) -> np.ndarray:
        z = float(self.state[2])
        out = []
        for zc in z_cmds:
            z = settle_first_order(z, float(zc), STEP_DWELL_S, self.params.tau_z_s)
            out.append(z)
        return np.asarray(out, float)

    def block_stats(self, xy: tuple[float, float], z_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                                 np.ndarray]:
        """For a one-site block: operator rows O (L, D), latent df covariance, pre-measure noise, theta cov."""
        mean, cov = self.gp.posterior(np.array([xy], float))
        O = self.feat.op(z_pred)
        mu_df = O @ mean[0]
        C = O @ cov[0] @ O.T
        nv = self.noise_var(z_pred, mu_df, None)
        return O, 0.5 * (C + C.T), nv, cov[0]

    def block_eig(self, cmds: Sequence[Mapping[str, float]]) -> list[float]:
        """Per-step predicted EIG (nat/s) of a one-site command block, conditioned on all earlier probes."""
        xy = (float(cmds[0]["x_a"]), float(cmds[0]["y_a"]))
        if any((float(c["x_a"]), float(c["y_a"])) != xy for c in cmds):
            raise GPPolicyError("block_eig expects one XY site per block")
        z_pred = self.settle_chain([c["z_a"] for c in cmds])
        _O, C, nv, _ = self.block_stats(xy, z_pred)
        out = []
        for i, cmd in enumerate(cmds):
            var = float(C[i, i])
            if i:
                Ky = C[:i, :i] + np.diag(nv[:i])
                var -= float(C[i, :i] @ np.linalg.solve(Ky, C[:i, i]))
            eig = 0.5 * math.log1p(max(var, 0.0) / float(nv[i])) / float(cmd["dwell_s"])
            if not (math.isfinite(eig) and eig >= 0.0):
                raise GPPolicyError("non-finite predicted EIG")
            out.append(eig)
        return out


# ---------------------------------------------------------------------------
# Reconstruction object
# ---------------------------------------------------------------------------

@dataclass
class GPReconstruction:
    columns: list[DeconvolvedColumn]
    gp: OperatorGP
    feat: Features
    hyp: dict[str, float]
    cur_sites: np.ndarray
    cur_z: list[np.ndarray]
    cur_log: list[np.ndarray]
    cur_floor: float
    chunk: int
    diagnostics_gp: dict[str, Any]

    @staticmethod
    def _check(query_xy: Any, z_query_a: Any) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(query_xy, dtype=float)
        if q.ndim != 2 or q.shape[1] != 2 or not np.all(np.isfinite(q)):
            raise ValueError("query_xy must be a finite (M, 2) array")
        if np.any(q < FULL_XY_BOUNDS_A[0]) or np.any(q > FULL_XY_BOUNDS_A[1]):
            raise ValueError("query_xy outside the public XY bounds")
        z = np.linspace(0.1, Z_FAR_A, 101) if z_query_a is None else np.asarray(z_query_a, dtype=float).ravel()
        if not np.all(np.isfinite(z)) or np.any(z < FULL_Z_BOUNDS_A[0]) or np.any(z > FULL_Z_BOUNDS_A[1]):
            raise ValueError("z_query_a outside the public Z bounds")
        return q, z

    def _theta(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ms, cs = [], []
        for i in range(0, len(q), self.chunk):
            m, c = self.gp.posterior(q[i:i + self.chunk])
            ms.append(m)
            cs.append(c)
        D = self.feat.D
        return (np.concatenate(ms) if ms else np.zeros((0, D)), np.concatenate(cs) if cs else np.zeros((0, D, D)))

    def predict_potentials(self, query_xy: Any, z_query_a: Any = None) -> dict[str, np.ndarray]:
        """U fields (M, L) in eV, gauge U(29.0 A) = 0 for any z subset; SDs exactly 0 at 29.0 A."""
        q, z = self._check(query_xy, z_query_a)
        mean, cov = self._theta(q)
        e = self.feat.pot(z)  # (L, D)
        ea = e.copy()
        ea[:, :2] = 0.0
        eb = e - ea
        var_t = np.einsum("ld,qde,le->ql", e, cov, e)
        var_a = np.einsum("ld,qde,le->ql", ea, cov, ea)
        return {"u_total_ev": mean @ e.T, "u_apex_ev": mean @ ea.T, "u_bulk_ev": mean @ eb.T,
                "sigma_total_ev": np.sqrt(np.maximum(var_t, 0.0)), "sigma_apex_ev": np.sqrt(np.maximum(var_a, 0.0))}

    def predict_forces(self, query_xy: Any, z_query_a: Any = None) -> dict[str, np.ndarray]:
        q, z = self._check(query_xy, z_query_a)
        mean, _ = self._theta(q)
        return {"f_total_ev_per_a": -(mean @ self.feat.d1(z).T), "d2u_ev_per_a2": mean @ self.feat.d2(z).T}

    def predict_observables(self, query_xy: Any, z_query_a: Any = None) -> dict[str, np.ndarray]:
        """Clean equilibrium df (exact operator on the posterior mean) and current (column log-interp + kernel
        smoothing in XY, constant beyond each column's measured z support)."""
        q, z = self._check(query_xy, z_query_a)
        mean, _ = self._theta(q)
        df = mean @ self.feat.op(z).T
        if len(self.cur_sites):
            prof = np.vstack([np.interp(z, zs, ls) for zs, ls in zip(self.cur_z, self.cur_log)])  # (S, L)
            w = matern52(q, self.cur_sites, self.hyp["lxy"])
            w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
            cur = np.maximum(np.exp(w @ prof) - self.cur_floor, 0.0)
        else:
            cur = np.zeros_like(df)
        return {"df_hz": df, "current_na": cur}


def _current_model(sess: _Session) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], float]:
    d = sess.arrays()
    cur = d["cur"]
    pos = np.abs(cur[np.isfinite(cur)])
    floor = max(1e-12, 1e-3 * float(np.percentile(pos, 95))) if pos.size else 1e-12
    zs, ls = [], []
    for s in range(len(d["sites"])):
        m = d["sidx"] == s
        z, i = d["z"][m], np.maximum(cur[m], 0.0)
        uz, inv = np.unique(np.round(z, 9), return_inverse=True)
        li = np.bincount(inv, weights=np.log(i + floor)) / np.bincount(inv)
        zs.append(uz)
        ls.append(li)
    return d["sites"], zs, ls, floor


def _finish(sess: _Session) -> GPReconstruction:
    sess.refit()
    sess.giessibl_regularise()
    sites, zs, ls, floor = _current_model(sess)
    d = sess.arrays()
    diag = dict(sess.diag)
    diag.update({"hyp": dict(sess.hyp), "beta": sess.gp.beta.tolist(), "n_obs": int(len(d["z"])),
                 "n_sites": int(len(d["sites"])), "n_bulk_sites": int(np.sum(d["site_bulk_ok"])),
                 "log_ml": float(sess.gp.log_ml())})
    return GPReconstruction(columns=list(sess.cols), gp=sess.gp, feat=sess.feat, hyp=dict(sess.hyp),
                            cur_sites=sites, cur_z=zs, cur_log=ls, cur_floor=floor, chunk=int(sess.cfg["chunk"]),
                            diagnostics_gp=diag)


def reconstruct(obs: Sequence[ProbeMeasurement], *, config: Mapping[str, Any] | None = None) -> GPReconstruction:
    """Deterministic reconstruction from ``[reset] + paid observations`` (any prefix of whole columns)."""
    gp_cfg, sig, _ = _cfg(config)
    obs = list(obs)
    if len(obs) < 2:
        raise GPPolicyError("need the reset plus at least one paid observation")
    sess = _Session(obs[0], gp_cfg, sig)
    sess.add_all(obs[1:])
    return _finish(sess)


# ---------------------------------------------------------------------------
# Acquisition
# ---------------------------------------------------------------------------

def _mesh_sites(idx_pairs: Sequence[Sequence[int]]) -> list[tuple[float, float]]:
    mesh = candidate_mesh_43()
    out = []
    for ix, iy in idx_pairs:
        if not (isinstance(ix, int) and isinstance(iy, int) and 0 <= ix < len(mesh) and 0 <= iy < len(mesh)):
            raise GPPolicyError("mesh indices must be integers in [0, 42]")
        out.append((float(mesh[ix]), float(mesh[iy])))
    return out


def candidate_sites(stride: int) -> list[tuple[float, float]]:
    idx = list(range(0, 43, int(stride)))
    if idx[-1] != 42:
        idx.append(42)
    return _mesh_sites([(i, j) for j in idx for i in idx])


def _quadrature(cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    ax = np.linspace(1.0, 18.9, int(cfg["quad_n_xy"]))
    gx, gy = np.meshgrid(ax, ax, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()]), np.linspace(0.1, Z_FAR_A, int(cfg["quad_n_z"]))


def select_sweep_site(sess: _Session, levels: Sequence[float], cands: Sequence[tuple[float, float]],
                      quad: tuple[np.ndarray, np.ndarray]) -> tuple[tuple[float, float], np.ndarray]:
    """argmax over candidates of the block A-optimal reduction of the normalised integrated posterior variance
    of U_total and U_apex on the quadrature grid. Returns the site and all scores."""
    qxy, qz = quad
    gp, feat = sess.gp, sess.feat
    e = feat.pot(qz)
    ea = e.copy()
    ea[:, :2] = 0.0
    mean_q, _ = gp.posterior(qxy)
    rng_t = max(float(np.ptp(mean_q @ e.T)), 1e-6)
    rng_a = max(float(np.ptp(mean_q @ ea.T)), 1e-6)
    Emat = e.T @ e / rng_t ** 2 + ea.T @ ea / rng_a ** 2
    cxy = np.asarray(cands, float)
    z_pred = sess.settle_chain(levels)
    O = feat.op(z_pred)  # (L, D) (settling from the current end state; identical for every candidate)
    mean_s, cov_s = gp.posterior(cxy)
    P = np.empty((len(cxy), feat.D, feat.D))
    for k in range(len(cxy)):
        C = O @ cov_s[k] @ O.T
        nv = sess.noise_var(z_pred, O @ mean_s[k], None)
        Cy = 0.5 * (C + C.T) + np.diag(nv)
        P[k] = O.T @ np.linalg.solve(Cy, O)
    X = gp.cross(qxy, cxy)  # (Q, S, D, D)
    T = np.matmul(X, P[None])  # (Q, S, D, D)
    score = np.einsum("qsad,qsad->s", np.matmul(Emat[None, None], T), X)
    k = int(np.argmax(score))
    return (float(cxy[k, 0]), float(cxy[k, 1])), score


def _sweep_plan(n_rem: int, cfg: Mapping[str, Any]) -> list[list[float]]:
    L = int(cfg["sweep_len"])
    master = [float(v) for v in cfg["sweep_master_levels"]]
    n = n_rem // L
    r = n_rem - n * L
    plan = [master[-L:] for _ in range(n)]
    if r:
        if plan and L + r <= len(master):
            plan[-1] = master[-(L + r):]
        elif r >= 1 and r <= len(master):
            plan.append(master[-r:])
        else:
            raise GPPolicyError("sweep plan cannot spend the remaining steps")
    if sum(len(p) for p in plan) != n_rem:
        raise GPPolicyError("sweep plan does not spend the exact budget")
    return plan


def _measure(batch: list[dict[str, float]], measure: Callable, obs: list) -> list[ProbeMeasurement]:
    got = list(measure(batch))
    if len(got) != len(batch):
        raise GPPolicyError("measure returned a different number of observations than commands")
    for m, c in zip(got, batch):
        if (m.command_x_a, m.command_y_a, m.command_z_a, m.dwell_s) != (c["x_a"], c["y_a"], c["z_a"], c["dwell_s"]):
            raise GPPolicyError("measurement echo differs from the command")
    obs.extend(got)
    return got


def execute(arm: str, reset: ProbeMeasurement, measure: Callable[[list[dict[str, float]]], list[ProbeMeasurement]],
            *, strategy_seed: int | None = None, config: Mapping[str, Any] | None = None
            ) -> tuple[list[ProbeMeasurement], list[float], GPReconstruction]:
    """Run the two-stage schedule (exactly 256 paid steps of 0.05 s) and return (obs, eig, recon)."""
    if arm != ARM:
        raise GPPolicyError(f"this module implements only {ARM}")
    if strategy_seed is not None:
        raise GPPolicyError("strategy_seed is refused for a deterministic arm")
    gp_cfg, sig, observer_prior = _cfg(config)
    from mic_agent.afm_3_5_phase2_runner import NominalEIGObserver  # lazy: avoids a runner <-> contender cycle

    obs: list[ProbeMeasurement] = [reset]
    eig: list[float] = []
    sess = _Session(reset, gp_cfg, sig)
    levels = gp_cfg["scaffold_levels"]
    scaffold = make_schedule_from_sites(_mesh_sites(gp_cfg["scaffold_idx"]),
                                        None if levels is None else [float(z) for z in levels], STEP_DWELL_S)
    if len(scaffold) >= PAID_STEPS:
        raise GPPolicyError("scaffold exceeds the budget")
    observer = NominalEIGObserver(sigma_df_fn=sig, prior=observer_prior)
    eig.extend(observer.commit(scaffold))  # pre-measure (locations only)
    sess.add_all(_measure(scaffold, measure, obs))
    sess.refit()
    cands = candidate_sites(gp_cfg["cand_stride"])
    quad = _quadrature(gp_cfg)
    plan = _sweep_plan(PAID_STEPS - len(scaffold), gp_cfg)
    sess.diag["sweep_sites"] = []
    for k, levels in enumerate(plan):
        site, _ = select_sweep_site(sess, levels, cands, quad)
        cmds = [{"x_a": site[0], "y_a": site[1], "z_a": float(z), "dwell_s": STEP_DWELL_S} for z in levels]
        eig.extend(sess.block_eig(cmds))  # before measuring, linked to the selection model
        sess.add(_measure(cmds, measure, obs))
        sess.diag["sweep_sites"].append(list(site))
        if (k + 1) % int(gp_cfg["refit_every_sweeps"]) == 0:
            sess.refit()
        else:
            sess.condition()
    if len(obs) != PAID_STEPS + 1 or len(eig) != PAID_STEPS:
        raise GPPolicyError("budget not spent exactly")
    recon = reconstruct(obs, config=config)
    recon.diagnostics_gp["sweep_sites"] = sess.diag["sweep_sites"]
    return obs, eig, recon


def _as_measurements(obs: Sequence[Any]) -> list[ProbeMeasurement]:
    from dataclasses import fields

    names = [f.name for f in fields(ProbeMeasurement)]
    return [o if isinstance(o, ProbeMeasurement) else
            ProbeMeasurement(**{k: (int(o[k]) if k == "measurement_index" else float(o[k])) for k in names})
            for o in obs]


def predicted_eig_for_execution(obs: Sequence[Any], *, config: Mapping[str, Any] | None = None) -> list[float]:
    """Replay the 256 pre-measure EIGs (nat/s) that :func:`execute` logged for a deployed trace.

    Follows the deployed chronology exactly, with the same ``config``:

    * scaffold steps use ``NominalEIGObserver`` on the planned scaffold commands (locations only);
    * then one ``_Session.block_eig`` per ``_sweep_plan`` batch, conditioned on all earlier measured batches;
    * hyper-parameters are re-profiled after the scaffold and after every ``refit_every_sweeps`` sweeps and
      re-conditioned otherwise. Adjacent same-XY repeats merge into one column, as in ``execute``.

    The site of each sweep is read from the recorded commands, so selection is not re-run. The trace is checked
    before any EIG is computed, and any mismatch raises ``GPPolicyError``. The checks are: anchor reset; 256 paid
    steps; indices 1..256; strictly increasing time; dwell 0.05 s; scaffold commands equal to the planned
    scaffold; and each sweep is one exact candidate mesh site with the planned descending levels. Batch k's EIG
    uses only observations measured before batch k (never its own or later values). No score or truth is used.
    """
    gp_cfg, sig, observer_prior = _cfg(config)
    from mic_agent.afm_3_5_phase2_runner import NominalEIGObserver  # lazy: avoids a runner <-> contender cycle

    ms = _as_measurements(obs)
    _check_obs(ms)
    if len(ms) != PAID_STEPS + 1:
        raise GPPolicyError("deployed trace must hold the reset plus exactly 256 paid steps")
    r = ms[0]
    if (r.command_x_a, r.command_y_a, r.command_z_a) != tuple(float(v) for v in ANCHOR_XYZ) or r.dwell_s != 0.0:
        raise GPPolicyError("first observation must be the unpaid anchor reset")
    paid = ms[1:]
    if [o.measurement_index for o in paid] != list(range(1, PAID_STEPS + 1)):
        raise GPPolicyError("paid measurement indices must be 1..256 in order")
    if any(abs(o.dwell_s - STEP_DWELL_S) > 1e-9 for o in paid):
        raise GPPolicyError("every paid step must dwell 0.05 s")
    t = [r.time_s] + [o.time_s for o in paid]
    if any(b <= a for a, b in zip(t, t[1:])):
        raise GPPolicyError("time must increase strictly")
    levels = gp_cfg["scaffold_levels"]
    scaffold = make_schedule_from_sites(_mesh_sites(gp_cfg["scaffold_idx"]),
                                        None if levels is None else [float(z) for z in levels], STEP_DWELL_S)
    if len(scaffold) >= PAID_STEPS:
        raise GPPolicyError("scaffold exceeds the budget")

    def cmd_of(o: ProbeMeasurement) -> dict[str, float]:
        return {"x_a": o.command_x_a, "y_a": o.command_y_a, "z_a": o.command_z_a, "dwell_s": STEP_DWELL_S}

    if [cmd_of(o) for o in paid[:len(scaffold)]] != scaffold:
        raise GPPolicyError("scaffold commands differ from the configured scaffold")
    plan = _sweep_plan(PAID_STEPS - len(scaffold), gp_cfg)
    cand = set(candidate_sites(gp_cfg["cand_stride"]))
    blocks, pos = [], len(scaffold)
    for lv in plan:
        blk = paid[pos:pos + len(lv)]
        pos += len(lv)
        xy = (blk[0].command_x_a, blk[0].command_y_a)
        if xy not in cand or any((o.command_x_a, o.command_y_a) != xy for o in blk) \
                or [o.command_z_a for o in blk] != [float(z) for z in lv]:
            raise GPPolicyError("sweep batch differs from the deployed plan (site or levels)")
        blocks.append(blk)
    eig = list(NominalEIGObserver(sigma_df_fn=sig, prior=observer_prior).commit(scaffold))
    sess = _Session(r, gp_cfg, sig)
    sess.add_all(paid[:len(scaffold)])
    sess.refit()
    for k, blk in enumerate(blocks):
        eig.extend(sess.block_eig([cmd_of(o) for o in blk]))  # before this batch's values are added
        sess.add(blk)
        if (k + 1) % int(gp_cfg["refit_every_sweeps"]) == 0:
            sess.refit()
        else:
            sess.condition()
    if len(eig) != PAID_STEPS:
        raise GPPolicyError("replay did not produce 256 values")
    return eig


def predicted_eig_for_trace(obs: Sequence[Any], *, config: Mapping[str, Any] | None = None) -> list[float]:
    """Per-step predicted EIG (nat/s) for an existing trace using only information before each column.

    Each contiguous column is a block: its steps are conditioned on every earlier column's measured data
    (hyper-parameters re-profiled every ``trace_refit_every_groups`` columns) and on the earlier steps' locations
    within the block. ``obs`` may hold ProbeMeasurement objects or their ``asdict()`` rows."""
    gp_cfg, sig, _ = _cfg(config)
    from dataclasses import fields

    names = [f.name for f in fields(ProbeMeasurement)]
    ms = [o if isinstance(o, ProbeMeasurement) else
          ProbeMeasurement(**{k: (int(o[k]) if k == "measurement_index" else float(o[k])) for k in names})
          for o in obs]
    if len(ms) < 2:
        raise GPPolicyError("need the reset plus at least one paid observation")
    sess = _Session(ms[0], gp_cfg, sig)
    sess.condition()
    out: list[float] = []
    for g, grp in enumerate(group_observations_into_columns(ms)):
        if g and g % int(gp_cfg["trace_refit_every_groups"]) == 0:
            sess.refit()
        elif g:
            sess.condition()
        cmds = [{"x_a": o.command_x_a, "y_a": o.command_y_a, "z_a": o.command_z_a, "dwell_s": o.dwell_s}
                for o in grp]
        out.extend(sess.block_eig(cmds))
        sess.add(grp)
    return out


__all__ = ["ARM", "DEFAULT_CONFIG", "GPPolicyError", "GPReconstruction", "candidate_sites", "execute",
           "predicted_eig_for_execution", "predicted_eig_for_trace", "reconstruct", "select_sweep_site"]
