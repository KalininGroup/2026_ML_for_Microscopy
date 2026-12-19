"""Frozen Phase-2 (Challenge 3.5) statistics for ``bench/AFM_3_5_PROTOCOL.md`` §4.2 and §4.3.

Pure functions only: no file, network, seed-registry, salt or episode access. Callers pass already-computed
arrays / metric rows; this module never opens data.

Public API
----------
``calibrate(records) -> dict``
    §4.2 calibration lock on ``calibration_dev`` (seeds ``20..29``).
``coverage_summary(truth, mean, sigma, c) -> dict``
    Coverage / width / invalid fraction / z-band diagnostics for one seed at interval scale ``c``.
``wilcoxon_greater_exact(d) -> float``
    Thin fail-closed wrapper around the frozen ``scipy.stats.wilcoxon(d, alternative="greater",
    zero_method="wilcox", method="exact")`` call applied to the full paired vector.
``verdict(dev_rows, holdback_rows, real_rows) -> dict``
    §4.3 promotion verdict with strict-boolean ``promotion_passed`` / ``promotion_gates`` consistent with
    ``scripts/claim_lint_3_5.py::load_phase2_verdict``.

Input contracts (anything else raises ``ValueError``; nothing is silently dropped or selected)
-------------------------------------------------------------------------------------------------
calibrate ``records``: list of exactly 10 dicts with keys exactly ``{case_seed, truth, mean, sigma}``;
    ``case_seed`` int (not bool), the set must equal ``{20..29}`` with no duplicates; ``truth`` must be a finite
    ``(961, 101)`` ndarray (z axis = ``linspace(0.1, 29.0, 101)`` Å, ``U_total`` eV). ``mean`` and ``sigma`` are
    ``(961, 101)`` ndarrays, or ``None`` for a failed fit. A failed fit (``None`` mean/sigma) or any non-finite
    ``mean`` value marks the seed failed and forces ``c = +inf`` (fail closed). ``sigma <= 0`` or non-finite gives
    ``r = +inf`` at that point only.

verdict rows (``dev_rows``: seeds 10..19, ``holdback_rows``: seeds 30..49): list of dicts with keys exactly
    ``{arm, case_seed, condition, metrics, failed}``. ``arm`` ∈ the 6 frozen arms; ``condition`` ∈
    ``{"noisy", "clean"}``; ``failed`` strict bool; ``metrics`` is ``None`` (allowed only when ``failed``) or a dict
    with keys exactly ``{total_nrmse, apex_nrmse, bulk_nrmse, static_ok, dynamic_ok, force_ok}`` where the three
    NRMSEs are int/float (not bool) or ``None`` and the three ``*_ok`` flags are strict bool or ``None``.
    Every (arm, seed) must have exactly one ``noisy`` row. ``clean`` rows are optional (at most one per
    (arm, seed)), validated, and ignored for inference. Failure representation: ``failed=True`` OR a
    ``None``/non-finite NRMSE makes that endpoint undefined for that seed; ``None`` safety flags count as unsafe.

verdict ``real_rows``: list of dicts with keys exactly ``{arm, strategy_seed, df_rmse_full_hz, df_rmse_near_hz,
    guard_hits, failed}``. The 5 deterministic arms have exactly one row each with ``strategy_seed=None``;
    ``random_16_tik`` has exactly 5 rows with ``strategy_seed`` = ``10000..10004``. ``df_rmse_*`` are int/float or
    ``None``; ``guard_hits`` is a non-negative int (not bool) or ``None`` (unknown = treated as a hit);
    ``failed`` strict bool.

Statistical rules (frozen §4.3)
-------------------------------
* Paired difference ``d = base - cand`` per seed. If the contender value is undefined, or the baseline value is
  undefined (conservative: the contender never gains from an undefined baseline), ``d`` is replaced by the finite
  sentinel ``-(max|d_finite| + 1)`` (largest rank, losing side; ``-1`` if no finite ``d``).
* Wilcoxon: exactly ``scipy.stats.wilcoxon(d, alternative="greater", zero_method="wilcox", method="exact")``
  on the entire ``n``-vector (zeros, ties and repeated equal sentinels included, nothing dropped by this module;
  scipy itself discards zeros under ``wilcox``). Caveat: scipy's exact null distribution assumes untied integer
  ranks, so with tied ``|d|`` (e.g. repeated failure sentinels) the reported p is the frozen scipy value, which may
  be conservative or anti-conservative relative to a tie-conditional permutation p; we deliberately keep the
  frozen call. Any exception or non-finite p fails closed to ``p = 1.0``; all-zero ``d`` gives ``p = 1.0``.
* ``p_IUT,k`` = max of the 4 component p-values (endpoints × baselines); Holm over the 2 contenders
  (``p_Holm = max over the step-down sequence of min(1, (m-i) p_(i))``; equal p-values ordered by arm name).
* Relative reduction per seed ``(base - cand) / base``; undefined if either value undefined or ``base <= 0``.
  The component effect gate requires every seed defined, mean ``>= 0.10`` and the bootstrap 95% percentile CI
  lower bound ``> 0`` (2000 draws, ``numpy.random.default_rng(BOOTSTRAP_SEED)``, resampling seed indices).
* Wins: ``d > 0`` with both values defined (sentinels never win).

Gates per primary contender (gates are never mixed across contenders)
----------------------------------------------------------------------
``holm_p_le_0_05``, ``effect_ge_10pct_ci_excl_0`` (all 4 components, holdback), ``holdback_wins_ge_15_of_20``
(all 4), ``dev_wins_ge_8_of_10`` (all 4), ``bulk_mean_le_1_05x_tik``, ``bulk_seed_degrade_le_1_of_20``,
``safety_all_holdback`` (100% static, dynamic, |F| and no failed holdback seed),
``real_df_full_strictly_reduced``, ``real_df_near_strictly_reduced`` (vs ``uniform_4x4_tik``, both runs
non-failed with 0 guard hits), plus the global ``real_zero_guard_hits_all_runs`` (all 10 real runs).

Top-level reporting rule (predeclared, deterministic)
-----------------------------------------------------
* ≥1 contender passes all its gates → ``PROMOTION_PASS``; winner = passing contender with the lower ``p_Holm``;
  tie → larger minimum component mean relative reduction; tie → ``adaptive_z_physics`` (pure-physics, listed
  first in §3.2).
* None passes → ``MIXED_OUTCOME`` if some primary contender shows directional evidence: a holdback component vs
  ``uniform_4x4_tik`` with all seeds defined and bootstrap CI lower bound ``> 0``, or both real Δf RMSEs strictly
  reduced vs ``uniform_4x4_tik``; otherwise ``HONEST_NULL_IDENTIFIABILITY``. On both non-promotion branches the returned ``winner_arm_name``
  is the literal string ``"NONE"`` (C-4/C-5 Reporter contract); it is a contender name only on ``PROMOTION_PASS``.
  ``reported_contender`` is always one of the two contenders, never ``"NONE"``.
* ``promotion_gates`` holds the gates of exactly one reported contender (winner if pass; otherwise the contender
  with most gates passed; ties → lower ``p_Holm``, larger minimum mean relative reduction, ``adaptive_z_physics``)
  prefixed ``"<arm>."``, plus the global real
  guard gate, so ``promotion_passed == all(promotion_gates.values())`` always holds.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy import stats

# ---------------------------------------------------------------- frozen constants
Z_EVAL_A = np.linspace(0.1, 29.0, 101, dtype=float)
GRID_SHAPE = (961, 101)
CALIBRATION_SEEDS = tuple(range(20, 30))
DEV_SEEDS = tuple(range(10, 20))
HOLDBACK_SEEDS = tuple(range(30, 50))
Z90 = 1.6448536
NEAREST_RANK_Q = 0.90
GAUGE_COL = 100  # z = 29.0 Å, the far-field gauge plane
Z_BANDS = (("z_le_3", None, 3.0), ("z_3_to_8", 3.0, 8.0), ("z_gt_8", 8.0, None))

ARMS = (
    "uniform_4x4_tik",
    "uniform_4x4_sj",
    "random_16_tik",
    "coarse_to_fine_physics",
    "adaptive_z_physics",
    "physics_gp_adaptive_z",
)
CONTENDERS = ("adaptive_z_physics", "physics_gp_adaptive_z")
BASELINES = ("uniform_4x4_tik", "random_16_tik")
ENDPOINTS = ("total_nrmse", "apex_nrmse")
RANDOM_ARM = "random_16_tik"
REAL_RANDOM_STRATEGY_SEEDS = (10000, 10001, 10002, 10003, 10004)
CONDITIONS = ("noisy", "clean")
PRIMARY_CONDITION = "noisy"

ALPHA = 0.05
MIN_REL_REDUCTION = 0.10
HOLDBACK_MIN_WINS = 15
DEV_MIN_WINS = 8
BULK_MEAN_RATIO = 1.05
BULK_SEED_DEGRADE_RATIO = 1.05
BULK_MAX_DEGRADED_SEEDS = 1
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 35_0430
WINNER_NONE = "NONE"  # returned winner_arm_name on MIXED_OUTCOME / HONEST_NULL_IDENTIFIABILITY
BRANCHES = ("PROMOTION_PASS", "MIXED_OUTCOME", "HONEST_NULL_IDENTIFIABILITY")

_ROW_KEYS = frozenset({"arm", "case_seed", "condition", "metrics", "failed"})
_METRIC_KEYS = frozenset({"total_nrmse", "apex_nrmse", "bulk_nrmse", "static_ok", "dynamic_ok", "force_ok"})
_NUM_METRICS = ("total_nrmse", "apex_nrmse", "bulk_nrmse")
_BOOL_METRICS = ("static_ok", "dynamic_ok", "force_ok")
_REAL_KEYS = frozenset({"arm", "strategy_seed", "df_rmse_full_hz", "df_rmse_near_hz", "guard_hits", "failed"})
_CAL_KEYS = frozenset({"case_seed", "truth", "mean", "sigma"})


# ---------------------------------------------------------------- small helpers
def _is_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def _is_num(x: Any) -> bool:
    return _is_int(x) or (isinstance(x, (float, np.floating)) and not isinstance(x, (bool, np.bool_)))


def _defined(x: Any) -> bool:
    return x is not None and math.isfinite(float(x))


def _jf(x: float | None) -> float | None:
    """JSON-safe float: non-finite -> None."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def nearest_rank_index(n: int, q: float = NEAREST_RANK_Q) -> int:
    """0-based index of the nearest-rank q-quantile of n sorted values: ceil(q*n) - 1 (exact integer for q=0.9)."""
    if not _is_int(n) or n < 1:
        raise ValueError("n must be a positive int")
    if q == NEAREST_RANK_Q:
        rank = (9 * n + 9) // 10  # ceil(9n/10) exactly
    else:
        rank = max(1, math.ceil(q * n))
    return rank - 1


def _nearest_rank_p90(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float).ravel()
    k = nearest_rank_index(v.size)
    return float(np.partition(v, k)[k])


# ---------------------------------------------------------------- §4.2 calibration
def _ratios(truth: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        valid = np.isfinite(sigma) & (sigma > 0) & np.isfinite(mean)
        r = np.full(truth.shape, np.inf, dtype=float)
        r[valid] = np.abs(mean[valid] - truth[valid]) / (Z90 * sigma[valid])
        r[~np.isfinite(r)] = np.inf
    return r


def _check_array(name: str, a: Any, allow_none: bool) -> np.ndarray | None:
    if a is None:
        if allow_none:
            return None
        raise ValueError(f"{name} must not be None")
    if not isinstance(a, np.ndarray):
        raise ValueError(f"{name} must be a numpy ndarray")
    if a.shape != GRID_SHAPE:
        raise ValueError(f"{name} shape {a.shape} != {GRID_SHAPE}")
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric array")
    return a.astype(float, copy=False)


def coverage_summary(truth: np.ndarray, mean: np.ndarray | None, sigma: np.ndarray | None, c: float) -> dict:
    """Coverage of the interval ``mean ± 1.6448536 * c * sigma`` for one seed (all 97,061 points).

    All 97,061 points are included; invalid points (sigma <= 0 / non-finite, non-finite mean; r = +inf per §4.2)
    count as NOT covered. z bands use ``linspace(0.1, 29.0, 101)``; ``gauge_plane_z29`` reports the separate
    far-field gauge diagnostic on exactly column 100 (z = 29.0 Å, n = 961) and never enters ``c``. If ``c`` is
    not finite or
    ``mean``/``sigma`` is ``None`` the interval is undefined: coverage/width are ``None`` and ``interval_defined``
    is ``False`` (never "calibrated"). Returns JSON primitives only; no error magnitudes are disclosed.
    """
    t = _check_array("truth", truth, allow_none=False)
    if not np.all(np.isfinite(t)):
        raise ValueError("truth must be finite")
    m = _check_array("mean", mean, allow_none=True)
    s = _check_array("sigma", sigma, allow_none=True)
    if not _is_num(c) or math.isnan(float(c)) or not (float(c) >= 1.0):
        raise ValueError("c must be a number >= 1.0 or +inf (NaN and -inf rejected)")
    c = float(c)
    n = t.size
    out: dict[str, Any] = {"n_points": int(n), "c": _jf(c)}
    if m is None or s is None:
        out.update(interval_defined=False, invalid_fraction=1.0, coverage=None, mean_width_ev=None,
                   z_bands={b[0]: {"coverage": None, "invalid_fraction": 1.0} for b in Z_BANDS},
                   gauge_plane_z29={"n": GRID_SHAPE[0], "invalid_fraction": 1.0, "coverage": None})
        return out
    with np.errstate(invalid="ignore", over="ignore"):
        valid = np.isfinite(s) & (s > 0) & np.isfinite(m)
    out["invalid_fraction"] = float(1.0 - valid.mean())
    defined = math.isfinite(c)
    out["interval_defined"] = bool(defined)
    if not defined:
        out.update(coverage=None, mean_width_ev=None,
                   z_bands={b[0]: {"coverage": None, "invalid_fraction": float(1.0 - valid[:, _band_mask(b)].mean())}
                            for b in Z_BANDS},
                   gauge_plane_z29={"n": GRID_SHAPE[0], "invalid_fraction": float(1.0 - valid[:, GAUGE_COL].mean()),
                                    "coverage": None})
        return out
    err = np.where(valid, np.abs(np.where(valid, m, 0.0) - t), np.inf)
    half = np.where(valid, Z90 * c * np.where(valid, s, 1.0), 0.0)
    covered = valid & (err <= half)
    out["coverage"] = float(covered.mean())
    out["mean_width_ev"] = _jf(float(np.mean(2.0 * half[valid]))) if valid.any() else None
    bands = {}
    for b in Z_BANDS:
        zm = _band_mask(b)
        bands[b[0]] = {"coverage": float(covered[:, zm].mean()), "invalid_fraction": float(1.0 - valid[:, zm].mean())}
    out["z_bands"] = bands
    # Separate gauge diagnostic (never enters c): the far-field z = 29.0 Å plane, exactly column 100.
    out["gauge_plane_z29"] = {"n": GRID_SHAPE[0], "invalid_fraction": float(1.0 - valid[:, GAUGE_COL].mean()),
                              "coverage": float(covered[:, GAUGE_COL].mean())}
    return out


def _band_mask(band: tuple) -> np.ndarray:
    _, lo, hi = band
    m = np.ones(Z_EVAL_A.shape, dtype=bool)
    if lo is not None:
        m &= Z_EVAL_A > lo
    if hi is not None:
        m &= Z_EVAL_A <= hi
    return m


def calibrate(records: list) -> dict:
    """§4.2 calibration lock: ``c = max(1, nearest-rank P90 of r over all 970,610 (s, g) pairs)``.

    Returns JSON primitives: ``c`` (``None`` encodes +inf), ``c_is_infinite``, ``calibrated`` (strict bool, False
    whenever c is infinite), ``ci_status`` (``"calibrated"`` / ``"FAIL/uncalibrated"``), ``failed_seeds``,
    ``loso`` (c without each seed), ``per_seed`` coverage summaries at the locked c (and at c=1 for reference).
    Calibration NRMSE / error magnitudes are never returned.
    """
    if not isinstance(records, list) or len(records) != len(CALIBRATION_SEEDS):
        raise ValueError(f"records must be a list of exactly {len(CALIBRATION_SEEDS)} dicts")
    by_seed: dict[int, tuple] = {}
    for rec in records:
        if not isinstance(rec, dict) or set(rec) != _CAL_KEYS:
            raise ValueError(f"each record must have keys exactly {sorted(_CAL_KEYS)}")
        sd = rec["case_seed"]
        if not _is_int(sd) or int(sd) not in CALIBRATION_SEEDS:
            raise ValueError(f"case_seed {sd!r} not in calibration_dev 20..29")
        if int(sd) in by_seed:
            raise ValueError(f"duplicate case_seed {sd}")
        t = _check_array("truth", rec["truth"], allow_none=False)
        if not np.all(np.isfinite(t)):
            raise ValueError("truth must be finite")
        by_seed[int(sd)] = (t, _check_array("mean", rec["mean"], True), _check_array("sigma", rec["sigma"], True))
    if set(by_seed) != set(CALIBRATION_SEEDS):
        raise ValueError("records must cover seeds 20..29 exactly")

    ratios: dict[int, np.ndarray | None] = {}
    failed: list[int] = []
    for sd in CALIBRATION_SEEDS:
        t, m, s = by_seed[sd]
        if m is None or s is None or not np.all(np.isfinite(m)):
            failed.append(sd)
            ratios[sd] = None
        else:
            ratios[sd] = _ratios(t, m, s)

    def _lock(seeds: tuple) -> float:
        if any(ratios[x] is None for x in seeds):
            return math.inf
        q = _nearest_rank_p90(np.concatenate([ratios[x].ravel() for x in seeds]))
        return max(1.0, q) if math.isfinite(q) else math.inf

    c = _lock(CALIBRATION_SEEDS)
    loso = {str(sd): _jf(_lock(tuple(x for x in CALIBRATION_SEEDS if x != sd))) for sd in CALIBRATION_SEEDS}
    per_seed = {}
    for sd in CALIBRATION_SEEDS:
        t, m, s = by_seed[sd]
        fit_ok = sd not in failed
        per_seed[str(sd)] = {
            "fit_failed": not fit_ok,
            "at_locked_c": coverage_summary(t, m if fit_ok else None, s if fit_ok else None, c),
            "at_c_1": coverage_summary(t, m if fit_ok else None, s if fit_ok else None, 1.0),
        }
    finite = math.isfinite(c)
    n_total = len(CALIBRATION_SEEDS) * GRID_SHAPE[0] * GRID_SHAPE[1]
    return {
        "target_field": "U_total",
        "n_pairs": n_total,
        "nearest_rank_index_0based": nearest_rank_index(n_total),
        "c": _jf(c),
        "c_is_infinite": not finite,
        "calibrated": bool(finite),
        "ci_status": "calibrated" if finite else "FAIL/uncalibrated",
        "failed_seeds": failed,
        "loso_c": loso,
        "loso_c_any_infinite": any(v is None for v in loso.values()),
        "per_seed": per_seed,
    }


# ---------------------------------------------------------------- §4.3 tests
def wilcoxon_greater_exact(d) -> float:
    """Frozen §4.3 one-sided paired Wilcoxon p-value via scipy on the full vector; fail closed to 1.0.

    Input must be finite (apply the failure sentinel first). Returns 1.0 if every element is zero, if scipy raises,
    or if scipy returns a non-finite p-value.
    """
    d = np.asarray(d, dtype=float).ravel()
    if d.size == 0 or not np.all(np.isfinite(d)):
        raise ValueError("wilcoxon input must be non-empty and finite (apply the failure sentinel first)")
    if np.all(d == 0.0):
        return 1.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(stats.wilcoxon(d, alternative="greater", zero_method="wilcox", method="exact").pvalue)
    except Exception:  # noqa: BLE001 - fail closed on any scipy failure
        return 1.0
    return p if math.isfinite(p) else 1.0


def _paired_diffs(base: list, cand: list) -> tuple[np.ndarray, int, int]:
    """d = base - cand with failure sentinel; returns (d, n_sentinel, n_wins)."""
    raw = [(b - c) if (_defined(b) and _defined(c)) else None for b, c in zip(base, cand)]
    finite = [abs(x) for x in raw if x is not None and math.isfinite(x)]
    sentinel = -(max(finite) + 1.0) if finite else -1.0
    d = np.array([x if (x is not None and math.isfinite(x)) else sentinel for x in raw], dtype=float)
    n_sent = sum(1 for x in raw if x is None or not math.isfinite(x))
    wins = sum(1 for x in raw if x is not None and math.isfinite(x) and x > 0)
    return d, n_sent, wins


def _rel_reductions(base: list, cand: list) -> list[float | None]:
    out = []
    for b, c in zip(base, cand):
        if _defined(b) and _defined(c) and float(b) > 0:
            out.append((float(b) - float(c)) / float(b))
        else:
            out.append(None)
    return out


def bootstrap_mean_ci(values: list[float], n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    """Seeded percentile 95% CI of the mean, resampling seed indices with replacement."""
    v = np.asarray(values, dtype=float)
    if v.size == 0 or not np.all(np.isfinite(v)):
        raise ValueError("bootstrap requires a non-empty finite vector")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values; ties in p ordered by key name (deterministic)."""
    items = sorted(pvals.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


# ---------------------------------------------------------------- validation
def _validate_rows(rows: Any, seeds: tuple, label: str) -> dict[tuple[str, int], dict]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} must be a list")
    noisy: dict[tuple[str, int], dict] = {}
    clean: set[tuple[str, int]] = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != _ROW_KEYS:
            raise ValueError(f"{label}: each row must have keys exactly {sorted(_ROW_KEYS)}")
        arm, sd, cond, met, failed = row["arm"], row["case_seed"], row["condition"], row["metrics"], row["failed"]
        if not isinstance(arm, str) or arm not in ARMS:
            raise ValueError(f"{label}: unknown arm {arm!r}")
        if not _is_int(sd) or int(sd) not in seeds:
            raise ValueError(f"{label}: case_seed {sd!r} outside split")
        if cond not in CONDITIONS:
            raise ValueError(f"{label}: condition {cond!r} not in {CONDITIONS}")
        if not isinstance(failed, bool):
            raise ValueError(f"{label}: failed must be strict bool")
        if met is None:
            if not failed:
                raise ValueError(f"{label}: metrics=None requires failed=True")
        else:
            if not isinstance(met, dict) or set(met) != _METRIC_KEYS:
                raise ValueError(f"{label}: metrics keys must be exactly {sorted(_METRIC_KEYS)}")
            for k in _NUM_METRICS:
                if met[k] is not None and not _is_num(met[k]):
                    raise ValueError(f"{label}: {k} must be number or None")
            for k in _BOOL_METRICS:
                if met[k] is not None and not isinstance(met[k], bool):
                    raise ValueError(f"{label}: {k} must be strict bool or None")
        key = (arm, int(sd))
        if cond == PRIMARY_CONDITION:
            if key in noisy:
                raise ValueError(f"{label}: duplicate noisy row {key}")
            noisy[key] = row
        else:
            if key in clean:
                raise ValueError(f"{label}: duplicate clean row {key}")
            clean.add(key)
    missing = [(a, s) for a in ARMS for s in seeds if (a, s) not in noisy]
    if missing:
        raise ValueError(f"{label}: missing noisy rows {missing[:5]}{'...' if len(missing) > 5 else ''}")
    return noisy


def _validate_real(rows: Any) -> dict[str, list[dict]]:
    if not isinstance(rows, list):
        raise ValueError("real_rows must be a list")
    by_arm: dict[str, list[dict]] = {a: [] for a in ARMS}
    for row in rows:
        if not isinstance(row, dict) or set(row) != _REAL_KEYS:
            raise ValueError(f"real_rows: each row must have keys exactly {sorted(_REAL_KEYS)}")
        arm = row["arm"]
        if not isinstance(arm, str) or arm not in ARMS:
            raise ValueError(f"real_rows: unknown arm {arm!r}")
        ss = row["strategy_seed"]
        if arm == RANDOM_ARM:
            if not _is_int(ss) or int(ss) not in REAL_RANDOM_STRATEGY_SEEDS:
                raise ValueError(f"real_rows: random_16_tik strategy_seed {ss!r} not in 10000..10004")
        elif ss is not None:
            raise ValueError(f"real_rows: deterministic arm {arm} must have strategy_seed=None")
        for k in ("df_rmse_full_hz", "df_rmse_near_hz"):
            if row[k] is not None and not _is_num(row[k]):
                raise ValueError(f"real_rows: {k} must be number or None")
        gh = row["guard_hits"]
        if gh is not None and (not _is_int(gh) or int(gh) < 0):
            raise ValueError("real_rows: guard_hits must be non-negative int or None")
        if not isinstance(row["failed"], bool):
            raise ValueError("real_rows: failed must be strict bool")
        by_arm[arm].append(row)
    for arm in ARMS:
        rs = by_arm[arm]
        if arm == RANDOM_ARM:
            got = sorted(int(r["strategy_seed"]) for r in rs)
            if got != list(REAL_RANDOM_STRATEGY_SEEDS):
                raise ValueError(f"real_rows: random_16_tik needs exactly strategy seeds 10000..10004, got {got}")
        elif len(rs) != 1:
            raise ValueError(f"real_rows: arm {arm} needs exactly 1 row, got {len(rs)}")
    return by_arm


# ---------------------------------------------------------------- §4.3 verdict
def _val(row: dict, key: str) -> float | None:
    if row["failed"] or row["metrics"] is None:
        return None
    v = row["metrics"][key]
    return float(v) if _defined(v) else None


def _component(rows: dict, seeds: tuple, endpoint: str, cand: str, base: str, with_stats: bool) -> dict:
    b = [_val(rows[(base, s)], endpoint) for s in seeds]
    c = [_val(rows[(cand, s)], endpoint) for s in seeds]
    d, n_sent, wins = _paired_diffs(b, c)
    out: dict[str, Any] = {"n": len(seeds), "wins": wins, "n_sentinel": n_sent}
    if with_stats:
        rel = _rel_reductions(b, c)
        all_def = all(x is not None for x in rel)
        out["p_wilcoxon"] = wilcoxon_greater_exact(d)
        out["rel_reduction_defined_all_seeds"] = all_def
        if all_def:
            lo, hi = bootstrap_mean_ci(rel)
            out["mean_rel_reduction"] = float(np.mean(rel))
            out["ci95_rel_reduction"] = [lo, hi]
        else:
            out["mean_rel_reduction"] = None
            out["ci95_rel_reduction"] = None
        out["mean_base"] = _jf(float(np.mean(b))) if all(x is not None for x in b) else None
        out["mean_cand"] = _jf(float(np.mean(c))) if all(x is not None for x in c) else None
    return out


def _arm_descriptive(rows: dict, seeds: tuple, arm: str) -> dict:
    out: dict[str, Any] = {"n_failed": sum(1 for s in seeds if rows[(arm, s)]["failed"])}
    for k in _NUM_METRICS:
        vals = [_val(rows[(arm, s)], k) for s in seeds]
        out[f"mean_{k}"] = _jf(float(np.mean(vals))) if all(v is not None for v in vals) else None
        out[f"n_undefined_{k}"] = sum(1 for v in vals if v is None)
    for k in _BOOL_METRICS:
        out[f"all_{k}"] = all((not rows[(arm, s)]["failed"]) and rows[(arm, s)]["metrics"] is not None
                              and rows[(arm, s)]["metrics"][k] is True for s in seeds)
    return out


def _real_ok(row: dict) -> bool:
    return (not row["failed"]) and row["guard_hits"] == 0 and _defined(row["df_rmse_full_hz"]) \
        and _defined(row["df_rmse_near_hz"])


def verdict(dev_rows: list, holdback_rows: list, real_rows: list) -> dict:
    """§4.3 promotion verdict. Returns a JSON-primitive dict (see module docstring for contract and rules)."""
    dev = _validate_rows(dev_rows, DEV_SEEDS, "dev_rows")
    hb = _validate_rows(holdback_rows, HOLDBACK_SEEDS, "holdback_rows")
    real = _validate_real(real_rows)

    tik_real = real["uniform_4x4_tik"][0]
    real_guard_all = all(r["guard_hits"] == 0 for rs in real.values() for r in rs)

    per_arm: dict[str, Any] = {}
    p_iut: dict[str, float] = {}
    for k in CONTENDERS:
        comps_hb, comps_dev = {}, {}
        for e in ENDPOINTS:
            for b in BASELINES:
                comps_hb[f"{e}|{b}"] = _component(hb, HOLDBACK_SEEDS, e, k, b, with_stats=True)
                comps_dev[f"{e}|{b}"] = _component(dev, DEV_SEEDS, e, k, b, with_stats=False)
        p_iut[k] = max(c["p_wilcoxon"] for c in comps_hb.values())
        per_arm[k] = {"holdback_components": comps_hb, "dev_components": comps_dev, "p_iut": p_iut[k]}
    p_holm = holm_adjust(p_iut)

    for k in CONTENDERS:
        ev = per_arm[k]
        ev["p_holm"] = p_holm[k]
        bulk_b = [_val(hb[("uniform_4x4_tik", s)], "bulk_nrmse") for s in HOLDBACK_SEEDS]
        bulk_c = [_val(hb[(k, s)], "bulk_nrmse") for s in HOLDBACK_SEEDS]
        bulk_def = all(x is not None for x in bulk_b + bulk_c)
        mean_ratio_ok = bulk_def and float(np.mean(bulk_c)) <= BULK_MEAN_RATIO * float(np.mean(bulk_b))
        degraded = sum(1 for b, c in zip(bulk_b, bulk_c)
                       if b is None or c is None or c > BULK_SEED_DEGRADE_RATIO * b)
        safety = all((not hb[(k, s)]["failed"]) and hb[(k, s)]["metrics"] is not None
                     and all(hb[(k, s)]["metrics"][f] is True for f in _BOOL_METRICS) for s in HOLDBACK_SEEDS)
        kr = real[k][0]
        both_ok = _real_ok(kr) and _real_ok(tik_real)
        full_red = both_ok and float(kr["df_rmse_full_hz"]) < float(tik_real["df_rmse_full_hz"])
        near_red = both_ok and float(kr["df_rmse_near_hz"]) < float(tik_real["df_rmse_near_hz"])
        hbc = ev["holdback_components"]
        gates = {
            "holm_p_le_0_05": bool(p_holm[k] <= ALPHA),
            "effect_ge_10pct_ci_excl_0": all(
                c["rel_reduction_defined_all_seeds"] and c["mean_rel_reduction"] >= MIN_REL_REDUCTION
                and c["ci95_rel_reduction"][0] > 0.0 for c in hbc.values()),
            "holdback_wins_ge_15_of_20": all(c["wins"] >= HOLDBACK_MIN_WINS for c in hbc.values()),
            "dev_wins_ge_8_of_10": all(c["wins"] >= DEV_MIN_WINS for c in ev["dev_components"].values()),
            "bulk_mean_le_1_05x_tik": bool(mean_ratio_ok),
            "bulk_seed_degrade_le_1_of_20": bool(degraded <= BULK_MAX_DEGRADED_SEEDS),
            "safety_all_holdback": bool(safety),
            "real_df_full_strictly_reduced": bool(full_red),
            "real_df_near_strictly_reduced": bool(near_red),
        }
        ev["gates"] = gates
        ev["all_gates_passed"] = all(gates.values()) and real_guard_all
        ev["bulk"] = {"mean_cand": _jf(float(np.mean(bulk_c))) if bulk_def else None,
                      "mean_tik": _jf(float(np.mean(bulk_b))) if bulk_def else None,
                      "n_seeds_degraded_gt_5pct_or_undefined": degraded}
        ev["real"] = {"df_rmse_full_hz": _jf(kr["df_rmse_full_hz"]), "df_rmse_near_hz": _jf(kr["df_rmse_near_hz"]),
                      "tik_df_rmse_full_hz": _jf(tik_real["df_rmse_full_hz"]),
                      "tik_df_rmse_near_hz": _jf(tik_real["df_rmse_near_hz"]),
                      "both_runs_valid": bool(both_ok)}
        tik_comps = [hbc[f"{e}|uniform_4x4_tik"] for e in ENDPOINTS]
        ev["directional_evidence"] = bool(
            any(c["rel_reduction_defined_all_seeds"] and c["ci95_rel_reduction"][0] > 0.0 for c in tik_comps)
            or (full_red and near_red))

    def _min_rel(k: str) -> float:
        vals = [c["mean_rel_reduction"] for c in per_arm[k]["holdback_components"].values()]
        return min(v if v is not None else -math.inf for v in vals)

    order = {a: i for i, a in enumerate(CONTENDERS)}
    passing = [k for k in CONTENDERS if per_arm[k]["all_gates_passed"]]
    if passing:
        winner = sorted(passing, key=lambda k: (p_holm[k], -_min_rel(k), order[k]))[0]
        branch, reported = "PROMOTION_PASS", winner
    else:
        winner = None
        branch = "MIXED_OUTCOME" if any(per_arm[k]["directional_evidence"] for k in CONTENDERS) \
            else "HONEST_NULL_IDENTIFIABILITY"
        reported = sorted(CONTENDERS, key=lambda k: (-sum(per_arm[k]["gates"].values()), p_holm[k],
                                                     -_min_rel(k), order[k]))[0]

    promotion_gates = {f"{reported}.{g}": v for g, v in per_arm[reported]["gates"].items()}
    promotion_gates["real_zero_guard_hits_all_runs"] = bool(real_guard_all)
    promotion_passed = bool(all(promotion_gates.values()))
    if promotion_passed != (branch == "PROMOTION_PASS"):  # pragma: no cover - internal invariant
        raise RuntimeError("internal inconsistency between promotion_gates and outcome_branch")

    descriptive = {"holdback": {a: _arm_descriptive(hb, HOLDBACK_SEEDS, a) for a in ARMS},
                   "dev": {a: _arm_descriptive(dev, DEV_SEEDS, a) for a in ARMS},
                   "real": {a: [{"strategy_seed": r["strategy_seed"], "df_rmse_full_hz": _jf(r["df_rmse_full_hz"]),
                                 "df_rmse_near_hz": _jf(r["df_rmse_near_hz"]), "guard_hits": r["guard_hits"],
                                 "failed": r["failed"]}
                                for r in sorted(real[a], key=lambda r: (r["strategy_seed"] is not None,
                                                                         r["strategy_seed"] or 0))]
                            for a in ARMS}}
    return {
        "promotion_passed": promotion_passed,
        "promotion_gates": promotion_gates,
        "outcome_branch": branch,
        "winner_arm_name": winner if winner is not None else WINNER_NONE,
        "reported_contender": reported,
        "condition": PRIMARY_CONDITION,
        "per_contender": per_arm,
        "descriptive": descriptive,
        "rules": {"alpha": ALPHA, "min_rel_reduction": MIN_REL_REDUCTION, "n_bootstrap": N_BOOTSTRAP,
                  "bootstrap_seed": BOOTSTRAP_SEED, "holdback_min_wins": HOLDBACK_MIN_WINS,
                  "dev_min_wins": DEV_MIN_WINS, "bulk_mean_ratio": BULK_MEAN_RATIO,
                  "bulk_max_degraded_seeds": BULK_MAX_DEGRADED_SEEDS},
    }
