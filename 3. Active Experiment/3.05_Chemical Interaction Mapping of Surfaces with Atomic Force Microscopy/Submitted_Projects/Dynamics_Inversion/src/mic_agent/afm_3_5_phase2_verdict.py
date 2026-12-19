# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 C-4 verdict collector: read-only, deterministic, one new file, never overwritten.

Command (canonical production checkout, project venv, after every protected summary is committed)::

    python -I -B scripts/afm_3_5_phase2_verdict.py            # write the verdict once (O_EXCL, refuses if present)
    python -I -B scripts/afm_3_5_phase2_verdict.py --verify   # recompute and byte-compare the committed verdict

Output: ``bench/results/2026-12-16-afm-3-5-verdict/verdict.json`` (canonical sorted compact JSON, <= 1 MiB, no
timestamps, no machine paths). It is a pure function of already committed, bound evidence, so ``--verify`` re-derives
the identical bytes. It never opens a case, tile, replay, salt or truth, never enrolls, reserves or finishes, never
runs a protected job and never writes run state.

Evidence (every read fails closed; nothing is dropped, masked or selected)
------------------------------------------------------------------------
* ``sf2.authorize(t)`` for ``holdback``, ``stress`` and ``fresh`` (no ``enroll``): C-1 digests, the C-2 freeze, the
  code pins, both Council receipts and the calibration lock; all three permits must agree on every binding.
  ``freeze.integrity.controls`` and ``.prefix`` must be literal ``True``.
* ``sf2.progress(t)`` for all four tracks: ``next_action == "complete"``, every job finished (no crash) and each
  finish ``result_sha256``/``failed`` equal to the published row (``protected.row_result_sha256``) or, for
  calibration, the lock record.
* The calibration lock file (``S1._tracked_blob``): its bytes must equal ``protected.compact_bytes`` of the permit lock
  (unsorted writer form) and parse back to it; its file SHA-256 must equal the ``calibration_lock_sha256`` of the
  committed C-3 receipt, whose own file SHA-256 must equal the verified permit ``c3_sha256``. Each summary's
  ``salt_commitment_sha256`` is compared (constant time) with the verified C-1 seal of its permit; it is never copied
  into the verdict.
* ``protected.read_tracked_summary`` for the three non-calibration summaries (bounded strict reader, HEAD = index =
  disk, <= 16 MiB); the disk bytes must also equal the compact re-serialisation (canonical writer form).
* ``S1._tracked_blob`` + ``S1.strict_loads`` (<= 1 MiB, mode 100644, HEAD = index = disk, no symlink) for the C-1
  amendment, the design baseline summary, the selected design report + summary and the attribution of each
  contender, and the controls/prefix outputs. Each must be pinned with the same SHA-256 in the freeze (amendment
  in ``code``, the rest in ``evidence``).

Field projection into ``stats.verdict`` (whitelist; strict types; nulls preserved, never relabelled)
--------------------------------------------------------------------------------------------------
synthetic row -> ``{arm, case_seed, condition, failed, metrics}`` with ``metrics`` = the six keys
``total_nrmse, apex_nrmse, bulk_nrmse`` (float/int or null) and ``static_ok, dynamic_ok, force_ok`` (bool or null);
``metrics`` is null when the source row carries none (failed only). A successful row must carry all six with finite
losses; a wrong type is refused, never coerced. Dev rows: the 80 committed baseline records (4 fixed arms) plus the
20 records of each contender's selected design report. Real row -> ``{arm, strategy_seed, df_rmse_full_hz,
df_rmse_near_hz, guard_hits, failed}``. Clean rows are passed through and ignored by ``stats`` for inference.

Output schema ``mic35_verdict/1``: every top-level key of ``stats.verdict`` verbatim (``promotion_passed``,
``promotion_gates``, ``outcome_branch``, ``winner_arm_name`` ("NONE" unless PROMOTION_PASS), ``reported_contender``,
``condition``, ``per_contender``, ``descriptive``, ``rules``) plus ``schema``, ``gate_groups``, ``bindings``,
``sources``, ``c1_amendment``, ``completeness``, ``reconstruction``, ``intervals``, ``real_fresh``, ``stress``,
``calibration``, ``dev_design``, ``controls_prefix`` and ``notes``. All additional content is descriptive; nothing in
it substitutes for the frozen verdict. Means/CIs use ``stats.bootstrap_mean_ci`` (2000 draws, ``BOOTSTRAP_SEED``)
and are null whenever a value is undefined (the count of undefined values is always reported).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping

from mic_agent import afm_3_5_phase2_eval as S1
from mic_agent import afm_3_5_phase2_protected as P
from mic_agent import afm_3_5_phase2_sf2 as sf2
from mic_agent import afm_3_5_phase2_stats as stats

SCHEMA = "mic35_verdict/1"
REL_OUT = "bench/results/2026-12-16-afm-3-5-verdict/verdict.json"
MAX_OUT_BYTES = 1 << 20
REL_BASELINE = "bench/results/2026-12-16-afm-3-5-design-baseline/summary.json"
REL_CONTROLS = "bench/results/2026-12-16-afm-3-5-controls/controls.json"
REL_PREFIX = "bench/results/2026-12-16-afm-3-5-prefix/prefix.json"
CONTROLS_SCHEMA, CONTROLS_STATUS = "mic_3_5_phase2_controls/1", "pass"
PREFIX_SCHEMA, PREFIX_STATUS = "mic_3_5_phase2_prefix/1", "completed"
SHORT = {"adaptive_z_physics": "physics", "physics_gp_adaptive_z": "gp"}
FIXED_ARMS = ("uniform_4x4_tik", "uniform_4x4_sj", "random_16_tik", "coarse_to_fine_physics")
TIK = "uniform_4x4_tik"
GP = "physics_gp_adaptive_z"
LOSSES = ("total_nrmse", "apex_nrmse", "bulk_nrmse")
FLAGS = ("static_ok", "dynamic_ok", "force_ok")
LEDGER_KEYS = ("resets", "paid_steps", "cumulative_dwell_s", "complete", "poisoned")
GAUGE_VARIANTS = ("bulk_p1", "bulk_p2", "bare_au_wang", "raw_sj_D_shift_mean", "raw_sj_unshifted_closest")
SYN_ROW_KEYS = frozenset({"arm", "case_seed", "condition", "failed", "error", "timings", "strategy_seed", "metrics",
                          "result_sha256"})
REAL_ROW_KEYS = frozenset({"arm", "case_seed", "condition", "failed", "error", "timings", "strategy_seed",
                           "df_rmse_full_hz", "df_rmse_near_hz", "current_rmse_full_na", "current_rmse_near_na",
                           "guard_hits", "gauges", "eig_sha256", "eig_mean_per_s", "eig_sum_nat", "recon", "ledger",
                           "result_sha256"})
SUMMARY_KEYS = frozenset({"schema", "track", "provenance", "bindings", "roster", "rows", "timing"})
GATE_GROUPS = {
    "group1_inference_incl_dev": ("holm_p_le_0_05", "effect_ge_10pct_ci_excl_0", "holdback_wins_ge_15_of_20",
                                  "dev_wins_ge_8_of_10"),
    "group2_bulk_safety": ("bulk_mean_le_1_05x_tik", "bulk_seed_degrade_le_1_of_20", "safety_all_holdback"),
    "group3_real_and_global_guard": ("real_df_full_strictly_reduced", "real_df_near_strictly_reduced"),
}
GLOBAL_GUARD = "real_zero_guard_hits_all_runs"
N_GRID = stats.GRID_SHAPE[0] * stats.GRID_SHAPE[1]  # 97,061
_HEX40 = re.compile(r"[0-9a-f]{40}")
_ABS_PATH = re.compile(r"(?<![\w.~])/(?:[^\s/:'\"()\[\],]+/)+[^\s/:'\"()\[\],]*")


class VerdictError(RuntimeError):
    """Any missing, inconsistent or unbound evidence. The verdict is never written on error."""


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise VerdictError(msg)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _isnum(x: Any) -> bool:
    return type(x) in (int, float)


def _fin(x: Any) -> bool:
    return _isnum(x) and math.isfinite(x)


def scrub(s: Any) -> Any:
    """Replace absolute filesystem paths inside free-text error strings (no machine paths in tracked output)."""
    return _ABS_PATH.sub("<path>", s) if isinstance(s, str) else s


def _scrub_tree(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _scrub_tree(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_scrub_tree(v) for v in o]
    return scrub(o)


# ---------------------------------------------------------------- evidence access (production)
class RepoEnv:
    """Production evidence access on the canonical checkout. Tests substitute a toy object with the same methods."""

    def __init__(self) -> None:
        self.root = Path(S1.REPO_ROOT).resolve()

    def authorize(self, track: str) -> Any:
        return sf2.authorize(track)

    def progress(self, track: str) -> dict:
        return sf2.progress(track)

    def summary(self, track: str) -> tuple[Any, bytes]:
        rel = P.OUTPUTS[track]
        try:
            obj = P.read_tracked_summary(self.root, rel)
            raw = P._read_regular(self.root / rel, P.MAX_SUMMARY_BYTES)
        except (S1.GuardViolation, OSError) as exc:
            raise VerdictError(f"{track} summary unreadable: {type(exc).__name__}") from None
        return obj, raw

    def tracked(self, rel: str) -> bytes:
        try:
            return S1._tracked_blob(self.root, rel, rel)
        except S1.LedgerError as exc:
            raise VerdictError(f"{rel}: {exc}") from None

    def introduced(self, rel: str) -> str:
        r = subprocess.run(["git", "-C", str(self.root), "log", "--diff-filter=A", "--format=%H", "--", rel],
                           capture_output=True, env=S1.git_env_no_replace(), check=False, timeout=120)
        lines = [ln for ln in r.stdout.decode("ascii", "replace").split("\n") if ln]
        _need(r.returncode == 0 and len(lines) >= 1, f"{rel}: no introducing commit")
        return lines[-1]  # the oldest add (the result-introduction commit; outputs are never re-added)


def _json(env: Any, rel: str) -> tuple[Any, bytes]:
    raw = env.tracked(rel)
    _need(len(raw) <= S1.MAX_LINE_BYTES, f"{rel} exceeds 1 MiB")
    try:
        return S1.strict_loads(raw, max_depth=64), raw
    except Exception:
        raise VerdictError(f"{rel}: malformed or non-strict JSON") from None


# ---------------------------------------------------------------- projection to stats rows
def project_metrics(m: Any, failed: bool, where: str) -> dict | None:
    if m is None:
        _need(failed, f"{where}: successful row without metrics")
        return None
    _need(isinstance(m, dict), f"{where}: metrics must be an object")
    out: dict[str, Any] = {}
    for k in LOSSES:
        v = m.get(k)
        _need(v is None or _isnum(v), f"{where}: {k} must be number or null")
        _need(failed or _fin(v), f"{where}: successful row with undefined {k}")
        out[k] = v
    for k in FLAGS:
        v = m.get(k)
        _need(v is None or type(v) is bool, f"{where}: {k} must be strict bool or null")
        _need(failed or k in m, f"{where}: successful row missing {k}")
        out[k] = v
    return out


def stats_row(r: Mapping[str, Any], where: str) -> dict:
    _need(type(r.get("failed")) is bool, f"{where}: failed must be strict bool")
    return {"arm": r["arm"], "case_seed": r["case_seed"], "condition": r["condition"], "failed": r["failed"],
            "metrics": project_metrics(r.get("metrics"), r["failed"], where)}


def real_stats_row(r: Mapping[str, Any]) -> dict:
    return {k: r[k] for k in ("arm", "strategy_seed", "df_rmse_full_hz", "df_rmse_near_hz", "guard_hits", "failed")}


# ---------------------------------------------------------------- protected summaries
def _check_ledger(led: Any, where: str) -> None:
    _need(isinstance(led, dict) and set(led) == set(LEDGER_KEYS), f"{where}: ledger keys differ")
    _need(led["complete"] is True and led["poisoned"] is False and led["paid_steps"] == S1.PAID_STEPS
          and type(led["paid_steps"]) is int, f"{where}: incomplete or poisoned ledger on a successful row")


def _hex64(v: Any) -> bool:
    return isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) is not None


def _seal_commitment(permit: Any, track: str) -> str:
    """The salt commitment of the verified C-1 seal held by ``permit`` (never copied into the verdict)."""
    seal = permit.seal
    v = seal.get("salt_commitment_sha256") if isinstance(seal, dict) else None
    _need(_hex64(v), f"{track}: verified C-1 seal lacks a well-formed salt commitment")
    return v


def check_summary(track: str, obj: Any, raw: bytes, prog: Mapping[str, Any], b: Mapping[str, Any],
                  salt_commitment: str) -> dict:
    """Validate one protected summary against the SF2 roster, markers, permit bindings and budgets.
    ``salt_commitment`` is the verified C-1 seal commitment of this track's permit; it is compared only."""
    _need(isinstance(obj, dict) and set(obj) == SUMMARY_KEYS, f"{track}: summary keys differ")
    _need(P.compact_bytes(obj) == raw, f"{track}: summary bytes are not the canonical writer form")
    _need(obj["schema"] == P.SUMMARY_SCHEMA and obj["track"] == track, f"{track}: schema/track mismatch")
    bd = obj["bindings"]
    _need(isinstance(bd, dict) and bd.get("freeze_sha256") == b["freeze_sha256"] and bd.get("c2_sha256") == b["c2_sha256"]
          and bd.get("c3_sha256") == b["c3_sha256"] and bd.get("jobs_sha256") == sf2.jobs_sha256(track)
          and bd.get("calibration_c") == b["calibration_c"]
          and bd.get("calibration_c_is_infinite") is (b["calibration_c"] is None), f"{track}: bindings differ")
    sc = bd.get("salt_commitment_sha256")
    _need(_hex64(sc) and hmac.compare_digest(sc, salt_commitment),
          f"{track}: summary salt commitment differs from the verified C-1 seal")
    pv = obj["provenance"]
    _need(isinstance(pv, dict) and pv.get("command") == P.COMMAND_TEMPLATE.format(track=track)
          and isinstance(pv.get("code_commit"), str) and _HEX40.fullmatch(pv["code_commit"]) is not None
          and pv.get("protected_version") == P.PROTECTED_VERSION, f"{track}: provenance malformed")
    jobs, rows = sf2.jobs_for(track), obj["rows"]
    _need(isinstance(rows, list) and len(rows) == len(jobs) == sf2.EXPECTED_JOB_COUNTS[track], f"{track}: row count")
    ro = obj["roster"]
    _need(ro == {"n_jobs": len(jobs), "n_failed": sum(1 for r in rows if isinstance(r, dict) and r.get("failed") is True),
                 "complete": True}, f"{track}: roster block inconsistent")
    _need(prog.get("next_action") == "complete" and prog.get("n_crashed") == 0 and len(prog.get("sequence", ())) == len(jobs),
          f"{track}: SF2 progress is not complete (or has crashes)")
    keys = REAL_ROW_KEYS if track == "fresh" else SYN_ROW_KEYS
    used: dict[str, dict[str, float]] = {}
    for i, (job, r, s) in enumerate(zip(jobs, rows, prog["sequence"])):
        w = f"{track}[{i}]"
        _need(isinstance(r, dict) and set(r) == keys, f"{w}: row keys differ")
        _need((r["arm"], r["condition"], r["case_seed"], r["strategy_seed"])
              == (job.arm, job.condition, job.case_seed, job.strategy_seed), f"{w}: row off the frozen roster order")
        _need(type(r["failed"]) is bool and (r["error"] is None) == (not r["failed"]), f"{w}: failed/error mismatch")
        _need(r["error"] is None or isinstance(r["error"], str), f"{w}: error must be text")
        digest = P.row_result_sha256(r, track)
        _need(r["result_sha256"] == digest, f"{w}: result_sha256 does not recompute")
        _need(s.get("index") == i and s.get("job_id") == job.job_id and s.get("state") == "finished"
              and s.get("failed") is r["failed"] and s.get("result_sha256") == digest, f"{w}: differs from SF2 finish")
        t = r["timings"]
        _need(isinstance(t, dict) and all(_fin(t.get(k)) and t[k] >= 0 for k in ("wall_s", "cpu_s")),
              f"{w}: timings malformed")
        u = used.setdefault(r["arm"], {"wall_s": 0.0, "cpu_s": 0.0})
        u["wall_s"] += float(t["wall_s"])
        u["cpu_s"] += float(t["cpu_s"])
        if not r["failed"]:
            if track == "fresh":
                _check_ledger(r["ledger"], w)
                _need(_fin(r["df_rmse_full_hz"]) and _fin(r["df_rmse_near_hz"]) and type(r["guard_hits"]) is int,
                      f"{w}: successful real row with undefined score")
            else:
                _need(isinstance(r["metrics"], dict), f"{w}: successful row without metrics")
                _check_ledger(r["metrics"].get("ledger"), w)
    arms = obj["timing"].get("arms") if isinstance(obj["timing"], dict) else None
    _need(isinstance(arms, dict) and set(arms) == set(sf2.ARMS), f"{track}: timing must cover the six arms")
    budget = {}
    for a in sf2.ARMS:
        rep = arms[a]
        _need(isinstance(rep, dict) and rep.get("cap_wall_s") == P.ARM_WALL_CAP_S and rep.get("cap_cpu_s") == P.ARM_CPU_CAP_S
              and _fin(rep.get("wall_s")) and _fin(rep.get("cpu_s")) and type(rep.get("over_cap")) is bool,
              f"{track}: timing of {a} malformed")
        for k in ("wall_s", "cpu_s"):
            _need(abs(rep[k] - used[a][k]) <= 1e-6 * max(1.0, abs(rep[k])), f"{track}: {a} {k} differs from row sum")
        over = rep["wall_s"] > P.ARM_WALL_CAP_S or rep["cpu_s"] > P.ARM_CPU_CAP_S
        _need(rep["over_cap"] is over, f"{track}: {a} over_cap flag inconsistent")
        n_fail = sum(1 for r in rows if r["arm"] == a and r["failed"])
        _need(not over or n_fail >= 1, f"{track}: {a} exceeded the cap without a failed job")
        budget[a] = {"wall_s": rep["wall_s"], "cpu_s": rep["cpu_s"], "within_600s_cpu_and_wall": not over,
                     "n_jobs": sum(1 for r in rows if r["arm"] == a), "n_failed": n_fail}
    return {"code_commit": pv["code_commit"], "budget": budget,
            "failures": [{"job_id": job.job_id, "error": scrub(r["error"])}
                         for job, r in zip(jobs, rows) if r["failed"]]}


# ---------------------------------------------------------------- descriptive helpers (stats functions only)
def _desc(vals: list) -> dict:
    defined = [float(v) for v in vals if _fin(v)]
    out: dict[str, Any] = {"n": len(vals), "n_undefined": len(vals) - len(defined), "mean": None, "ci95": None}
    if vals and len(defined) == len(vals):
        lo, hi = stats.bootstrap_mean_ci(defined)
        out.update(mean=stats._jf(sum(defined) / len(defined)), ci95=[lo, hi])
    return out


def _paired_rel(base: list, cand: list) -> dict:
    rel = stats._rel_reductions(base, cand)
    out: dict[str, Any] = {"n": len(rel), "n_undefined": sum(1 for x in rel if x is None), "mean": None, "ci95": None,
                           "definition": "(tik - arm) / tik per seed; mean and seed-bootstrap 95% percentile CI"}
    if rel and all(x is not None for x in rel):
        lo, hi = stats.bootstrap_mean_ci(rel)
        out.update(mean=stats._jf(sum(rel) / len(rel)), ci95=[lo, hi])
    return out


def _loss(r: Mapping[str, Any], k: str) -> float | None:
    m = r.get("metrics")
    if r["failed"] or not isinstance(m, dict) or not _fin(m.get(k)):
        return None
    return float(m[k])


def recon_block(rows: list, seeds: tuple, conds: tuple, arms: tuple) -> dict:
    by = {(r["arm"], r["condition"], r["case_seed"]): r for r in rows}
    out: dict[str, Any] = {}
    groups = [(c, (c,)) for c in conds] + ([("joined_noisy_clean", conds)] if len(conds) > 1 else [])
    for label, cs in groups:
        g: dict[str, Any] = {}
        for a in arms:
            rr = [by[(a, c, s)] for c in cs for s in seeds]
            e: dict[str, Any] = {"n_failed": sum(1 for r in rr if r["failed"])}
            for k in LOSSES:
                e[k] = _desc([_loss(r, k) for r in rr])
            for f in FLAGS:
                e[f"n_{f}_true"] = sum(1 for r in rr if not r["failed"] and isinstance(r.get("metrics"), dict)
                                       and r["metrics"].get(f) is True)
            if a != TIK:
                e["rel_reduction_vs_uniform_4x4_tik"] = {
                    k: _paired_rel([_loss(by[(TIK, c, s)], k) for c in cs for s in seeds],
                                   [_loss(r, k) for r in rr]) for k in stats.ENDPOINTS}
            g[a] = e
        out[label] = g
    return out


def _interval_agg(items: list) -> dict:
    """Mean coverage/width/invalid fraction, z bands and the far-field gauge plane over per-seed summaries."""
    out: dict[str, Any] = {"n_seeds": len(items), "n_interval_defined": 0}
    good = []
    for it in items:
        if isinstance(it, dict):
            _need(it.get("n_points") == N_GRID, "interval summary n_points differs from 97,061")
            g = it.get("gauge_plane_z29")
            _need(isinstance(g, dict) and g.get("n") == stats.GRID_SHAPE[0], "gauge plane n differs from 961")
            if it.get("interval_defined") is True:
                good.append(it)
    out["n_interval_defined"] = len(good)
    full = len(good) == len(items) and items

    def m(vals: list) -> float | None:
        return stats._jf(sum(vals) / len(vals)) if full and all(_fin(v) for v in vals) else None

    out["mean_coverage"] = m([g.get("coverage") for g in good])
    out["mean_width_ev"] = m([g.get("mean_width_ev") for g in good])
    out["mean_invalid_fraction"] = m([g.get("invalid_fraction") for g in good])
    out["z_bands"] = {b: {"mean_coverage": m([g["z_bands"][b]["coverage"] for g in good]),
                          "mean_invalid_fraction": m([g["z_bands"][b]["invalid_fraction"] for g in good])}
                      for b in sf2.Z_BAND_NAMES}
    out["gauge_plane_z29"] = {"n_per_seed": stats.GRID_SHAPE[0], "diagnostic_only": True,
                              "mean_coverage": m([g["gauge_plane_z29"]["coverage"] for g in good]),
                              "mean_invalid_fraction": m([g["gauge_plane_z29"]["invalid_fraction"] for g in good])}
    return out


def _gauges(g: Any, where: str) -> dict:
    if g is None:
        return {"present": False}
    _need(isinstance(g, dict) and g.get("sensitivity_only") is True and g.get("used_for_selection") is False
          and g.get("status") in ("ok", "fail"), f"{where}: gauge report malformed")
    v = g.get("variants")
    if g["status"] == "ok":
        _need(isinstance(v, dict) and set(v) == set(GAUGE_VARIANTS), f"{where}: gauge variants differ from the five")
        for name in GAUGE_VARIANTS:
            _need(isinstance(v[name], dict) and v[name].get("status") in ("ok", "fail"), f"{where}: {name} status")
        w = v["bare_au_wang"]
        if w["status"] == "ok" and "bare_sites_xy_a" in w:
            s = w["bare_sites_xy_a"]
            _need(isinstance(s, list) and 1 <= len(s) <= P.MAX_BARE_SITES, f"{where}: bare-Au site list")
    return {"present": True, "status": g["status"],
            "variant_status": {n: v[n]["status"] for n in GAUGE_VARIANTS} if g["status"] == "ok" else {},
            "n_variant_failures": sum(1 for n in GAUGE_VARIANTS if g["status"] == "ok" and v[n]["status"] == "fail"),
            "report": _scrub_tree(g)}


# ---------------------------------------------------------------- dev design inputs
def _dev_rows(env: Any, freeze: Mapping[str, Any], evidence: Mapping[str, str], src: list) -> tuple[list, dict]:
    def pinned(rel: str, role: str) -> tuple[Any, bytes]:
        obj, raw = _json(env, rel)
        _need(evidence.get(rel) == _sha(raw), f"{rel} is not pinned with this SHA-256 in the freeze evidence")
        src.append({"role": role, "path": rel, "sha256": _sha(raw), "introduced_commit": env.introduced(rel)})
        return obj, raw

    base, _ = pinned(REL_BASELINE, "dev_baseline_summary")
    _need(isinstance(base, dict) and base.get("dev_only") is True and list(base.get("arms", ())) == list(FIXED_ARMS)
          and isinstance(base.get("records"), list), "design baseline summary malformed")
    rows = list(base["records"])
    _need(sorted((r["arm"], r["condition"], r["case_seed"]) for r in rows)
          == sorted((a, c, s) for a in FIXED_ARMS for c in stats.CONDITIONS for s in stats.DEV_SEEDS),
          "design baseline must hold exactly 4 arms x 2 conditions x seeds 10..19")
    for a in FIXED_ARMS:
        _need(freeze["config"][a] in (None, {}), f"fixed arm {a} must have a null or empty frozen config")
    design: dict[str, Any] = {}
    for arm, short in SHORT.items():
        att, _ = pinned(f"bench/results/2026-12-16-afm-3-5-attribution-{short}/attribution.json",
                        f"dev_attribution_{short}")
        _need(isinstance(att, dict) and att.get("schema") == "mic_3_5_phase2_attribution/1" and att.get("arm") == arm
              and att.get("dev_only") is True and type(att.get("selected_index")) is int, f"{arm}: attribution malformed")
        k = att["selected_index"]
        d = f"bench/results/2026-12-16-afm-3-5-design-{short}-{k}"
        rep, _ = pinned(f"{d}/design_report.json", f"dev_selected_report_{short}")
        summ, sraw = pinned(f"{d}/summary.json", f"dev_selected_summary_{short}")
        cfg = freeze["config"][arm]
        _need(isinstance(rep, dict) and rep.get("schema") == "mic_3_5_phase2_design_report/1" and rep.get("arm") == arm
              and rep.get("split") == "design_dev" and rep.get("status") == "completed" and rep.get("eligible") is True
              and rep.get("config_index") == k and rep.get("summary_sha256") == _sha(sraw)
              and rep.get("config_sha256") == att.get("config_sha256"), f"{arm}: selected design report inconsistent")
        _need(isinstance(cfg, dict) and cfg == rep.get("config") == att.get("config"),
              f"{arm}: frozen config differs from the selected registered config")
        recs = rep.get("records")
        _need(isinstance(summ, dict) and recs == summ.get("records") and isinstance(recs, list),
              f"{arm}: report records differ from the pinned summary")
        _need(sorted((r["arm"], r["condition"], r["case_seed"]) for r in recs)
              == sorted((arm, c, s) for c in stats.CONDITIONS for s in stats.DEV_SEEDS),
              f"{arm}: selected report must hold exactly 20 cases")
        rows += recs
        design[arm] = {"selected_index": k, "config_sha256": rep["config_sha256"], "dev_only": True,
                       "report_commit": rep.get("commit"),
                       "attribution": {"estimator": att.get("estimator"), "status": att.get("status"),
                                       "n_cases": len(att.get("cases", ())), "n_failures": len(att.get("failures", ())),
                                       "safety_all_true": att.get("safety_all_true"),
                                       "objective_like": att.get("objective_like"),
                                       "label": "dev-only estimator attribution on public uniform traces"}}
    return rows, design


# ---------------------------------------------------------------- the collector
def _same_permits(ps: Mapping[str, Any]) -> dict:
    keys = ("freeze_sha256", "c2_sha256", "c3_sha256")
    vals = {t: tuple(getattr(p, k) for k in keys) for t, p in ps.items()}
    _need(len(set(vals.values())) == 1, "permits disagree on freeze/C-2/C-3 bindings")
    lk = [S1.sha256_json(p.calibration_lock) for p in ps.values()]
    fz = [S1.sha256_json(p.freeze) for p in ps.values()]
    sl = [S1.sha256_json(p.seal) for p in ps.values()]
    _need(len(set(lk)) == 1 and len(set(fz)) == 1 and len(set(sl)) == 1,
          "permits disagree on the calibration lock, freeze or C-1 seal")
    p = next(iter(ps.values()))
    _need(all(isinstance(getattr(p, k), str) for k in keys), "C-3 binding missing")
    return {k: getattr(p, k) for k in keys}


def collect(env: Any) -> dict:
    """Build the C-4 verdict object (pure function of committed, bound evidence)."""
    permits = {t: env.authorize(t) for t in ("holdback", "stress", "fresh")}
    bind = _same_permits(permits)
    p0 = permits["holdback"]
    freeze, lock = p0.freeze, p0.calibration_lock
    integ = freeze.get("integrity", {})
    _need(integ.get("controls") is True and integ.get("prefix") is True, "freeze integrity controls/prefix not true")
    evidence, code = freeze["evidence"], freeze["code"]
    src: list[dict] = []

    # C-1 amendment verbatim, pinned in the frozen code map.
    amend = env.tracked(S1.REL_COUNCIL_AMENDMENT)
    _need(code.get(S1.REL_COUNCIL_AMENDMENT) == _sha(amend), "C-1 amendment differs from its freeze code pin")
    c1 = {"path": S1.REL_COUNCIL_AMENDMENT, "sha256": _sha(amend), "text": amend.decode("utf-8")}

    # Controls / prefix: pinned outputs with literal schema and status.
    cp: dict[str, Any] = {}
    for rel, sch, st, role in ((REL_CONTROLS, CONTROLS_SCHEMA, CONTROLS_STATUS, "controls"),
                               (REL_PREFIX, PREFIX_SCHEMA, PREFIX_STATUS, "prefix")):
        obj, raw = _json(env, rel)
        _need(evidence.get(rel) == _sha(raw), f"{rel} not pinned in the freeze evidence")
        _need(isinstance(obj, dict) and obj.get("schema") == sch and obj.get("status") == st, f"{role}: schema/status")
        cp[role] = {"path": rel, "sha256": _sha(raw), "schema": sch, "status": st, "freeze_integrity_flag": True}
        src.append({"role": role, "path": rel, "sha256": _sha(raw), "introduced_commit": env.introduced(rel)})

    # Calibration lock: the committed file bytes (unsorted canonical writer form) are what SF2 and the C-3
    # receipt bind; check identity with the verified permit lock and with the C-3 approval.
    _need(isinstance(lock, dict) and isinstance(lock.get("calibration"), dict), "calibration lock missing")
    lock_raw = env.tracked(sf2.REL_CAL_LOCK)
    _need(len(lock_raw) <= P.MAX_CAL_LOCK_BYTES and P.compact_bytes(lock) == lock_raw,
          "calibration lock file bytes differ from the permit lock in canonical writer form")
    try:
        _need(S1.strict_loads(lock_raw, max_depth=S1.MAX_FILE_JSON_DEPTH) == lock, "calibration lock differs")
    except VerdictError:
        raise
    except Exception:
        raise VerdictError("calibration lock: malformed or non-strict JSON") from None
    lock_sha = _sha(lock_raw)
    c3_raw = env.tracked(sf2.REL_C3)
    _need(hmac.compare_digest(_sha(c3_raw), bind["c3_sha256"]), "C-3 receipt bytes differ from the verified permit pin")
    try:
        c3 = S1.strict_loads(c3_raw, max_depth=S1.MAX_FILE_JSON_DEPTH)
    except Exception:
        raise VerdictError("C-3 receipt: malformed or non-strict JSON") from None
    _need(isinstance(c3, dict) and set(c3) == sf2.C3_KEYS and c3.get("gate") == "C-3"
          and c3.get("freeze_sha256") == bind["freeze_sha256"] and c3.get("c2_sha256") == bind["c2_sha256"]
          and _hex64(c3.get("calibration_lock_sha256"))
          and hmac.compare_digest(c3["calibration_lock_sha256"], lock_sha),
          "C-3 receipt does not approve this calibration lock file")
    src.append({"role": "calibration_lock", "path": sf2.REL_CAL_LOCK, "sha256": lock_sha,
                "introduced_commit": env.introduced(sf2.REL_CAL_LOCK)})
    src.append({"role": "council_c3", "path": sf2.REL_C3, "sha256": _sha(c3_raw),
                "introduced_commit": env.introduced(sf2.REL_C3)})
    cal = lock["calibration"][sf2.CALIBRATION_ARM]
    cprog = env.progress("calibration")
    seq = cprog.get("sequence", [])
    _need(cprog.get("next_action") == "complete" and len(seq) == len(lock["records"]) == 10,
          "calibration markers incomplete")
    for i, (r, s) in enumerate(zip(lock["records"], seq)):
        _need(s.get("index") == i and s.get("result_sha256") == r["result_sha256"] and s.get("failed") is r["failed"],
              f"calibration record {i} differs from its SF2 finish")
    c_lock = cal["c"]
    bind["calibration_c"] = c_lock
    loso = [v for v in cal["loso_c"].values() if v is not None]
    calibration = {
        "arm": sf2.CALIBRATION_ARM, "split": "calibration_dev", "seeds": list(stats.CALIBRATION_SEEDS),
        "target_field": cal["target_field"], "n_pairs": cal["n_pairs"], "c": c_lock, "c_is_infinite": cal["c_is_infinite"],
        "calibrated": cal["calibrated"], "ci_status": cal["ci_status"], "failed_seeds": cal["failed_seeds"],
        "loso_c": cal["loso_c"], "loso_c_any_infinite": cal["loso_c_any_infinite"],
        "loso_c_finite_range": [min(loso), max(loso)] if loso else None,
        "total_at_locked_c": _interval_agg([cal["per_seed"][str(s)]["at_locked_c"] for s in stats.CALIBRATION_SEEDS]),
        "records": [{"case_seed": r["case_seed"], "failed": r["failed"], "error": scrub(r["error"])}
                    for r in lock["records"]],
        "note": "coverage diagnostics only; calibration reconstruction errors are never reported",
    }

    # Protected summaries.
    summ, comp = {}, {}
    for t in ("holdback", "stress", "fresh"):
        obj, raw = env.summary(t)
        comp[t] = check_summary(t, obj, raw, env.progress(t), bind, _seal_commitment(permits[t], t))
        summ[t] = obj
        src.append({"role": f"protected_{t}", "path": P.OUTPUTS[t], "sha256": _sha(raw),
                    "introduced_commit": env.introduced(P.OUTPUTS[t]), "code_commit": comp[t]["code_commit"]})
    comp["calibration"] = {"n_jobs": 10, "n_failed": sum(1 for r in lock["records"] if r["failed"])}

    # Dev rows and frozen design selection.
    dev_raw, design = _dev_rows(env, freeze, evidence, src)
    dev_rows = [stats_row(r, f"dev {r.get('arm')}/{r.get('condition')}/{r.get('case_seed')}") for r in dev_raw]
    hb_rows = summ["holdback"]["rows"]
    hold = [stats_row(r, f"holdback {r['arm']}/{r['condition']}/{r['case_seed']}") for r in hb_rows]
    real = [real_stats_row(r) for r in summ["fresh"]["rows"]]

    base = stats.verdict(dev_rows, hold, real)  # frozen §4.3 statistics, unmodified
    pg = base["promotion_gates"]
    _need(type(base["promotion_passed"]) is bool and base["promotion_passed"] == all(pg.values()), "verdict invariant")
    _need((base["winner_arm_name"] == stats.WINNER_NONE) == (not base["promotion_passed"]), "winner invariant")

    groups: dict[str, Any] = {}
    for k in stats.CONTENDERS:
        g = base["per_contender"][k]["gates"]
        _need(set(g) == {x for v in GATE_GROUPS.values() for x in v}, "stats gate set differs from the groups")
        groups[k] = {}
        for name, gs in GATE_GROUPS.items():
            sel = {x: g[x] for x in gs}
            if name.startswith("group3"):
                sel[GLOBAL_GUARD] = pg[GLOBAL_GUARD]
            groups[k][name] = {"passed": all(sel.values()), "gates": sel}

    # Descriptive blocks.
    reconstruction = {
        "holdback": {"split": "internal_holdback", "seeds": "30..49",
                     **recon_block(hb_rows, stats.HOLDBACK_SEEDS, stats.CONDITIONS, sf2.ARMS)},
        "dev": {"split": "design_dev", "seeds": "10..19", "dev_only": True,
                **recon_block(dev_raw, stats.DEV_SEEDS, stats.CONDITIONS, sf2.ARMS)},
        "units": "NRMSE (dimensionless); relative reduction (dimensionless)",
        "direction": "lower NRMSE is better; positive relative reduction favours the arm over uniform_4x4_tik",
    }
    intervals = {}
    for c in stats.CONDITIONS:
        gp = [r for r in hb_rows if r["arm"] == GP and r["condition"] == c]
        tot = [None if r["failed"] or not isinstance(r["metrics"], dict) else (r["metrics"].get("interval") or {}).get("total")
               for r in gp]
        apx = [None if r["failed"] or not isinstance(r["metrics"], dict) else (r["metrics"].get("interval") or {}).get("apex")
               for r in gp]
        intervals[c] = {"total_calibrated": _interval_agg(tot), "apex_diagnostic": _interval_agg(apx)}
    intervals["locked_c"] = c_lock

    fr = summ["fresh"]["rows"]
    real_runs = [{"arm": r["arm"], "strategy_seed": r["strategy_seed"], "failed": r["failed"], "error": scrub(r["error"]),
                  "df_rmse_full_hz": r["df_rmse_full_hz"], "df_rmse_near_hz": r["df_rmse_near_hz"],
                  "current_rmse_full_na": r["current_rmse_full_na"], "current_rmse_near_na": r["current_rmse_near_na"],
                  "guard_hits": r["guard_hits"],
                  "mean_phase_residual_rms_rad": (r["recon"] or {}).get("mean_phase_residual_rms_rad")
                  if isinstance(r["recon"], dict) else None,
                  "gauges": _gauges(r["gauges"], f"fresh {r['arm']}/{r['strategy_seed']}")} for r in fr]
    rnd = [r for r in real_runs if r["arm"] == stats.RANDOM_ARM]
    real_fresh = {
        "split": "fresh_real", "units": {"df": "Hz", "current": "nA"}, "runs": real_runs,
        "random_16_tik_replicates": {k: {"values": [r[k] for r in rnd], **_desc([r[k] for r in rnd])}
                                     for k in ("df_rmse_full_hz", "df_rmse_near_hz", "current_rmse_full_na",
                                               "current_rmse_near_na")},
        "note": "random replicate means are descriptive only; inference uses stats.verdict real gates",
    }

    st_rows = summ["stress"]["rows"]
    by_dev = {(r["arm"], r["condition"], r["case_seed"]): r for r in dev_raw}
    stress_out: dict[str, Any] = {"split": "design_dev", "seeds": "10..19", "conditions": {}}
    for cnd in sf2.STRESS_CONDITIONS:
        stress_out["conditions"][cnd] = recon_block(st_rows, sf2.STRESS_SEEDS, (cnd,), sf2.ARMS)[cnd]
        for a in sf2.ARMS:
            stress_out["conditions"][cnd][a]["matched_dev_noisy"] = {
                k: _desc([_loss(by_dev[(a, "noisy", s)], k) for s in stats.DEV_SEEDS]) for k in LOSSES}

    def phase(rows: list) -> dict:
        return _desc([r["metrics"].get("mean_phase_residual_rms_rad") if not r["failed"] and isinstance(r.get("metrics"), dict)
                      else None for r in rows])

    stress_out["p7_uniform_tik_mean_phase_residual_rad"] = {
        "drift_lag": phase([r for r in st_rows if r["arm"] == TIK and r["condition"] == "drift_lag"]),
        "dev_noisy": phase([by_dev[(TIK, "noisy", s)] for s in stats.DEV_SEEDS]),
    }

    completeness = {t: {"n_jobs": sf2.EXPECTED_JOB_COUNTS[t], **({k: v for k, v in comp[t].items() if k != "code_commit"})}
                    for t in ("holdback", "stress", "fresh")}
    completeness["calibration"] = comp["calibration"]

    bindings = {"c1_ledger_sha256": freeze["c1_ledger_sha256"], "c1_freeze_sha256": freeze["c1_freeze_sha256"],
                "freeze_sha256": bind["freeze_sha256"], "c2_sha256": bind["c2_sha256"], "c3_sha256": bind["c3_sha256"],
                "calibration_lock_sha256": lock_sha, "design_commit": freeze["design_commit"],
                "freeze_code_map_sha256": S1.sha256_json(code), "n_code_pins": len(code),
                "jobs_sha256": {t: sf2.jobs_sha256(t) for t in sf2.TRACKS}}
    extra = {
        "schema": SCHEMA, "gate_groups": groups, "bindings": bindings,
        "sources": sorted(src, key=lambda s: (s["role"], s["path"])), "c1_amendment": c1,
        "completeness": completeness, "reconstruction": reconstruction, "intervals": intervals,
        "real_fresh": real_fresh, "stress": stress_out, "calibration": calibration, "dev_design": design,
        "controls_prefix": cp,
        "notes": ["Only the registered primary noisy condition enters paired inference (stats.verdict).",
                  "All other blocks are descriptive; no winner is substituted outside stats.verdict.",
                  "Failed jobs are never dropped; undefined values stay null with their counts."],
    }
    _need(not (set(extra) & set(base)), "extra keys collide with stats.verdict keys")
    return {**base, **extra}


def render(obj: Mapping[str, Any]) -> bytes:
    raw = S1.canonical_json_bytes(obj)
    _need(len(raw) <= MAX_OUT_BYTES, "verdict exceeds 1 MiB")
    probe = S1.canonical_json_bytes({k: v for k, v in obj.items() if k != "c1_amendment"}).decode("utf-8")
    _need(_ABS_PATH.search(probe) is None, "verdict would contain an absolute filesystem path")
    return raw


def write_once(root: Path, raw: bytes) -> Path:
    out = Path(root) / REL_OUT
    cur = Path(root)
    for part in Path(REL_OUT).parent.parts:
        cur = cur / part
        if os.path.lexists(cur):
            _need(not cur.is_symlink() and cur.is_dir(), "output directory component is a symlink or file")
        else:
            os.mkdir(cur, 0o755)
    _need(not os.path.lexists(out), "verdict already exists (never overwritten)")
    P.write_new(out, raw, MAX_OUT_BYTES)
    return out


def verify(env: Any) -> bool:
    """Recompute and byte-compare with the committed verdict (HEAD = index = disk)."""
    return env.tracked(REL_OUT) == render(collect(env))


__all__ = ["VerdictError", "RepoEnv", "collect", "render", "write_once", "verify", "check_summary",
           "project_metrics", "stats_row", "real_stats_row", "scrub", "REL_OUT", "SCHEMA"]
