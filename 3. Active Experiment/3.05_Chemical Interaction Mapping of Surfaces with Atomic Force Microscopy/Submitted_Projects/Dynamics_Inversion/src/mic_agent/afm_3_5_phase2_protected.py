# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 protected launcher: trusted supervisor, sterile policy process and isolated IPC.

Roles (three OS processes per job, never sharing memory)
--------------------------------------------------------
* **Trusted supervisor** (this module, ``python -I -B``, started only by the Controller through
  ``scripts/run_afm_3_5_phase2_protected.py``). It holds the SF2 permit, the C-1 seal evidence, the salt
  (calibration / holdback only, read from a private pipe after a clean ``exec``), the simulator, the
  episode ledger, the truth and the scorer. It chooses arm, config and job from the frozen roster only.
* **Policy process** (one fresh ``python -I -B`` child per job, ``S1.evaluator_env()``, ``cwd=/``, own
  session, closed fds, stderr discarded). It receives a job spec holding only ``route``, ``arm``,
  ``strategy_seed`` (``random_16_tik`` only), the frozen arm config, the noise-model source and a private
  output directory. It never receives a split, case seed, condition, commit, truth, tile or salt.
* **Real simulator** (``fresh`` only): ``afm_3_5_phase2_real.open_masked_sim`` child in the TipVoxel uv venv.

IPC (bounded JSON lines, policy -> supervisor)
----------------------------------------------
``S1.anchor_reset()`` (no split/seed), ``measure_batch``, ``close``: each validated by
``S1.validate_request(..., "real")``; every reply by ``S1.validate_response``. The supervisor applies the S1
finite guard to every command, the exact S1 43x43 mesh membership plus dual-set tile guard to the real route
only, and an ``S1.EpisodeLedger``. Only after the acknowledged close may the policy export predictions to
``<private dir>/pred.npz`` (float64, ``allow_pickle=False``) and send ``{"cmd": "done", "eig", "recon"[, "gauges"]}``.
The supervisor checks that the NPZ ``obs_cmd`` is bitwise equal to its own trusted chronology.

Failures
--------
``HardGuard`` (poisoned episode, protocol breach, ledger/chronology mismatch, permit drift, fingerprint
mismatch): the current job is finished as failed, the track aborts immediately with exit 3 and an abort
footprint; nothing is retried. Ordinary failures (policy exception, model fit failure, timeout, compute cap)
are recorded verbatim on the job row and the track continues with the remaining distinct jobs.

Compute cap: 600 CPU-s (supervisor + every child) and 600 wall-s aggregate per arm per track (holdback: both
conditions, 40 jobs). A job that runs past the cap fails; later jobs of an exhausted arm are reserved and
finished as failed without any access.

Outputs (one canonical, never overwritten file per track; compact JSON):
``bench/results/2026-12-16-afm-3-5-calibration/calibration_lock.json`` (<= 1 MiB, SF2 schema),
``bench/results/2026-12-16-afm-3-5-holdback/summary_holdback.json``,
``bench/results/2026-12-16-afm-3-5-real-fresh/summary_real_fresh.json``,
``bench/results/2026-12-16-afm-3-5-stress/summary_stress.json`` (<= 16 MiB each, read back with
``read_bounded_json``). Progress: ``runs/afm_3_5_phase2/protected/<track>/`` (git-ignored, append-only
``events.jsonl``, ``launch.json`` once, ``abort.json`` once).

Fixture smoke (``run_fixture_smoke``): disjoint ``FixtureJob`` schema, S1 fixture registry seeds 900000..,
S1 ``EvaluatorClient("fixture")`` simulator and the isolated S1 fixture scorer. It never reads SF2, C-1 or
any protected state and cannot address a production job.

The author of this module did not run any production track.
"""

from __future__ import annotations

import datetime as _dt
import hmac
import json
import math
import os
import platform
import resource
import select
import shutil
import signal
import stat as _stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mic_agent import afm_3_5_phase2_eval as S1

# ---------------------------------------------------------------------------
# Frozen constants
# ---------------------------------------------------------------------------

PROTECTED_VERSION = "mic35_protected/1"
SUMMARY_SCHEMA = "mic35_protected_summary/1"
CAL_SCHEMA = "mic35_calibration/1"
TRACKS = ("calibration", "holdback", "stress", "fresh")
OUTPUTS = {
    "calibration": "bench/results/2026-12-16-afm-3-5-calibration/calibration_lock.json",
    "holdback": "bench/results/2026-12-16-afm-3-5-holdback/summary_holdback.json",
    "fresh": "bench/results/2026-12-16-afm-3-5-real-fresh/summary_real_fresh.json",
    "stress": "bench/results/2026-12-16-afm-3-5-stress/summary_stress.json",
}
STATUS_REL = "runs/afm_3_5_phase2/protected"
SPLIT_OF_TRACK = {"calibration": "calibration_dev", "holdback": "internal_holdback", "stress": "design_dev"}
SALTED_TRACKS = frozenset({"calibration", "holdback"})
CALIBRATION_ARM = "physics_gp_adaptive_z"

ARM_CPU_CAP_S = 600.0
ARM_WALL_CAP_S = 600.0
CPU_RLIMIT_GRACE_S = 5
MAX_ERROR_CHARS = 300
MAX_CAL_LOCK_BYTES = 1 << 20  # S1._tracked_blob / strict_loads ceiling
MAX_SUMMARY_BYTES = 16 << 20
MAX_SUMMARY_DEPTH = 16
MAX_NPZ_BYTES = 64 << 20
MAX_MSG_BYTES = S1.MAX_LINE_BYTES
MAX_GAUGE_DEPTH = 6
MAX_GAUGE_KEYS = 256
PAID_STEPS = S1.PAID_STEPS
ROUTES = ("synthetic", "real")
NOISE_SOURCES = ("empirical_csv", "fixture_const")
SPEC_KEYS = frozenset({"route", "arm", "strategy_seed", "config", "noise", "noise_csv", "out_dir"})
DONE_KEYS = frozenset({"cmd", "eig", "recon", "gauges"})
FAIL_KEYS = frozenset({"cmd", "stage", "error"})
RECON_KEYS = frozenset({"n_sampled_sites", "mean_phase_residual_rms_rad", "recon_static_stable_all",
                        "recon_force_5nn_ok_all"})
REQUIRED_METRICS = ("total_nrmse", "apex_nrmse", "bulk_nrmse")
NPZ_NAME = "pred.npz"
COMMAND_TEMPLATE = "python -I -B scripts/run_afm_3_5_phase2_protected.py {track}"
_JST = _dt.timezone(_dt.timedelta(hours=9))

_POLICY_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from mic_agent.afm_3_5_phase2_protected import policy_main; "
    "raise SystemExit(policy_main())"
)


class HardGuard(RuntimeError):
    """Integrity breach: finish the current job as failed, abort the track, notify the Controller."""


class JobFailure(RuntimeError):
    """Ordinary (scientific / policy / budget) failure of one job; the track continues."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def now_jst() -> str:
    return _dt.datetime.now(_JST).isoformat(timespec="seconds")


def safe_error(exc: BaseException | str, secret: str | None = None) -> str:
    """Printable, single-line, <= 300 chars; never contains ``secret`` (redacted if present)."""
    text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    if secret:
        text = text.replace(secret, "<redacted>")
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    return text[:MAX_ERROR_CHARS]


def _cpu() -> tuple[float, float]:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime, c.ru_utime + c.ru_stime


def _scalar_tree(obj: Any, depth: int = 1) -> bool:
    """JSON dicts of scalars only (no lists, no arrays), bounded depth and size."""
    if depth > MAX_GAUGE_DEPTH:
        return False
    if isinstance(obj, dict):
        return len(obj) <= MAX_GAUGE_KEYS and all(isinstance(k, str) and _scalar_tree(v, depth + 1)
                                                  for k, v in obj.items())
    if obj is None or type(obj) in (bool, int, str):
        return True
    return type(obj) is float and math.isfinite(obj)


def eig_stats(eig: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray(eig, dtype=float)
    return {"eig_sha256": S1.sha256_json([float(v) for v in arr]), "eig_mean_per_s": float(np.mean(arr)),
            "eig_sum_nat": float(np.sum(arr) * S1.STEP_DWELL_S)}


# ---------------------------------------------------------------------------
# Bounded strict JSON (results that may exceed the 1 MiB S1 ceiling)
# ---------------------------------------------------------------------------

def strict_json_loads(raw: bytes, *, cap: int = MAX_SUMMARY_BYTES, max_depth: int = MAX_SUMMARY_DEPTH) -> Any:
    """Duplicate keys, NaN/Infinity, oversize integers, depth > max_depth and > cap bytes are refused."""
    if len(raw) > cap:
        raise S1.GuardViolation("JSON exceeds the size cap")
    try:
        obj = json.loads(raw.decode("utf-8"), parse_constant=S1._reject_constant, parse_float=S1._parse_float,
                         parse_int=S1._parse_int, object_pairs_hook=S1._no_duplicates)
    except S1.GuardViolation:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise S1.GuardViolation(f"malformed JSON: {type(exc).__name__}") from None
    try:
        deep = S1._depth(obj) > max_depth
    except RecursionError:
        deep = True
    if deep:
        raise S1.GuardViolation("JSON nesting exceeds bound")
    return obj


def compact_bytes(obj: Any) -> bytes:
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=False).encode("utf-8")


def _read_regular(path: Path, cap: int) -> bytes:
    st = os.lstat(path)
    if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISREG(st.st_mode):
        raise S1.GuardViolation("not a regular file (symlinks refused)")
    if st.st_size > cap:
        raise S1.GuardViolation("file exceeds the size cap")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as fh:
        raw = fh.read(cap + 1)
    if len(raw) > cap:
        raise S1.GuardViolation("file exceeds the size cap")
    return raw


def read_bounded_json(path: str | Path, *, cap: int = MAX_SUMMARY_BYTES) -> Any:
    """Independent bounded strict reader for completed non-calibration summaries (symlinks refused)."""
    return strict_json_loads(_read_regular(Path(path), cap), cap=cap)


def _git_bytes(repo: Path, *args: str, cap: int = MAX_SUMMARY_BYTES) -> bytes:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, env=S1.git_env_no_replace(),
                       check=False, timeout=120)
    if r.returncode != 0 or len(r.stdout) > cap:
        raise S1.GuardViolation("git read failed or exceeds the cap")
    return r.stdout


def read_tracked_summary(repo_root: Path, rel: str, *, cap: int = MAX_SUMMARY_BYTES) -> Any:
    """For C-4: a committed summary whose HEAD blob, index blob and working-tree bytes are identical
    (mode 100644, no replace objects, no symlink, <= cap), parsed by the bounded strict reader."""
    if rel not in OUTPUTS.values() or rel == OUTPUTS["calibration"]:
        raise S1.GuardViolation("not a protected non-calibration summary path")
    repo_root = Path(repo_root).resolve()
    ls = _git_bytes(repo_root, "ls-files", "-s", "-z", "--", rel).rstrip(b"\0").split(b"\0")
    if len(ls) != 1 or not ls[0].startswith(b"100644 "):
        raise S1.GuardViolation("summary must be tracked exactly once with mode 100644")
    head = _git_bytes(repo_root, "cat-file", "blob", f"HEAD:{rel}", cap=cap)
    index = _git_bytes(repo_root, "cat-file", "blob", f":{rel}", cap=cap)
    disk = _read_regular(repo_root / rel, cap)
    if not (hmac.compare_digest(head, index) and hmac.compare_digest(index, disk)):
        raise S1.GuardViolation("summary HEAD, index and working tree differ")
    return strict_json_loads(disk, cap=cap)


# ---------------------------------------------------------------------------
# Result digests (documented helper for C-4)
# ---------------------------------------------------------------------------

CAL_ROW_KEYS = ("arm", "case_seed", "condition", "failed", "error", "timings")
COMPACT_KEYS = ("arm", "case_seed", "condition", "failed", "error", "timings", "strategy_seed", "data_sha256")


def compact_row(full_row: Mapping[str, Any]) -> dict[str, Any]:
    """The exact compact object passed to ``permit.finish`` for a non-calibration job. ``data_sha256`` binds the
    whole row (every key except ``result_sha256``) through ``S1.sha256_json``."""
    body = {k: v for k, v in full_row.items() if k != "result_sha256"}
    out = {k: body[k] for k in COMPACT_KEYS[:-1]}
    out["data_sha256"] = S1.sha256_json(body)
    return out


def row_result_sha256(full_row: Mapping[str, Any], track: str) -> str:
    """Recompute the SF2 finish digest of a published non-calibration row (C-4 verification helper)."""
    from mic_agent import afm_3_5_phase2_sf2 as sf2

    if track not in ("holdback", "stress", "fresh"):
        raise S1.GuardViolation("calibration records are digest-bound directly; use the lock record")
    job = sf2.Job(track, full_row["arm"], full_row["condition"], full_row["case_seed"], full_row["strategy_seed"])
    if job not in sf2.jobs_for(track):
        raise S1.GuardViolation("row is not on the frozen roster")
    return sf2.result_sha256(compact_row(full_row), job)


# ---------------------------------------------------------------------------
# Policy process (sterile child)
# ---------------------------------------------------------------------------

class _ProtocolAbort(Exception):
    pass


class _ChildChannel:
    """Policy-side JSON-lines channel. ``rpc`` mirrors ``S1.EvaluatorClient.rpc`` for ``rn._MeasureChannel``."""

    def __init__(self, fin: Any, fout: Any) -> None:
        self._in, self._out = fin, fout

    def send(self, obj: Mapping[str, Any]) -> None:
        self._out.write(S1.strict_dumps(dict(obj)).encode("utf-8") + b"\n")
        self._out.flush()

    def recv(self) -> Any:
        raw = self._in.readline(MAX_MSG_BYTES + 1)
        if not raw or len(raw) > MAX_MSG_BYTES or not raw.endswith(b"\n"):
            raise _ProtocolAbort("supervisor channel closed or oversized")
        return S1.strict_loads(raw.rstrip(b"\n"), max_depth=S1.MAX_FILE_JSON_DEPTH)

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        S1.validate_request(payload, "real")
        self.send(payload)
        resp = S1.validate_response(self.recv(), payload["cmd"])
        if resp["ok"] is not True:
            raise _ProtocolAbort(str(resp.get("error"))[:MAX_ERROR_CHARS])
        return resp


def _validate_spec(spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict) or set(spec) != SPEC_KEYS:
        raise S1.GuardViolation("policy spec keys differ")
    if spec["route"] not in ROUTES or spec["noise"] not in NOISE_SOURCES:
        raise S1.GuardViolation("policy spec route/noise refused")
    ss = spec["strategy_seed"]
    if not (ss is None or (type(ss) is int and ss >= 0)):
        raise S1.GuardViolation("strategy_seed must be null or a non-negative int")
    if not (spec["config"] is None or isinstance(spec["config"], dict)):
        raise S1.GuardViolation("config must be a flat object or null")
    if spec["config"] and "sigma_df_fn" in spec["config"]:
        raise S1.GuardViolation("sigma_df_fn is hydrated at runtime only")
    if (spec["noise"] == "empirical_csv") != isinstance(spec["noise_csv"], str):
        raise S1.GuardViolation("noise_csv must be given exactly for empirical_csv")
    if not isinstance(spec["out_dir"], str):
        raise S1.GuardViolation("out_dir missing")
    return spec


def _sigma_df(spec: Mapping[str, Any]) -> Callable:
    from mic_agent import afm_3_5_phase2_runner as rn
    from mic_agent.afm_3_5_baseline import load_empirical_noise_profile

    if spec["noise"] == "empirical_csv":
        sig, _si, src = load_empirical_noise_profile(S1.verify_noise_csv(spec["noise_csv"]))
        if src != "empirical_csv":
            raise S1.GuardViolation("empirical noise profile required")
        return sig
    return rn._const_sigma_df


def _write_real_npz(path: Path, fields: Mapping[str, np.ndarray]) -> None:
    from mic_agent import afm_3_5_phase2_real as real

    real.validate_fields(fields)
    with open(path, "xb") as fh:
        np.savez(fh, **{k: np.asarray(fields[k]) for k in real.FIELD_KEYS})


def policy_main() -> int:
    """Entry point of the sterile policy child (``python -I -B``). Exit codes: 0 done/fail reported,
    3 bad interpreter or environment, 4 protocol abort."""
    out = sys.stdout.buffer
    fin = sys.stdin.buffer
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        return 3
    try:
        S1.assert_env_salt_free(os.environ)
    except S1.GuardViolation:
        return 3
    import warnings

    warnings.simplefilter("ignore")
    chan = _ChildChannel(fin, out)
    try:
        spec = _validate_spec(chan.recv())
    except (S1.GuardViolation, _ProtocolAbort):
        return 4
    from mic_agent import afm_3_5_phase2_runner as rn

    arm, route = spec["arm"], spec["route"]
    try:  # setup failures (noise CSV pin, unknown arm, unavailable module) are integrity failures upstream
        cfg = dict(spec["config"] or {})
        cfg["sigma_df_fn"] = _sigma_df(spec)
        execute = (rn.execute_fixed_real if route == "real" and arm in rn.FIXED_ARMS else rn.resolve_execute(arm))
    except BaseException as exc:
        try:
            chan.send({"cmd": "fail", "stage": "setup", "error": safe_error(exc)})
        except Exception:
            pass
        return 0
    stage = "policy"
    try:
        resp = chan.rpc(S1.anchor_reset())  # no split, case seed or condition
        reset = rn._to_measurement(resp["obs"])
        measure = rn._MeasureChannel(chan)
        obs, eig, recon = execute(arm, reset, measure, strategy_seed=spec["strategy_seed"], config=cfg)
        rn.validate_policy_output(obs, eig, recon, reset, measure.measured)
    except _ProtocolAbort:
        return 4
    except BaseException as exc:  # ordinary policy failure: report verbatim, never retried
        try:
            chan.send({"cmd": "fail", "stage": stage, "error": safe_error(exc)})
        except Exception:
            pass
        return 0
    try:
        chan.rpc({"cmd": "close"})
    except (_ProtocolAbort, S1.GuardViolation):
        return 4
    # Prediction-only export strictly after the acknowledged close.
    stage = "export"
    try:
        from mic_agent import afm_3_5_phase2_score as score

        path = Path(spec["out_dir"]) / NPZ_NAME
        gauges = None
        if route == "real":
            from mic_agent import afm_3_5_phase2_real as real

            fields, gauges = real.postclose_prediction(obs, recon)
            _write_real_npz(path, fields)
        else:
            score.write_payload_npz(path, score.prediction_payload(obs, recon))
        rm = rn.recon_metrics(recon)
        chan.send({"cmd": "done", "eig": [float(e) for e in eig], "recon": rm, "gauges": gauges})
    except BaseException as exc:
        try:
            chan.send({"cmd": "fail", "stage": stage, "error": safe_error(exc)})
        except Exception:
            pass
    return 0


# ---------------------------------------------------------------------------
# Simulator backends (supervisor side)
# ---------------------------------------------------------------------------

def _obs_dict(m: Any) -> dict[str, Any]:
    return S1.validate_observation({k: getattr(m, k) for k in S1.PUBLIC_OBS_FIELDS})


class TwinBackend:
    """Synthetic twin held in the trusted supervisor (calibration / holdback / stress)."""

    def __init__(self, twin: Any) -> None:
        self._twin = twin

    def reset(self, x: float, y: float, z: float) -> dict[str, Any]:
        return _obs_dict(self._twin.reset(x, y, z))

    def measure(self, x: float, y: float, z: float, dwell: float) -> dict[str, Any]:
        return _obs_dict(self._twin.measure(x, y, z, dwell))

    def close(self) -> None:
        self._twin = None


class RealBackend:
    """``afm_3_5_phase2_real.MaskedSim`` proxy (fresh only; the TipVoxel child is its own process)."""

    def __init__(self, sim: Any) -> None:
        self._sim = sim

    def reset(self, x: float, y: float, z: float) -> dict[str, Any]:
        return S1.validate_observation(self._sim.reset(x, y, z))

    def measure(self, x: float, y: float, z: float, dwell: float) -> dict[str, Any]:
        return S1.validate_observation(self._sim.measure(x, y, z, dwell))

    def close(self) -> None:
        try:
            self._sim.close()
        except S1.GuardViolation as exc:
            raise HardGuard(f"real episode incomplete or poisoned: {exc}") from None

    def abort(self) -> None:
        if hasattr(self._sim, "_abort"):
            self._sim._abort()


class FixtureBackend:
    """S1 ``EvaluatorClient("fixture")`` (isolated S1 fixture RPC, fixture registry only)."""

    def __init__(self, case_seed: int, condition: str = "clean") -> None:
        S1.check_seed(S1.FIXTURE_SPLIT, case_seed, fixture=True)
        self._seed, self._cond = case_seed, condition
        self._client = S1.EvaluatorClient("fixture")

    def reset(self, x: float, y: float, z: float) -> dict[str, Any]:
        if (x, y, z) != tuple(S1.ANCHOR_XYZ):
            raise HardGuard("fixture reset must be the anchor")
        r = self._client.rpc(S1.anchor_reset(S1.FIXTURE_SPLIT, self._seed, self._cond))
        if r["ok"] is not True:
            raise HardGuard(f"fixture evaluator refused reset: {r.get('error')}")
        return r["obs"]

    def measure(self, x: float, y: float, z: float, dwell: float) -> dict[str, Any]:
        r = self._client.rpc({"cmd": "measure_batch", "points": [[x, y, z, dwell]]})
        if r["ok"] is not True:
            raise HardGuard(f"fixture evaluator refused: {r.get('error')}")
        return r["obs_list"][0]

    def close(self) -> None:
        r = self._client.rpc({"cmd": "close"})
        rc = self._client.close_process()
        led = r.get("ledger") if r.get("ok") is True else None
        if not led or led["complete"] is not True or led["poisoned"] or rc != 0:
            raise HardGuard("fixture evaluator ledger incomplete")

    def abort(self) -> None:
        try:
            self._client.close_process()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Supervisor episode: one sterile policy child, bounded IPC, ledger, NPZ transfer
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    status: str  # "done" | "policy_failed"
    error: str | None
    obs: list[dict[str, Any]]
    ledger: dict[str, Any]
    eig: list[float] | None = None
    recon: dict[str, Any] | None = None
    gauges: dict[str, Any] | None = None
    payload: dict[str, np.ndarray] | None = None


class _LineReader:
    def __init__(self, fd: int) -> None:
        self._fd, self._buf = fd, b""

    def readline(self, deadline: float) -> bytes:
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise JobFailure("wall-clock budget exhausted (policy process killed)")
            r, _, _ = select.select([self._fd], [], [], min(left, 5.0))
            if not r:
                continue
            chunk = os.read(self._fd, 1 << 16)
            if not chunk:
                raise JobFailure("policy process ended without a result")
            self._buf += chunk
            if len(self._buf) > MAX_MSG_BYTES + 1 and b"\n" not in self._buf:
                raise HardGuard("policy message exceeds the line bound")
        line, self._buf = self._buf.split(b"\n", 1)
        if len(line) > MAX_MSG_BYTES:
            raise HardGuard("policy message exceeds the line bound")
        return line


MAX_BARE_SITES = 4


def accept_gauges(gauges: Any, trusted: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Real-route gauge report: dicts of finite scalars, plus exactly one list, ``variants.bare_au_wang.
    bare_sites_xy_a``, which must be <= 4 finite ``[x, y]`` pairs that are paid commands of this episode (exact
    float equality with the trusted chronology). Anything else is a hard guard (never silently discarded)."""
    if not (isinstance(gauges, dict) and len(json.dumps(gauges)) <= (1 << 16)):
        raise HardGuard("real gauges missing or oversized")
    g = json.loads(json.dumps(gauges))
    v = g.get("variants")
    w = v.get("bare_au_wang") if isinstance(v, dict) else None
    sites = w.pop("bare_sites_xy_a") if isinstance(w, dict) and "bare_sites_xy_a" in w else None
    if sites is not None:
        measured = {(o["command_x_a"], o["command_y_a"]) for o in trusted[1:]}
        if not (isinstance(sites, list) and 1 <= len(sites) <= MAX_BARE_SITES
                and all(isinstance(p, list) and len(p) == 2
                        and all(type(q) is float and math.isfinite(q) for q in p)
                        and (p[0], p[1]) in measured for p in sites)):
            raise HardGuard("Wang bare-Au sites are not a finite subset of this episode's measured sites")
    if not _scalar_tree(g):
        raise HardGuard("gauge report holds non-scalar values outside the measured bare-Au site list")
    if sites is not None:
        w["bare_sites_xy_a"] = sites
    return g


def _limit_cpu(seconds: int) -> Callable[[], None]:
    def _pre() -> None:  # runs in the child between fork and exec
        resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds + CPU_RLIMIT_GRACE_S))
    return _pre


def _private_dir() -> Path:
    d = Path(tempfile.mkdtemp(prefix="mic35_prot_"))
    os.chmod(d, 0o700)
    return d


def spawn_policy(tmp: Path, cpu_limit_s: float) -> subprocess.Popen:
    env = S1.evaluator_env()
    mpl = tmp / "mpl"
    mpl.mkdir(mode=0o700)
    env.update({"MPLBACKEND": "Agg", "MPLCONFIGDIR": str(mpl), "HOME": str(tmp)})
    S1.assert_env_salt_free(env)
    src_dir = str(Path(__file__).resolve().parents[1])
    cmd = [sys.executable, "-I", "-B", "-c", _POLICY_BOOT, src_dir]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            env=env, cwd="/", close_fds=True, start_new_session=True,
                            preexec_fn=_limit_cpu(max(1, int(math.ceil(cpu_limit_s)))))


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:  # pragma: no cover
        proc.kill()
        proc.wait()
    try:  # no orphan of the policy session survives the job
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _load_npz_checked(path: Path, route: str) -> dict[str, np.ndarray]:
    from mic_agent import afm_3_5_phase2_real as real
    from mic_agent import afm_3_5_phase2_score as score

    entries = sorted(os.listdir(path.parent))
    if entries != sorted(["mpl", NPZ_NAME]):
        raise HardGuard("private export directory holds unexpected entries")
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        raise JobFailure("policy reported done without a prediction file") from None
    if _stat.S_ISLNK(st.st_mode) or not _stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise HardGuard("prediction file must be a single-link regular file")
    if st.st_size > MAX_NPZ_BYTES:
        raise HardGuard("prediction file exceeds the size cap")
    if route == "synthetic":
        payload = score.load_payload_npz(path, "score")
        qxy, z = score.eval_grid()
        for k, v in payload.items():
            if k in score.REQUIRED_PRED + score.OPTIONAL_PRED and v.shape != (len(qxy), len(z)):
                raise HardGuard(f"prediction {k} has a wrong shape")
        if "obs_cmd" not in payload:
            raise HardGuard("prediction payload lacks obs_cmd")
        return payload
    out: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(real.FIELD_KEYS):
            raise HardGuard("real prediction keys refused")
        for k in real.FIELD_KEYS:
            out[k] = np.array(z[k], dtype=z[k].dtype, copy=True)
    real.validate_fields(out)  # exact keys, float64, exact shapes
    return out


def run_episode(*, route: str, arm: str, strategy_seed: int | None, config: Mapping[str, Any] | None,
                noise: str, noise_csv: str | None, backend: Any, wall_s: float, cpu_s: float) -> Episode:
    """Run one job in a fresh sterile policy process against ``backend``. Raises ``HardGuard`` on any
    integrity breach and ``JobFailure`` on timeout / early exit; reports a policy exception as
    ``Episode(status="policy_failed")``."""
    from mic_agent import afm_3_5_phase2_score as score

    if route not in ROUTES:
        raise HardGuard("unknown route")
    real_route = route == "real"
    deadline = time.monotonic() + max(0.0, wall_s)
    tmp = _private_dir()
    proc = None
    ledger = S1.EpisodeLedger()
    trusted: list[dict[str, Any]] = []
    closed = False
    try:
        proc = spawn_policy(tmp, cpu_s)
        reader = _LineReader(proc.stdout.fileno())  # type: ignore[union-attr]
        spec = {"route": route, "arm": arm, "strategy_seed": strategy_seed,
                "config": None if config is None else dict(config), "noise": noise, "noise_csv": noise_csv,
                "out_dir": str(tmp)}
        _validate_spec(spec)

        def reply(obj: dict[str, Any], cmd: str) -> None:
            S1.validate_response(obj, cmd)
            try:
                proc.stdin.write(S1.strict_dumps(obj).encode("utf-8") + b"\n")  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
            except (BrokenPipeError, OSError):
                raise JobFailure("policy process ended during the episode") from None

        try:
            proc.stdin.write(S1.strict_dumps(spec).encode("utf-8") + b"\n")  # type: ignore[union-attr]
            proc.stdin.flush()  # type: ignore[union-attr]
        except (BrokenPipeError, OSError):
            raise JobFailure("policy process failed to start") from None
        while True:
            line = reader.readline(deadline)
            try:
                msg = S1.strict_loads(line, max_depth=S1.MAX_FILE_JSON_DEPTH)
            except S1.GuardViolation as exc:
                raise HardGuard(f"policy sent malformed JSON: {exc}") from None
            cmd = msg.get("cmd") if isinstance(msg, dict) else None
            if cmd == "fail":
                if set(msg) != FAIL_KEYS or not isinstance(msg["error"], str) or \
                        msg["stage"] not in ("setup", "policy", "export"):
                    raise HardGuard("malformed policy failure report")
                if msg["stage"] == "setup":
                    raise HardGuard(f"policy setup refused: {safe_error(msg['error'])}")
                if msg["stage"] == "export" and not closed:
                    raise HardGuard("export stage reported before close")
                if not closed and hasattr(backend, "abort"):
                    backend.abort()
                return Episode("policy_failed", safe_error(f"{msg['stage']}: {msg['error']}"), trusted,
                               ledger.summary())
            if cmd == "done":
                if not closed or set(msg) != DONE_KEYS:
                    raise HardGuard("done before an acknowledged close, or malformed")
                break
            if closed:
                raise HardGuard("policy action after close")
            try:
                req = S1.validate_request(msg, "real")
            except S1.GuardViolation as exc:
                raise HardGuard(f"protocol violation: {exc}") from None
            if cmd == "reset":
                try:
                    x, y, z = S1.check_finite_command(req["x"], req["y"], req["z"])
                    if real_route:
                        S1.assert_real_xy_allowed(x, y)
                    ledger.on_reset(x, y, z)
                except S1.GuardViolation as exc:
                    raise HardGuard(f"poisoned at reset: {exc}") from None
                o = backend.reset(x, y, z)
                trusted.append(o)
                reply({"ok": True, "obs": o}, "reset")
            elif cmd == "measure_batch":
                out = []
                for p in req["points"]:
                    try:
                        x, y, z, d = S1.check_finite_command(*p)
                        if real_route:
                            S1.assert_real_xy_allowed(x, y)  # exact bitwise mesh node + dual-set guard
                        ledger.on_measure(d)
                    except S1.GuardViolation as exc:
                        raise HardGuard(f"poisoned at measure: {exc}") from None
                    o = backend.measure(x, y, z, d)
                    if (o["command_x_a"], o["command_y_a"], o["command_z_a"]) != (x, y, z) or o["dwell_s"] != d:
                        raise HardGuard("simulator echo differs from the command")
                    trusted.append(o)
                    out.append(o)
                    if time.monotonic() > deadline:
                        raise JobFailure("wall-clock budget exhausted during measurement")
                reply({"ok": True, "obs_list": out, "elapsed_time_s": float(out[-1]["time_s"]),
                       "measurement_count": len(ledger.dwells)}, "measure_batch")
            else:  # close
                summ = ledger.summary()
                if not summ["complete"] or len(trusted) != PAID_STEPS + 1:
                    raise HardGuard("close with an incomplete or poisoned ledger")
                backend.close()
                closed = True
                reply({"ok": True, "ledger": summ}, "close")
        # done: validate the public extras, then the prediction-only transfer.
        eig = msg["eig"]
        if not (isinstance(eig, list) and len(eig) == PAID_STEPS
                and all(type(v) in (int, float) and math.isfinite(v) and v >= 0.0 for v in eig)):
            raise HardGuard("eig must be 256 finite non-negative values")
        recon = msg["recon"]
        if not (isinstance(recon, dict) and set(recon) <= RECON_KEYS and _scalar_tree(recon)):
            raise HardGuard("recon metrics malformed")
        gauges = msg["gauges"]
        if real_route:
            gauges = accept_gauges(gauges, trusted)
        elif gauges is not None:
            raise HardGuard("gauges are real-route only")
        try:
            rc = proc.wait(timeout=max(1.0, min(60.0, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            raise JobFailure("policy process did not exit after done") from None
        if rc != 0:
            raise JobFailure(f"policy process exited with {rc}")
        try:
            payload = _load_npz_checked(tmp / NPZ_NAME, route)
        except (HardGuard, JobFailure):
            raise
        except Exception as exc:  # pickled / object / malformed archives are tampering, never data
            raise HardGuard(f"prediction file refused: {type(exc).__name__}") from None
        chron = score.obs_cmd_array(score.as_measurements(trusted))
        if payload["obs_cmd"].shape != chron.shape or not np.array_equal(payload["obs_cmd"], chron):
            raise HardGuard("prediction obs_cmd differs from the trusted chronology")
        return Episode("done", None, trusted, ledger.summary(), [float(v) for v in eig], dict(recon), gauges,
                       payload)
    except BaseException:
        if not closed and hasattr(backend, "abort"):
            backend.abort()
        raise
    finally:
        if proc is not None:
            _kill(proc)
            for s in (proc.stdin, proc.stdout):
                try:
                    if s is not None:
                        s.close()
                except OSError:
                    pass
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Compute budget per arm per track
# ---------------------------------------------------------------------------

class ArmBudget:
    def __init__(self, cpu_cap: float = ARM_CPU_CAP_S, wall_cap: float = ARM_WALL_CAP_S) -> None:
        self.cpu_cap, self.wall_cap = cpu_cap, wall_cap
        self.used: dict[str, dict[str, float]] = {}

    def _u(self, arm: str) -> dict[str, float]:
        return self.used.setdefault(arm, {"wall_s": 0.0, "cpu_s": 0.0, "cpu_parent_s": 0.0, "cpu_children_s": 0.0})

    def remaining(self, arm: str) -> tuple[float, float]:
        u = self._u(arm)
        return self.wall_cap - u["wall_s"], self.cpu_cap - u["cpu_s"]

    def exhausted(self, arm: str) -> bool:
        w, c = self.remaining(arm)
        return w <= 0.0 or c <= 0.0

    def charge(self, arm: str, t: Mapping[str, float]) -> None:
        u = self._u(arm)
        for k in u:
            u[k] += float(t[k])

    def report(self) -> dict[str, Any]:
        return {a: {**u, "cap_wall_s": self.wall_cap, "cap_cpu_s": self.cpu_cap,
                    "over_cap": bool(u["wall_s"] > self.wall_cap or u["cpu_s"] > self.cpu_cap)}
                for a, u in self.used.items()}


class _Meter:
    def __enter__(self) -> "_Meter":
        self.t0, self.c0 = time.perf_counter(), _cpu()
        return self

    def __exit__(self, *exc: Any) -> None:
        c1 = _cpu()
        self.timings = {"wall_s": time.perf_counter() - self.t0, "cpu_parent_s": c1[0] - self.c0[0],
                        "cpu_children_s": c1[1] - self.c0[1]}
        self.timings["cpu_s"] = self.timings["cpu_parent_s"] + self.timings["cpu_children_s"]


# ---------------------------------------------------------------------------
# Scoring (trusted supervisor)
# ---------------------------------------------------------------------------

def locked_c(calibration_lock: Mapping[str, Any] | None) -> float:
    """Locked c from the C-3 lock (``None`` encodes +inf; a missing lock is +inf, fail closed)."""
    if not isinstance(calibration_lock, Mapping):
        return math.inf
    c = calibration_lock["calibration"][CALIBRATION_ARM]["c"]
    return math.inf if c is None else float(c)


def synthetic_metrics(truth: Any, condition: str, ep: Episode, c: float | None) -> dict[str, Any]:
    """Section 4.1 metrics (score.score_arrays) + interval coverage (stats.coverage_summary, total and apex) +
    deconvolution, recon, EIG and ledger diagnostics. JSON-ready; non-finite values are None and listed."""
    from mic_agent import afm_3_5_phase2_score as score
    from mic_agent import afm_3_5_phase2_stats as stats

    p = ep.payload or {}
    tf = score.truth_fields(truth)
    m = score.score_arrays(tf, p, sampled_xy=p.get("sampled_xy"), phase_rms_rad=p.get("phase_rms_rad"),
                           interval_scale=c)
    out = score.json_ready(m)
    if condition in S1.CONDITIONS:
        out["deconv"] = score.json_ready(score.deconv_metrics(truth, condition, p["obs_cmd"], p.get("col_xyz_df")))
    if "sigma_total_ev" in p:
        cc = math.inf if c is None else c
        out["interval"] = {
            "total": stats.coverage_summary(tf["u_total_ev"], p["u_total_ev"], p["sigma_total_ev"], cc),
            "apex": (stats.coverage_summary(tf["u_apex_ev"], p["u_apex_ev"], p["sigma_apex_ev"], cc)
                     if "sigma_apex_ev" in p else None),
        }
    out["recon"] = dict(ep.recon or {})
    out.update(eig_stats(ep.eig or []))
    out["ledger"] = {k: ep.ledger[k] for k in ("resets", "paid_steps", "cumulative_dwell_s", "complete", "poisoned")}
    return out


def metrics_failure(metrics: Mapping[str, Any]) -> str | None:
    bad = [k for k in REQUIRED_METRICS if not (type(metrics.get(k)) is float and math.isfinite(metrics[k]))]
    return f"non-finite or missing metrics: {bad}" if bad else None


def calibration_record_arrays(truth_u: np.ndarray, payload: Mapping[str, np.ndarray] | None) -> tuple[Any, Any, str | None]:
    """(mean, sigma, failure) exactly as ``stats.calibrate`` judges a fit: no fit, no sigma or a non-finite mean
    is a failed seed; sigma <= 0 / non-finite on a finite fit stays as invalid points (r = +inf)."""
    if payload is None:
        return None, None, "no prediction"
    mean = payload.get("u_total_ev")
    sigma = payload.get("sigma_total_ev")
    if mean is None or sigma is None:
        return None, None, "fit emitted no predictive sigma"
    if mean.shape != truth_u.shape or sigma.shape != truth_u.shape:
        return None, None, "prediction shape mismatch"
    if not np.all(np.isfinite(mean)):
        return None, None, "non-finite predictive mean"
    return mean, sigma, None


def undefined_coverage(c: float) -> dict[str, Any]:
    """``stats.coverage_summary(truth, None, None, c)`` without any truth: the failure-only per-seed entry (its value
    never depends on truth)."""
    from mic_agent import afm_3_5_phase2_stats as stats

    return {"n_points": int(stats.GRID_SHAPE[0] * stats.GRID_SHAPE[1]), "c": stats._jf(float(c)),
            "interval_defined": False, "invalid_fraction": 1.0, "coverage": None, "mean_width_ev": None,
            "z_bands": {b[0]: {"coverage": None, "invalid_fraction": 1.0} for b in stats.Z_BANDS},
            "gauge_plane_z29": {"n": stats.GRID_SHAPE[0], "invalid_fraction": 1.0, "coverage": None}}


def calibrate_records(arrays: Mapping[int, tuple[Any, Any, Any]]) -> dict[str, Any]:
    """``stats.calibrate`` when every seed has truth. If some seed has no truth (budget exhaustion before any
    access, or a job that never built its simulator), that seed is a failed fit and the same section 4.2 object is
    computed from failure-only entries: c = +inf, LOSO over the remaining ratios exactly as ``stats.calibrate``,
    per-seed coverage from ``stats.coverage_summary`` for fitted seeds and ``undefined_coverage`` otherwise. No
    truth is invented."""
    from mic_agent import afm_3_5_phase2_stats as stats

    seeds = stats.CALIBRATION_SEEDS
    if set(arrays) != set(seeds):
        raise HardGuard("calibration arrays must cover 20..29")
    if all(arrays[s][0] is not None for s in seeds):
        return stats.calibrate([{"case_seed": s, "truth": arrays[s][0], "mean": arrays[s][1], "sigma": arrays[s][2]}
                                for s in seeds])
    ratios: dict[int, np.ndarray | None] = {}
    failed: list[int] = []
    for sd in seeds:
        t, m, sg = arrays[sd]
        if t is None or m is None or sg is None or not np.all(np.isfinite(m)):
            failed.append(sd)
            ratios[sd] = None
            continue
        t = stats._check_array("truth", t, False)
        if not np.all(np.isfinite(t)):
            raise ValueError("truth must be finite")
        ratios[sd] = stats._ratios(t, stats._check_array("mean", m, False), stats._check_array("sigma", sg, False))

    def _lock(group: tuple) -> float:
        if any(ratios[x] is None for x in group):
            return math.inf
        q = stats._nearest_rank_p90(np.concatenate([ratios[x].ravel() for x in group]))
        return max(1.0, q) if math.isfinite(q) else math.inf

    c = _lock(seeds)
    loso = {str(sd): stats._jf(_lock(tuple(x for x in seeds if x != sd))) for sd in seeds}
    per_seed = {}
    for sd in seeds:
        t, m, sg = arrays[sd]
        ok = sd not in failed
        per_seed[str(sd)] = {"fit_failed": not ok,
                             "at_locked_c": stats.coverage_summary(t, m, sg, c) if ok else undefined_coverage(c),
                             "at_c_1": stats.coverage_summary(t, m, sg, 1.0) if ok else undefined_coverage(1.0)}
    n_total = len(seeds) * stats.GRID_SHAPE[0] * stats.GRID_SHAPE[1]
    finite = math.isfinite(c)
    return {"target_field": "U_total", "n_pairs": n_total, "nearest_rank_index_0based": stats.nearest_rank_index(n_total),
            "c": stats._jf(c), "c_is_infinite": not finite, "calibrated": bool(finite),
            "ci_status": "calibrated" if finite else "FAIL/uncalibrated", "failed_seeds": failed, "loso_c": loso,
            "loso_c_any_infinite": any(v is None for v in loso.values()), "per_seed": per_seed}


def build_calibration_lock(freeze_sha256: str, c2_sha256: str, records: list[dict[str, Any]],
                           arrays: Mapping[int, tuple[Any, Any, Any]], timing: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble ``mic35_calibration/1`` from the 10 status records and the in-memory (truth|None, mean|None,
    sigma|None) triples; ``failed_seeds`` must equal the failed status records (fail closed otherwise)."""
    seeds = [r["case_seed"] for r in records]
    if seeds != list(range(20, 30)) or set(arrays) != set(seeds):
        raise HardGuard("calibration records must cover 20..29 in order")
    for r in records:
        if arrays[r["case_seed"]][0] is None and not r["failed"]:
            raise HardGuard("a calibration seed without truth must be a failed record")
    cal = calibrate_records(arrays)
    failed = [r["case_seed"] for r in records if r["failed"]]
    if cal["failed_seeds"] != failed:
        raise HardGuard("calibration failed_seeds differ from the status records")
    if failed and cal["c"] is not None:
        raise HardGuard("a failed calibration seed must force c = +inf")
    return {"schema": CAL_SCHEMA, "freeze_sha256": freeze_sha256, "c2_sha256": c2_sha256,
            "calibration": {CALIBRATION_ARM: cal}, "records": records, "timing": dict(timing)}


# ---------------------------------------------------------------------------
# Output and status files
# ---------------------------------------------------------------------------

def _safe_mkdirs(root: Path, rel: str) -> Path:
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        if os.path.lexists(cur):
            if cur.is_symlink() or not cur.is_dir():
                raise HardGuard("output path component is a symlink or not a directory")
        else:
            os.mkdir(cur, 0o755)
    return cur


def write_new(path: Path, raw: bytes, cap: int) -> None:
    if len(raw) > cap:
        raise HardGuard("output exceeds its size cap")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)


class StatusLog:
    """Append-only progress for the Controller: launch.json (once), events.jsonl, abort.json (once)."""

    def __init__(self, repo_root: Path, track: str) -> None:
        self.dir = _safe_mkdirs(repo_root, f"{STATUS_REL}/{track}")
        os.chmod(self.dir, 0o700)

    def launch(self, info: Mapping[str, Any]) -> None:
        try:
            write_new(self.dir / "launch.json", compact_bytes(dict(info)) + b"\n", 1 << 16)
        except FileExistsError:
            raise HardGuard("this track was already launched (no relaunch, no rerun)") from None

    def event(self, **kw: Any) -> None:
        line = compact_bytes({"at_jst": now_jst(), **kw}) + b"\n"
        fd = os.open(self.dir / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
                     0o600)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)

    def abort(self, info: Mapping[str, Any]) -> None:
        try:
            write_new(self.dir / "abort.json", compact_bytes(dict(info)) + b"\n", 1 << 16)
        except FileExistsError:
            pass


def _head(repo_root: Path) -> str:
    return _git_bytes(repo_root, "rev-parse", "HEAD").decode().strip()


def provenance(repo_root: Path, track: str) -> dict[str, Any]:
    import scipy

    return {"command": COMMAND_TEMPLATE.format(track=track), "code_commit": _head(repo_root),
            "protected_version": PROTECTED_VERSION, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "started_jst": now_jst()}


# ---------------------------------------------------------------------------
# Production supervisor
# ---------------------------------------------------------------------------

def _require_parent() -> None:
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise HardGuard("the protected supervisor must run under python -I -B")
    S1.assert_env_salt_free(os.environ)


class _Track:
    def __init__(self, track: str, salt: str | None) -> None:
        from mic_agent import afm_3_5_phase2_sf2 as sf2

        if track not in TRACKS:
            raise HardGuard("unknown track")
        _require_parent()
        self.sf2, self.track = sf2, track
        self.repo = S1.REPO_ROOT
        self.permit = sf2.authorize(track)  # deep C-1 / freeze / Council / lock verification up front
        p = self.permit
        self.pin = (p.freeze_sha256, p.c2_sha256, p.c3_sha256, S1.sha256_json(p.seal), p.layout)
        self.roster = sf2.jobs_for(track)
        self._invariants()
        cfg = p.freeze.get("config")
        if not isinstance(cfg, dict) or set(cfg) != set(sf2.ARMS) or \
                any(not (v is None or isinstance(v, dict)) for v in cfg.values()):
            raise HardGuard("freeze config must map exactly the six arms to a flat dict or null")
        self.config = cfg
        self.secret: str | None = None
        if track in SALTED_TRACKS:
            self.secret = S1.authorize_salted_key(p.seal, SPLIT_OF_TRACK[track], salt)
        elif salt is not None:
            raise HardGuard("this track takes no salt")
        self.key = self.secret if track in SALTED_TRACKS else (S1.DESIGN_DEV_PUBLIC_LABEL if track == "stress" else None)
        self.out = self.repo / OUTPUTS[track]
        if os.path.lexists(self.out):
            raise HardGuard("canonical output already exists (no overwrite)")
        self.noise_csv = str(S1.verify_noise_csv(p.layout.noise_csv))
        self.noise_source = "empirical_csv"
        self.c = locked_c(p.calibration_lock) if track != "calibration" else None
        self.budget = ArmBudget()

    def _invariants(self, job: Any = None) -> None:
        p, sf2 = self.permit, self.sf2
        if type(p) is not sf2.Permit or p.production is not True or p.track != self.track:
            raise HardGuard("permit is not the production permit of this track")
        if p.jobs != self.roster or len(self.roster) != sf2.EXPECTED_JOB_COUNTS[self.track]:
            raise HardGuard("permit roster differs from the frozen roster")
        now = (p.freeze_sha256, p.c2_sha256, p.c3_sha256, S1.sha256_json(p.seal), p.layout)
        if now != self.pin or p.layout != S1.production_layout():
            raise HardGuard("permit bindings drifted")
        if (self.track == "calibration") != (p.c3_sha256 is None):
            raise HardGuard("C-3 binding inconsistent with the track")
        if job is not None and (type(job) is not sf2.Job or job not in self.roster):
            raise HardGuard("job is not on the frozen roster")

    # -- one synthetic job ------------------------------------------------
    def _streams(self, job: Any) -> tuple[int, int]:
        split = SPLIT_OF_TRACK[self.track]
        S1.check_seed(split, job.case_seed)
        return (S1.derive_stream_seed(self.key, split, job.case_seed, "truth"),
                S1.derive_stream_seed(self.key, split, job.case_seed, "noise"))

    def _build(self, job: Any) -> tuple[Any, Any]:
        """(backend, truth) of one synthetic job: one derivation of both streams and one twin, called only after
        ``require_reserved`` and the budget test. Any exception here is an integrity failure (hard)."""
        ts, ns = self._streams(job)
        if self.track == "stress":
            from mic_agent import afm_3_5_phase2_stress as stress

            twin, truth = stress.stress_twin(ts, ns, job.condition, Path(self.noise_csv))
        else:
            twin = S1.build_synthetic_twin(ts, ns, job.condition, self.noise_csv)
            truth = twin._truth
        del ts, ns
        return TwinBackend(twin), truth

    def _open_real(self, job: Any) -> Any:
        from mic_agent import afm_3_5_phase2_real as real

        return RealBackend(real.open_masked_sim(self.permit, job))

    def _episode(self, job: Any, backend: Any, route: str) -> Episode:
        wall, cpu = self.budget.remaining(job.arm)
        return run_episode(route=route, arm=job.arm, strategy_seed=job.strategy_seed,
                           config=self.config[job.arm], noise=self.noise_source, noise_csv=self.noise_csv,
                           backend=backend, wall_s=wall, cpu_s=cpu)

    def run_job(self, job: Any) -> tuple[dict[str, Any], Any]:
        """Returns (row-without-digest, private calibration triple (truth|None, mean|None, sigma|None) or None).
        Setup (reservation check, budget test, simulator/truth build) failures, guard violations, permit drift and
        ledger errors raise ``HardGuard``; only policy, fit, timeout, budget and scoring failures are ordinary."""
        from mic_agent import afm_3_5_phase2_score as score

        error: str | None = None
        ep: Episode | None = None
        private: list[Any] | None = [None, None, None] if self.track == "calibration" else None
        extra: dict[str, Any] = {}
        with _Meter() as meter:
            truth = None
            try:
                try:
                    self.permit.require_reserved(job)
                    exhausted = self.budget.exhausted(job.arm)
                    if not exhausted:
                        if self.track == "fresh":
                            backend, route = self._open_real(job), "real"
                        else:
                            backend, truth = self._build(job)
                            route = "synthetic"
                            if private is not None:
                                private[0] = score.truth_fields(truth)["u_total_ev"]
                except HardGuard:
                    raise
                except Exception as exc:
                    raise HardGuard(f"setup: {safe_error(exc, self.secret)}") from None
                if exhausted:
                    raise JobFailure("arm compute cap exhausted before this job (no access)")
                ep = self._episode(job, backend, route)
                if ep.status != "done":
                    raise JobFailure(ep.error or "policy failed")
                if self.track == "calibration":
                    mean, sigma, err = calibration_record_arrays(private[0], ep.payload)
                    private[1], private[2] = mean, sigma
                    if err:
                        raise JobFailure(err)
                elif self.track == "fresh":
                    from mic_agent import afm_3_5_phase2_real as real

                    res = real.score_fresh(self.permit, job, ep.payload)
                    extra = {k: res[k] for k in ("df_rmse_full_hz", "df_rmse_near_hz", "current_rmse_full_na",
                                                 "current_rmse_near_na", "guard_hits")}
                    extra["gauges"] = ep.gauges
                    extra.update(eig_stats(ep.eig or []))
                    extra["recon"] = dict(ep.recon or {})
                    extra["ledger"] = {k: ep.ledger[k] for k in ("resets", "paid_steps", "cumulative_dwell_s",
                                                                 "complete", "poisoned")}
                    if res["failed"]:
                        raise JobFailure(f"fresh score failed: {res.get('reason')}")
                else:
                    c = self.c if job.arm == CALIBRATION_ARM else None
                    extra = {"metrics": synthetic_metrics(truth, job.condition, ep, c)}
                    fail = metrics_failure(extra["metrics"])
                    if fail:
                        raise JobFailure(fail)
            except JobFailure as exc:
                error = safe_error(str(exc), self.secret)
            except HardGuard:
                raise
            except (self.sf2.SF2Error, S1.LedgerError) as exc:
                raise HardGuard(f"permit/ledger: {safe_error(exc, self.secret)}") from None
            except S1.GuardViolation as exc:
                raise HardGuard(f"guard: {safe_error(exc, self.secret)}") from None
            except Exception as exc:  # scientific failure in trusted scoring code: recorded, not hidden
                error = safe_error(exc, self.secret)
            finally:
                truth = None
        t = meter.timings
        self.budget.charge(job.arm, t)
        used = self.budget.used[job.arm]
        if error is None and (used["wall_s"] > self.budget.wall_cap or used["cpu_s"] > self.budget.cpu_cap):
            error = "arm compute cap exceeded during this job (fail closed)"
        if error is not None and private is not None:
            private[1] = private[2] = None
        row: dict[str, Any] = {"arm": job.arm, "case_seed": job.case_seed, "condition": job.condition,
                               "failed": error is not None, "error": error, "timings": t}
        if self.track == "calibration":
            return row, (tuple(private) if private is not None else None)
        row["strategy_seed"] = job.strategy_seed
        if self.track == "fresh":
            for k in ("df_rmse_full_hz", "df_rmse_near_hz", "current_rmse_full_na", "current_rmse_near_na",
                      "guard_hits", "gauges"):
                row[k] = extra.get(k)
            for k in ("eig_sha256", "eig_mean_per_s", "eig_sum_nat", "recon", "ledger"):
                row[k] = extra.get(k)
        else:
            row["metrics"] = extra.get("metrics")
        return row, None

    # -- whole track ------------------------------------------------------
    def run(self) -> int:
        status = StatusLog(self.repo, self.track)
        prov = provenance(self.repo, self.track)
        status.launch({"track": self.track, "n_jobs": len(self.roster), **prov})
        self.permit.enroll()
        rows: list[dict[str, Any]] = []
        cal_arrays: dict[int, tuple] = {}
        t0 = time.perf_counter()
        for i, job in enumerate(self.roster):
            self._invariants(job)
            self.permit.reserve(job)
            status.event(index=i, job_id=job.job_id, event="reserved")
            try:
                self.permit.require_reserved(job)
                row, private = self.run_job(job)
            except BaseException as exc:
                err = safe_error(f"hard guard: {exc}" if isinstance(exc, HardGuard) else exc, self.secret)
                fail_row = {"arm": job.arm, "case_seed": job.case_seed, "condition": job.condition, "failed": True,
                            "error": err, "timings": None}
                try:
                    if self.track != "calibration":
                        fail_row["strategy_seed"] = job.strategy_seed
                        self.permit.finish(job, compact_row(fail_row))
                    else:
                        self.permit.finish(job, fail_row)
                finally:
                    status.event(index=i, job_id=job.job_id, event="abort", error=err)
                    status.abort({"track": self.track, "index": i, "job_id": job.job_id, "error": err,
                                  "at_jst": now_jst(), "action": "Controller escalation; no relaunch, no retry"})
                raise HardGuard(err) from None
            if self.track == "calibration":
                rec = {k: row[k] for k in CAL_ROW_KEYS}
                self.permit.finish(job, rec)
                rec["result_sha256"] = self.sf2.result_sha256({k: row[k] for k in CAL_ROW_KEYS}, job)
                rows.append(rec)
                if private is not None:
                    cal_arrays[job.case_seed] = private
            else:
                comp = compact_row(row)
                self.permit.finish(job, comp)
                row["result_sha256"] = self.sf2.result_sha256(comp, job)
                rows.append(row)
            status.event(index=i, job_id=job.job_id, event="finished", failed=row["failed"], error=row["error"])
        timing = {"arms": self.budget.report(), "track_wall_s": time.perf_counter() - t0}
        if self.track == "calibration":
            obj = build_calibration_lock(self.permit.freeze_sha256, self.permit.c2_sha256, rows, cal_arrays, timing)
            cal_arrays.clear()
            self.sf2.validate_calibration_lock(obj, self.permit.freeze_sha256, self.permit.c2_sha256)
            raw = compact_bytes(obj)
            if S1.strict_loads(raw, max_depth=S1.MAX_FILE_JSON_DEPTH) != obj:
                raise HardGuard("calibration lock is not strict JSON round-trip")
            cap = MAX_CAL_LOCK_BYTES
        else:
            p = self.permit
            obj = {"schema": SUMMARY_SCHEMA, "track": self.track, "provenance": {**prov, "finished_jst": now_jst()},
                   "bindings": {"freeze_sha256": p.freeze_sha256, "c2_sha256": p.c2_sha256, "c3_sha256": p.c3_sha256,
                                "calibration_c": None if not math.isfinite(self.c) else self.c,
                                "calibration_c_is_infinite": not math.isfinite(self.c),
                                "salt_commitment_sha256": p.seal.get("salt_commitment_sha256"),
                                "jobs_sha256": self.sf2.jobs_sha256(self.track)},
                   "roster": {"n_jobs": len(rows), "n_failed": sum(r["failed"] for r in rows), "complete": True},
                   "rows": rows, "timing": timing}
            raw = compact_bytes(obj)
            if strict_json_loads(raw) != obj:
                raise HardGuard("summary is not strict JSON round-trip")
            cap = MAX_SUMMARY_BYTES
        _safe_mkdirs(self.repo, str(Path(OUTPUTS[self.track]).parent))
        write_new(self.out, raw, cap)
        status.event(event="complete", output=OUTPUTS[self.track], n_failed=sum(r["failed"] for r in rows))
        return 0


def run_production(track: str, salt: str | None) -> int:
    """Controller-only entry (called by the CLI after the clean exec). Exit 0 complete, 3 hard abort."""
    t = _Track(track, salt)
    del salt
    return t.run()


# ---------------------------------------------------------------------------
# Fixed-design preflight (no synthetic access, no protected reads, writes nothing)
# ---------------------------------------------------------------------------

def preflight() -> dict[str, Any]:
    from mic_agent import afm_3_5_phase2_real as real
    from mic_agent import afm_3_5_phase2_runner as rn
    from mic_agent import afm_3_5_phase2_sf2 as sf2

    mesh = real.require_exact_mesh()
    rn._real_guard_sites(rn.real_uniform_4x4_sites())
    for s in sf2.REAL_STRATEGY_SEEDS:
        from mic_agent.afm_3_5_baseline import random_16_sites

        rn._real_guard_sites(random_16_sites(s, n_sites=16))
    for arm in sf2.ARMS:
        if not callable(rn.resolve_execute(arm)):
            raise HardGuard(f"arm {arm} has no execute")
    counts = {t: len(sf2.jobs_for(t)) for t in TRACKS}
    if counts != dict(sf2.EXPECTED_JOB_COUNTS):
        raise HardGuard("roster counts differ")
    return {"mesh_nodes_allowed": mesh["n_allowed"], "mesh_min_linf_a": mesh["min_linf_a"],
            "roster": counts, "outputs_absent": {t: not os.path.lexists(S1.REPO_ROOT / r) for t, r in OUTPUTS.items()},
            "arms": list(sf2.ARMS), "cap_cpu_s": ARM_CPU_CAP_S, "cap_wall_s": ARM_WALL_CAP_S}


# ---------------------------------------------------------------------------
# Fixture-only smoke path (disjoint schema; S1 fixture registry; no protected reads)
# ---------------------------------------------------------------------------

FIXTURE_TRACK = "fixture"


@dataclass(frozen=True)
class FixtureJob:
    arm: str
    case_seed: int
    strategy_seed: int | None
    condition: str = "clean"
    track: str = FIXTURE_TRACK

    def __post_init__(self) -> None:
        from mic_agent import afm_3_5_phase2_runner as rn

        if self.track != FIXTURE_TRACK or self.condition != "clean":
            raise S1.GuardViolation("fixture jobs are track 'fixture', condition 'clean'")
        if self.arm not in rn.ALL_ARMS:
            raise S1.GuardViolation("unknown arm")
        S1.check_seed(S1.FIXTURE_SPLIT, self.case_seed, fixture=True)  # 900000..900009 only
        if (self.arm == "random_16_tik") != (self.strategy_seed is not None):
            raise S1.GuardViolation("strategy_seed only for random_16_tik")


def fixture_jobs(arms: Sequence[str], seeds: Sequence[int]) -> list[FixtureJob]:
    return [FixtureJob(a, s, 10000 + (s - 900000) if a == "random_16_tik" else None) for a in arms for s in seeds]


def run_fixture_job(job: FixtureJob, *, wall_s: float = ARM_WALL_CAP_S, cpu_s: float = ARM_CPU_CAP_S) -> dict[str, Any]:
    """One fixture job through the common supervisor episode, scored by the isolated S1 fixture scorer."""
    from mic_agent import afm_3_5_phase2_score as score

    if type(job) is not FixtureJob:
        raise S1.GuardViolation("fixture path accepts FixtureJob only")
    error, metrics = None, None
    with _Meter() as meter:
        backend = FixtureBackend(job.case_seed, job.condition)
        try:
            ep = run_episode(route="synthetic", arm=job.arm, strategy_seed=job.strategy_seed, config=None,
                             noise="fixture_const", noise_csv=None, backend=backend, wall_s=wall_s, cpu_s=cpu_s)
            if ep.status != "done":
                raise JobFailure(ep.error or "policy failed")
            arrays = dict(ep.payload or {})
            metrics = score.run_evaluator(S1.FIXTURE_SPLIT, "score", job.case_seed, job.condition, arrays)
            metrics.update(eig_stats(ep.eig or []))
            metrics["recon"] = dict(ep.recon or {})
            error = metrics_failure(metrics)
        except JobFailure as exc:
            error = safe_error(str(exc))
    return {"arm": job.arm, "case_seed": job.case_seed, "condition": job.condition, "failed": error is not None,
            "error": error, "timings": meter.timings, "strategy_seed": job.strategy_seed, "metrics": metrics}


def run_fixture_smoke(arms: Sequence[str] | None = None, seeds: Sequence[int] = (900000,)) -> dict[str, Any]:
    from mic_agent import afm_3_5_phase2_runner as rn

    rows = [run_fixture_job(j) for j in fixture_jobs(list(arms or rn.ALL_ARMS), seeds)]
    return {"schema": "mic35_protected_fixture_smoke/1", "rows": rows,
            "n_failed": sum(r["failed"] for r in rows)}


__all__ = [
    "TRACKS", "OUTPUTS", "HardGuard", "JobFailure", "Episode", "run_episode", "run_production", "preflight",
    "policy_main", "compact_row", "row_result_sha256", "read_bounded_json", "read_tracked_summary",
    "strict_json_loads", "build_calibration_lock", "calibration_record_arrays", "locked_c", "ArmBudget",
    "FixtureJob", "fixture_jobs", "run_fixture_job", "run_fixture_smoke", "TwinBackend", "RealBackend",
    "FixtureBackend", "safe_error", "accept_gauges", "calibrate_records", "undefined_coverage",
]
