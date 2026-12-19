# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 SF2-gated masked TipVoxel child transport (fresh real replay only).

S1 keeps ``real_sampling`` stage-locked forever, so the S1 ``EvaluatorClient("real")`` can never open. This
module is the separate transport used by ``afm_3_5_phase2_real.open_masked_sim``. It never changes S1.

Parent (privileged project-venv process that holds the SF2 permit, ``python -I -B``):

1. The caller has already passed ``afm_3_5_phase2_real.require_permit`` (exact SF2 types, ``production``,
   fresh track, C-1/C-3 evidence, ``permit.require_reserved(job)``).
2. ``spawn_production`` reads the live SF2 reserve marker of the job, draws a one-use 256-bit token and writes a
   persistent ``O_EXCL`` proof ``runs/afm_3_5_phase2/phase2_real_auth/NNN.issued.json`` that binds the job,
   index, reserve-marker SHA-256, freeze SHA-256 and the token's SHA-256 (never the token). A job can be issued
   once ever.
3. It starts the child in the dedicated TipVoxel uv venv as ``python -I -B -X pycache_prefix=<new empty dir>``
   with the minimal S1 evaluator environment, ``cwd=/`` and no argument other than the ``src`` directory (no
   mode, path, dataset or token in argv). The authorization travels as the first line on the child's private
   stdin pipe.

Child (untrusted simulator process):

1. Reads the authorization line, requires ``-I -B``, the dedicated uv venv (S1 ``verify_tipvoxel_runtime``) and a
   salt-free environment.
2. Independently runs ``sf2.authorize("fresh")`` (production only, C-3 lock present), checks the job against the
   frozen roster, checks the SF2 progress shows exactly this job reserved and unfinished, re-hashes the live
   reserve marker, verifies the issued proof and the token hash, then consumes the proof with an ``O_EXCL``
   ``NNN.consumed.json``. Only then does it open the simulator.
3. Opens only the reviewed NaN-masked HDF5 copy (pinned SHA-256) through S1 ``import_tipvoxel_api`` (clean pinned
   checkout, tracked ``.py`` only, empty pycache prefix) with the S1 nominal calibration (Q=3000,
   tau_z=0.015 s, PLL 8/300, drift 0) and the S1 metadata check.
4. Serves S1-validated JSON lines (``reset``, ``measure_batch``, ``close``) with the S1 ``EpisodeLedger``, exact
   mesh guard and observation sanitizer; one episode per process; exits after ``close``.

``mode == "fixture"`` (tests) serves the same protocol over an analytic mock simulator. It touches no file, no
SF2 state and no dataset, so it is no route to protected data. Its public info says ``fixture_real`` and the
real proxy refuses it.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import os
import shutil
import stat as _stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from mic_agent import afm_3_5_phase2_eval as S1
from mic_agent.afm_3_5_phase2_eval import (
    MAX_LINE_BYTES,
    PUBLIC_CALIBRATION,
    REAL_DRIFT_A_PER_S,
    REVIEWED_ARTIFACTS,
    GuardViolation,
    EpisodeLedger,
    assert_env_salt_free,
    assert_real_xy_allowed,
    check_finite_command,
    sanitize_observation,
    sha256_file,
    strict_dumps,
    strict_loads,
    validate_request,
    validate_response,
)

SF2_MODULE = "mic_agent.afm_3_5_phase2_sf2"
FRESH_TRACK = "fresh"
AUTH_DIR_NAME = "phase2_real_auth"
PROOF_SCHEMA = "mic35_real_auth_proof/1"
CONSUMED_SCHEMA = "mic35_real_auth_consumed/1"
AUTH_KEYS = {"mode", "token", "index", "job", "reserve_sha256"}
JOB_KEYS = {"track", "arm", "condition", "case_seed", "strategy_seed"}
MAX_MARKER_BYTES = 1 << 16
SPAWN_TIMEOUT_S = 600.0

_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from mic_agent.afm_3_5_phase2_real_worker import child_main; "
    "raise SystemExit(child_main(sys.argv[2:]))"
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read_regular(path: Path, what: str) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        raise GuardViolation(f"{what} missing, unreadable or a symlink") from None
    with os.fdopen(fd, "rb") as fh:
        if not _stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise GuardViolation(f"{what} is not a regular file")
        data = fh.read(MAX_MARKER_BYTES + 1)
    if len(data) > MAX_MARKER_BYTES:
        raise GuardViolation(f"{what} exceeds size bound")
    return data


def _write_excl(path: Path, obj: Mapping[str, Any], what: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        raise GuardViolation("auth directory must not be a symlink")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400)
    except FileExistsError:
        raise GuardViolation(f"{what} already exists (once only)") from None
    try:
        os.write(fd, (strict_dumps(dict(obj)) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def auth_dir(layout: S1.Layout) -> Path:
    return layout.runs_dir / AUTH_DIR_NAME


def reserve_marker_path(layout: S1.Layout, sf2: Any, index: int) -> Path:
    return Path(layout.repo_root) / sf2.TRACKER_REL / FRESH_TRACK / "reserve" / f"{index:03d}.json"


def _job_dict(job: Any) -> dict[str, Any]:
    return {"track": job.track, "arm": job.arm, "condition": job.condition, "case_seed": job.case_seed,
            "strategy_seed": job.strategy_seed}


def _job_id(d: Mapping[str, Any]) -> str:
    return "/".join(str(d[k]) for k in ("track", "arm", "condition", "case_seed", "strategy_seed"))


# ---------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------

class Channel:
    """Parent end of one child: strict bounded JSON lines validated with S1 ``validate_response``."""

    def __init__(self, proc: subprocess.Popen, tmp: str, stderr: Any) -> None:
        self.proc, self._tmp, self._stderr = proc, tmp, stderr
        self.public: dict[str, Any] | None = None

    def _send(self, obj: Mapping[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(strict_dumps(dict(obj)).encode("utf-8") + b"\n")
        self.proc.stdin.flush()

    def _read(self, cmd: str) -> dict[str, Any]:
        assert self.proc.stdout is not None
        raw = self.proc.stdout.readline(MAX_LINE_BYTES + 1)
        if not raw:
            raise GuardViolation("child closed the channel")
        if len(raw) > MAX_LINE_BYTES or not raw.endswith(b"\n"):
            raise GuardViolation("child response exceeds bound")
        return validate_response(strict_loads(raw.rstrip(b"\n")), cmd)

    def hello(self, auth: Mapping[str, Any]) -> None:
        self._send(auth)
        resp = self._read("hello")
        if resp["ok"] is not True:
            self.close_process()
            raise GuardViolation(f"child refused to start: {resp['error']}")
        self.public = resp["public"]

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        validate_request(payload, "real")
        self._send(payload)
        return self._read(payload["cmd"])

    def close_process(self) -> int:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            rc = self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait()
        if not self._stderr.closed:
            self._stderr.close()
        shutil.rmtree(self._tmp, ignore_errors=True)
        return rc


def _venv_python() -> Path:
    return S1.tipvoxel_venv_python()


def _spawn(python: str, auth: Mapping[str, Any]) -> Channel:
    """Start a child with an empty pycache prefix, minimal env, cwd=/; authorization only on stdin."""
    tmp = tempfile.mkdtemp(prefix="mic35_real_")
    pyc = os.path.join(tmp, "pycache")
    mpl = os.path.join(tmp, "mpl")
    os.mkdir(pyc)
    os.mkdir(mpl)
    env = S1.evaluator_env()
    env.update({"MPLBACKEND": "Agg", "MPLCONFIGDIR": mpl})
    assert_env_salt_free(env)
    src_dir = str(Path(__file__).resolve().parents[1])
    cmd = [python, "-I", "-B", "-X", f"pycache_prefix={pyc}", "-c", _BOOT, src_dir]
    stderr = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, env=env, cwd="/",
                            close_fds=True)
    ch = Channel(proc, tmp, stderr)
    try:
        ch.hello(auth)
    except Exception:
        ch.close_process()
        raise
    return ch


def issue_authorization(permit: Any, job: Any, index: int, sf2: Any) -> dict[str, Any]:
    """Write the persistent one-use proof for a reserved fresh job; return the stdin authorization line.

    Callers must have passed ``afm_3_5_phase2_real.require_permit(permit, job)`` (which returned ``index``)."""
    if permit.production is not True or job.track != FRESH_TRACK or permit.jobs[index] != job:
        raise GuardViolation("production fresh permit and reserved job required")
    layout = permit.layout
    reserve_sha = _sha(_read_regular(reserve_marker_path(layout, sf2, index), "SF2 reserve marker"))
    token = os.urandom(32).hex()
    jd = _job_dict(job)
    proof = {"schema": PROOF_SCHEMA, "index": index, "job": jd, "job_id": _job_id(jd),
             "reserve_sha256": reserve_sha, "freeze_sha256": permit.freeze_sha256,
             "token_sha256": _sha(token.encode("ascii"))}
    _write_excl(auth_dir(layout) / f"{index:03d}.issued.json", proof, "authorization proof")
    return {"mode": "production", "token": token, "index": index, "job": jd, "reserve_sha256": reserve_sha}


def spawn_production(permit: Any, job: Any, index: int, sf2: Any) -> Channel:
    """Issue the one-use proof and start the dedicated-venv masked child with it on stdin."""
    python = _venv_python()
    if not Path(python).is_file():
        raise GuardViolation("dedicated TipVoxel uv venv missing (L-3)")
    auth = issue_authorization(permit, job, index, sf2)
    try:
        return _spawn(str(python), auth)
    finally:
        auth.clear()


def spawn_fixture(python: str | None = None) -> Channel:
    """Tests: start a child that serves the protocol over the analytic mock simulator (no files, no data)."""
    return _spawn(python or sys.executable, {"mode": "fixture", "token": "", "index": 0,
                                             "job": {k: None for k in JOB_KEYS}, "reserve_sha256": ""})


# ---------------------------------------------------------------------------
# Child side
# ---------------------------------------------------------------------------

def _sf2() -> Any:
    try:
        return importlib.import_module(SF2_MODULE)
    except ImportError:
        raise GuardViolation("SF2 module unavailable; production child refused") from None


def validate_auth(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict) or set(obj) != AUTH_KEYS or obj["mode"] not in ("production", "fixture"):
        raise GuardViolation("authorization line malformed")
    if not isinstance(obj["job"], dict) or set(obj["job"]) != JOB_KEYS:
        raise GuardViolation("authorization job malformed")
    if type(obj["index"]) is not int or not isinstance(obj["token"], str) or not isinstance(obj["reserve_sha256"], str):
        raise GuardViolation("authorization fields malformed")
    return obj


def authorize_production(auth: Mapping[str, Any]) -> S1.Layout:
    """Inside the child: independent SF2 authorization, live reservation and one-use proof consumption."""
    sf2 = _sf2()
    permit = sf2.authorize(FRESH_TRACK)
    if permit.production is not True or permit.track != FRESH_TRACK or permit.calibration_lock is None:
        raise GuardViolation("child authorization is not a production fresh permit with a C-3 lock")
    layout = S1.production_layout()
    if type(permit.layout) is not S1.Layout or not layout.canonical or permit.layout != layout:
        raise GuardViolation("child layout is not the canonical production layout")
    jobs = sf2.jobs_for(FRESH_TRACK)
    i, jd = auth["index"], dict(auth["job"])
    if not 0 <= i < len(jobs) or jobs[i].as_dict() != jd or jd["condition"] != "real" or jd["case_seed"] is not None:
        raise GuardViolation("authorized job is not on the frozen fresh roster")
    prog = sf2.progress(FRESH_TRACK)
    seq = prog.get("sequence") or []
    if prog.get("next_action") != f"finish_or_record_crash:{i}" or len(seq) != i + 1 \
            or seq[i].get("state") != "reserved" or seq[i].get("job_id") != _job_id(jd):
        raise GuardViolation("job is not the single active SF2 reservation")
    live = _sha(_read_regular(reserve_marker_path(layout, sf2, i), "SF2 reserve marker"))
    if not hmac.compare_digest(live, auth["reserve_sha256"]):
        raise GuardViolation("reserve marker changed since authorization")
    adir = auth_dir(layout)
    proof = strict_loads(_read_regular(adir / f"{i:03d}.issued.json", "authorization proof"),
                         max_depth=S1.MAX_FILE_JSON_DEPTH)
    tok_sha = _sha(auth["token"].encode("utf-8"))
    if not (isinstance(proof, dict) and proof.get("schema") == PROOF_SCHEMA and proof.get("index") == i
            and proof.get("job") == jd and isinstance(proof.get("token_sha256"), str)
            and hmac.compare_digest(proof["token_sha256"], tok_sha)
            and hmac.compare_digest(str(proof.get("reserve_sha256")), live)
            and hmac.compare_digest(str(proof.get("freeze_sha256")), permit.freeze_sha256)):
        raise GuardViolation("authorization proof does not match")
    _write_excl(adir / f"{i:03d}.consumed.json",
                {"schema": CONSUMED_SCHEMA, "index": i, "job_id": _job_id(jd), "token_sha256": tok_sha},
                "authorization proof consumption")
    return layout


def _require_child_runtime() -> None:
    """Inside the child: python -I -B, salt-free environment and the dedicated locked uv venv (L-3)."""
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        raise GuardViolation("child must run under python -I -B")
    assert_env_salt_free(os.environ)
    S1.verify_tipvoxel_runtime(S1.tipvoxel_venv_dir())


def open_production_sim(auth: Mapping[str, Any]) -> Any:
    """The only TipVoxel opener. Takes the authorization message, never a layout: it checks the child runtime,
    runs ``authorize_production`` (independent SF2 checks, live reservation) and consumes the one-use proof
    before the masked copy or TipVoxel is touched. Then: same pinned masked-only setup as S1
    ``_Worker._open_tipvoxel`` (without the S1 stage lock)."""
    if isinstance(auth, S1.Layout) or not isinstance(auth, dict):
        raise GuardViolation("simulator opens only with an authorization message")
    auth = validate_auth(auth)
    if auth["mode"] != "production":
        raise GuardViolation("production authorization required")
    _require_child_runtime()
    layout = authorize_production(auth)
    tv, h5 = layout.tipvoxel_dir.resolve(), layout.masked_h5.resolve()
    if not hmac.compare_digest(sha256_file(h5), REVIEWED_ARTIFACTS["masked_h5_file_sha256"]):
        raise GuardViolation("TipVoxel may open only the reviewed NaN-masked HDF5 copy")
    simulator_cls = S1.import_tipvoxel_api(tv)
    sim = simulator_cls(str(h5), quality_factor=3000.0, z_settling_tau_s=0.015, pll_kp_hz_per_rad=8.0,
                        pll_ki_hz_per_rad_s=300.0, drift_velocity_a_per_s=REAL_DRIFT_A_PER_S)
    meta = sim.get_metadata()
    if (float(meta["resonance_frequency"]) != PUBLIC_CALIBRATION["f0_hz"]
            or float(meta["oscillation_amplitude"]) != PUBLIC_CALIBRATION["amplitude_pm"]):
        raise GuardViolation("TipVoxel metadata differs from the public calibration")
    return sim


class MockSimulator:
    """Analytic stand-in (fixture mode only). Returns S1 public fields plus the stripped upstream fields."""

    def __init__(self) -> None:
        self.n, self.t = 0, 0.0

    def _rec(self, x: float, y: float, z: float, dwell: float) -> dict[str, Any]:
        return {"measurement_index": self.n, "time_s": self.t, "dwell_s": dwell, "command_x_a": x,
                "command_y_a": y, "command_z_a": z,
                "frequency_shift_hz": float(-2.0 / (z + 2.0) - 0.8 * np.exp(-z) * (1 + 0.1 * np.cos(x))),
                "current_na": float(0.05 * np.exp(-1.2 * z) * (1 + 0.2 * np.sin(y))), "amplitude_pm": 40.0,
                "phase_error_rad": 0.0, "resonance_readout_hz": 28520.0, "dataset_filename": "mock"}

    def reset(self, x: float, y: float, z: float) -> dict[str, Any]:
        return self._rec(x, y, z, 0.0)

    def measure(self, x: float, y: float, z: float, dwell: float) -> dict[str, Any]:
        self.n += 1
        self.t += dwell
        return self._rec(x, y, z, dwell)


def _as_record(res: Any) -> Mapping[str, Any]:
    if isinstance(res, Mapping):
        return res
    from dataclasses import asdict

    return asdict(res)


class Server:
    """One real-mode episode: S1 request validation, single anchor reset, exact mesh, S1 EpisodeLedger."""

    def __init__(self, sim: Any) -> None:
        self.sim = sim
        self.episode: EpisodeLedger | None = None

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        cmd = req["cmd"]
        if cmd == "reset":
            if self.episode is not None:
                self.episode.poisoned = True
                raise GuardViolation("extra reset refused (exactly one unpaid anchor reset per episode)")
            x, y, z = check_finite_command(req["x"], req["y"], req["z"])
            assert_real_xy_allowed(x, y)
            ep = EpisodeLedger()
            ep.on_reset(x, y, z)
            self.episode = ep
            return {"ok": True, "obs": sanitize_observation(_as_record(self.sim.reset(x, y, z)))}
        if cmd == "measure_batch":
            if self.episode is None:
                raise GuardViolation("measure before reset")
            out = []
            for p in req["points"]:
                x, y, z, dwell = check_finite_command(*p)
                try:
                    assert_real_xy_allowed(x, y)
                except GuardViolation as exc:
                    self.episode.poisoned = True
                    self.episode.violations.append(str(exc))
                    raise
                self.episode.on_measure(dwell)
                out.append(sanitize_observation(_as_record(self.sim.measure(x, y, z, dwell))))
            return {"ok": True, "obs_list": out, "elapsed_time_s": float(out[-1]["time_s"]),
                    "measurement_count": len(self.episode.dwells)}
        ep = self.episode or EpisodeLedger()
        return {"ok": True, "ledger": ep.summary()}


def _write(out: Any, obj: Mapping[str, Any]) -> None:
    out.write(strict_dumps(dict(obj)) + "\n")
    out.flush()


def child_main(argv: Any = ()) -> int:
    """Child entry. Exits non-zero on any refusal; serves exactly one episode."""
    out = sys.stdout
    if list(argv):
        _write(out, {"ok": False, "error": "no child arguments accepted"})
        return 3
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        _write(out, {"ok": False, "error": "child must run under python -I -B"})
        return 3
    stdin = sys.stdin.buffer
    try:
        raw = stdin.readline(MAX_LINE_BYTES + 1)
        if len(raw) > MAX_LINE_BYTES or not raw.endswith(b"\n"):
            raise GuardViolation("authorization line bound")
        auth = validate_auth(strict_loads(raw.rstrip(b"\n")))
        del raw
        assert_env_salt_free(os.environ)
        if auth["mode"] == "production":
            try:
                sim, mode = open_production_sim(auth), "real"
            finally:
                auth.clear()
        else:
            sim, mode = MockSimulator(), "fixture_real"
    except (GuardViolation, AssertionError) as exc:
        _write(out, {"ok": False, "error": f"startup refused: {exc}"[:500]})
        return 2
    except Exception as exc:
        _write(out, {"ok": False, "error": f"startup failed: {type(exc).__name__}"})
        return 2
    _write(out, {"ok": True, "public": S1.public_info(mode)})
    server = Server(sim)
    while True:
        raw = stdin.readline(MAX_LINE_BYTES + 1)
        if not raw:
            return 0
        if len(raw) > MAX_LINE_BYTES or not raw.endswith(b"\n"):
            _write(out, {"ok": False, "error": "request line exceeds bound"})
            return 4
        try:
            req = validate_request(strict_loads(raw.rstrip(b"\n")), "real")
        except GuardViolation as exc:
            _write(out, {"ok": False, "error": f"protocol violation: {exc}"[:500]})
            return 4
        try:
            resp = server.handle(req)
        except (GuardViolation, AssertionError) as exc:
            if server.episode is not None:
                server.episode.poisoned = True
            resp = {"ok": False, "error": f"guard: {exc}"[:500]}
        except Exception as exc:
            if server.episode is not None:
                server.episode.poisoned = True
            resp = {"ok": False, "error": f"evaluator error: {type(exc).__name__}"}
        _write(out, resp)
        if req["cmd"] == "close" and resp.get("ok") is True:
            return 0
