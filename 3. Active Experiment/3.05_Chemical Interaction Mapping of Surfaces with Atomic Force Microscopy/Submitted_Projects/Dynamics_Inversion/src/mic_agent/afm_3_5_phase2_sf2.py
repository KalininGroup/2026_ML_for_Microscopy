"""SF2: standalone once-only authorization and freeze-file integrity layer for Challenge 3.5 Phase 2.

This module is separate from all evaluator, policy, scoring and statistics code. It never reads, derives,
prints or stores the Phase-2 salt, never opens a case, a seed stream, a tile or a replay, and never invokes the
S1 seal. It only answers one question before a runner touches a protected job: "is this exact job, on this
exact frozen design, under these exact Council approvals, still unconsumed?" and records the answer once.

Contract (cross-worker, frozen for C-2):

``authorize(track) -> Permit`` (canonical production checkout only) checks, failing closed on anything odd:

1. C-1: ``S1.verify_state(S1.production_layout())`` passes; the ledger file bytes hash to ``C1_LEDGER_SHA256``
   and its freeze pin equals ``C1_FREEZE_SHA256`` (both compared with ``hmac.compare_digest``); completed gates
   are exactly ``S1.STAGES[:3]``; the seal is ``sealed_by == S1.COUNCIL_SEALED_BY`` with
   ``human_adversarial is False``.
2. C-2 freeze ``REL_FREEZE`` is tracked (HEAD, index and working tree identical, via ``S1._tracked_blob``), has
   exactly the ``mic35_freeze/1`` keys, binds the C-1 digests, and every ``code``/``evidence`` file is pinned
   both at ``design_commit`` (an ancestor of HEAD) and in the current tracked HEAD/index/working tree. The
   ``code`` key set must equal ``expected_code_paths(design_commit)``.
3. Council receipts ``REL_C2`` (all tracks) and ``REL_C3`` (holdback, stress, fresh) are tracked, exact-key,
   with exactly the three Council model IDs; C-2 needs 3/3 integrity and >= 2/3 modeling, C-3 needs 3/3 on both.
   ``approved_commit`` is an ancestor of HEAD that pins the same freeze (and, for C-3, the same C-2 receipt and
   calibration lock).
4. Calibration is refused once a calibration lock or C-3 receipt exists ("later locking"). Holdback, stress and
   fresh need the C-3 calibration lock with all 10 calibration markers reserved and finished, each finish digest
   equal to its lock record.

The tracker lives under ``runs/afm_3_5_phase2/sf2/<track>/`` (git-ignored, outside the Controller folder),
keyed by track and job ordinal only (stable across freeze or code changes): ``enrollment.json``,
``reserve/NNN.json`` and ``finish/NNN.json``, each written once with an exclusive hard link (O_EXCL temp file,
no symlinks, no overwrite, no deletion of state). An enrollment can never be replaced, so a later freeze,
approval or code change cannot re-seal, reset or repeat a track. Jobs are reserved strictly in order and only
after the previous job is finished; a crash leaves a reserved, unfinished job that a later process can only
close as a consumed failure (``record_crash``, null outcome). There are no retries.

Original dev and fixture cases never use this gate.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import hmac
import os
import re
import stat as _stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from mic_agent import afm_3_5_phase2_eval as S1

# ---------------------------------------------------------------- frozen constants
C1_LEDGER_SHA256 = "af279f2a9821016fe8984105e788e6749b8c7f7c678b91aa4e682de569033ed4"
C1_FREEZE_SHA256 = "5235ae3e4de5a26790a8395a1629fab610ee2c45e75d52ef3c6eb6e672daf019"

REL_FREEZE = "bench/results/2026-12-16-afm-3-5-freeze/freeze_manifest.json"
REL_CAL_LOCK = "bench/results/2026-12-16-afm-3-5-calibration/calibration_lock.json"
REL_COUNCIL_DIR = "bench/results/2026-12-16-afm-3-5-council"
REL_C2 = REL_COUNCIL_DIR + "/c2.json"
REL_C3 = REL_COUNCIL_DIR + "/c3.json"
REL_SELF = "src/mic_agent/afm_3_5_phase2_sf2.py"
TRACKER_REL = "runs/afm_3_5_phase2/sf2"

FREEZE_SCHEMA = "mic35_freeze/1"
COUNCIL_SCHEMA = "mic35_council/1"
CAL_SCHEMA = "mic35_calibration/1"
ENROLL_SCHEMA = "mic35_sf2_enrollment/1"
RESERVE_SCHEMA = "mic35_sf2_reserve/1"
FINISH_SCHEMA = "mic35_sf2_finish/1"

COUNCIL_MODELS = ("gemini-4-neon", "gpt-6.3-astra", "claude-fable-5-2")
INTEGRITY_KEYS = ("p2", "step30", "controls", "prefix", "compute", "zero_protected")
FREEZE_KEYS = frozenset({"schema", "c1_ledger_sha256", "c1_freeze_sha256", "code", "config", "evidence", "rules",
                         "design_commit", "integrity"})
C2_KEYS = frozenset({"schema", "gate", "approved_commit", "freeze_sha256", "votes"})
C3_KEYS = C2_KEYS | {"c2_sha256", "calibration_lock_sha256"}
VOTE_KEYS = frozenset({"integrity", "modeling", "audit_sha256"})
CAL_KEYS = frozenset({"schema", "freeze_sha256", "c2_sha256", "calibration", "records", "timing"})
CAL_RECORD_KEYS = frozenset({"arm", "case_seed", "condition", "failed", "error", "timings", "result_sha256"})
CAL_ROW_KEYS = CAL_RECORD_KEYS - {"result_sha256"}
MAX_ERROR_CHARS = 300

ARMS = (
    "uniform_4x4_tik",
    "uniform_4x4_sj",
    "random_16_tik",
    "coarse_to_fine_physics",
    "adaptive_z_physics",
    "physics_gp_adaptive_z",
)
CALIBRATION_ARM = "physics_gp_adaptive_z"
RANDOM_ARM = "random_16_tik"
TRACKS = ("calibration", "holdback", "stress", "fresh")
STRESS_CONDITIONS = ("short_range_non_morse", "bulk_form_mismatch", "drift_lag")
CALIBRATION_SEEDS = tuple(range(20, 30))
HOLDBACK_SEEDS = tuple(range(30, 50))
STRESS_SEEDS = tuple(range(10, 20))
REAL_STRATEGY_SEEDS = (10000, 10001, 10002, 10003, 10004)
EXPECTED_JOB_COUNTS = {"calibration": 10, "holdback": 240, "stress": 180, "fresh": 10}

# Frozen-code discovery at design_commit: scientific S1-S7 execution modules, scripts and tests plus the
# protocol, study card, Council charter and the credentials-free C-1 amendment. New execution code must follow
# these names (src/mic_agent/afm_3_5_*.py, scripts/[run_]afm_3_5_*.py, tests/test_afm_3_5_*.py).
CODE_PATTERNS = tuple(re.compile(p) for p in (
    r"src/mic_agent/__init__\.py",
    r"src/mic_agent/afm_3_5_[a-z0-9_]+\.py",
    r"scripts/(?:run_|setup_)?afm_3_5_[a-z0-9_]+\.py",
    r"scripts/mic_3_5_preflight\.py",
    r"scripts/g_preflight\.py",
    r"src/mic_agent/g_preflight\.py",
    r"scripts/diagnose_afm_3_5_phase2\.py",
    r"tests/test_g_preflight\.py",
    r"tests/test_afm_3_5_[a-z0-9_]+\.py",
    r"tests/test_mic_3_5_preflight\.py",
    r"bench/AFM_3_5_PROTOCOL\.md",
    r"bench/study_card_3_5\.json",
    r"knowledge/strategy_3_5/COUNCIL_AUTONOMOUS_PLAN_3_5\.md",
    r"bench/results/2026-12-16-afm-3-5-iso/2026-12-16-council-c1-amendment\.md",
))
# Later S8 drawing / paper / packaging helpers never enter the frozen execution set.
CODE_EXCLUDE_WORDS = ("paper", "figure", "plot", "draw", "claim_lint", "export", "video", "deck", "slide",
                      "report", "dashboard")
# Production execution files that must exist at design_commit (C-2 refuses a freeze without any of them):
# runner, score, adaptive physics + GP, protected, real (+ isolated worker), stress, stats, SF2, the C-1 pins
# (S1 evaluator, its CLI, tests and the Council amendment), TipVoxel venv setup and the Step 3.0 diagnostics CLI.
REQUIRED_CODE = (
    "src/mic_agent/afm_3_5_phase2_runner.py",
    "src/mic_agent/afm_3_5_phase2_score.py",
    "src/mic_agent/afm_3_5_adaptive_physics.py",
    "src/mic_agent/afm_3_5_adaptive_gp.py",
    "src/mic_agent/afm_3_5_phase2_protected.py",
    "src/mic_agent/afm_3_5_phase2_real.py",
    "src/mic_agent/afm_3_5_phase2_real_worker.py",
    "src/mic_agent/afm_3_5_phase2_stress.py",
    "src/mic_agent/afm_3_5_phase2_stats.py",
    REL_SELF,
    S1.REL_BASELINE, S1.REL_MODULE, S1.REL_CLI, S1.REL_TESTS, S1.REL_COUNCIL_AMENDMENT,
    "scripts/setup_afm_3_5_tipvoxel_venv.py",
    "scripts/diagnose_afm_3_5_phase2.py",
    "src/mic_agent/g_preflight.py",
    S1.REL_PROTOCOL, S1.REL_STUDY_CARD,
)
NON_EVIDENCE = frozenset({REL_FREEZE, REL_CAL_LOCK, REL_C2, REL_C3})

MAX_MARKER_BYTES = 1 << 16
MAX_RESULT_BYTES = 1 << 14
MAX_RESULT_DEPTH = 5
MAX_RESULT_LIST = 64
FORBIDDEN_RESULT_KEYS = frozenset({"truth", "mean", "sigma", "prediction", "predictions", "pred", "u_total",
                                   "u_apex", "f_total", "seed_u64", "stream_seed"})
FORBIDDEN_RESULT_PARTS = ("salt", "secret", "truth", "password", "credential", "token", "api_key")
CRASH_ROW = {"failed": True, "outcome": None, "reason": "crash_consumed_no_retry"}

_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MARKER_NAME = re.compile(r"[0-9]{3}\.json")
_SAFE_REL = re.compile(r"[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*")
_JST = _dt.timezone(_dt.timedelta(hours=9))


class SF2Error(RuntimeError):
    """Any authorization, integrity or once-only refusal. Always fail closed."""


# ---------------------------------------------------------------- jobs
@dataclass(frozen=True)
class Job:
    track: str
    arm: str
    condition: str
    case_seed: int | None
    strategy_seed: int | None

    @property
    def job_id(self) -> str:
        return "/".join(str(v) for v in (self.track, self.arm, self.condition, self.case_seed, self.strategy_seed))

    def as_dict(self) -> dict[str, Any]:
        return {"track": self.track, "arm": self.arm, "condition": self.condition,
                "case_seed": self.case_seed, "strategy_seed": self.strategy_seed}


def _strategy(arm: str, case_seed: int) -> int | None:
    return 10000 + case_seed if arm == RANDOM_ARM else None


def jobs_for(track: str) -> tuple[Job, ...]:
    """The immutable ordered job roster of a track (grouped per arm; noisy before clean)."""
    _check_track(track)
    out: list[Job] = []
    if track == "calibration":
        out = [Job(track, CALIBRATION_ARM, "noisy", s, None) for s in CALIBRATION_SEEDS]
    elif track == "holdback":
        out = [Job(track, a, c, s, _strategy(a, s)) for a in ARMS for c in ("noisy", "clean") for s in HOLDBACK_SEEDS]
    elif track == "stress":
        out = [Job(track, a, c, s, _strategy(a, s)) for a in ARMS for c in STRESS_CONDITIONS for s in STRESS_SEEDS]
    else:
        for a in ARMS:
            seeds = REAL_STRATEGY_SEEDS if a == RANDOM_ARM else (None,)
            out += [Job(track, a, "real", None, ss) for ss in seeds]
    if len(out) != EXPECTED_JOB_COUNTS[track] or len(set(out)) != len(out):
        raise SF2Error("job roster inconsistent")  # pragma: no cover - constant roster
    return tuple(out)


def jobs_sha256(track: str) -> str:
    return S1.sha256_json([j.as_dict() for j in jobs_for(track)])


def _check_track(track: Any) -> str:
    if type(track) is not str or track not in TRACKS:
        raise SF2Error(f"track must be exactly one of {TRACKS}")
    return track


# ---------------------------------------------------------------- small helpers
def _hex64(v: Any) -> bool:
    return isinstance(v, str) and _HEX64.fullmatch(v) is not None


def _same(a: Any, b: Any) -> bool:
    return _hex64(a) and _hex64(b) and hmac.compare_digest(a, b)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _loads(raw: bytes, what: str) -> Any:
    try:
        return S1.strict_loads(raw, max_depth=S1.MAX_FILE_JSON_DEPTH)
    except Exception:
        raise SF2Error(f"{what}: malformed or non-strict JSON") from None


def _git(root: Path, *args: str) -> bytes:
    try:
        return S1._git_receipt(root, *args)
    except S1.LedgerError as exc:
        raise SF2Error(str(exc)) from None


def _tracked(root: Path, rel: str, what: str) -> bytes:
    try:
        return S1._tracked_blob(root, rel, what)
    except S1.LedgerError as exc:
        raise SF2Error(str(exc)) from None


def _commit(root: Path, c: Any, what: str) -> str:
    if not isinstance(c, str) or _HEX40.fullmatch(c) is None:
        raise SF2Error(f"{what} must be a 40-hex commit")
    try:
        kind = S1._git_receipt(root, "cat-file", "-t", c).strip()
    except S1.LedgerError:
        kind = b""
    if kind != b"commit":
        raise SF2Error(f"{what} is not a commit in this repository")
    return c


def _ancestor(root: Path, older: str, newer: str, what: str) -> None:
    try:
        S1._git_receipt(root, "merge-base", "--is-ancestor", older, newer)
    except S1.LedgerError:
        raise SF2Error(f"{what}: git ancestry refused") from None


def _blob_at(root: Path, commit: str, rel: str, what: str) -> bytes:
    ent = [e for e in _git(root, "ls-tree", "-z", "--full-tree", commit, "--", rel).split(b"\0") if e]
    if len(ent) != 1:
        raise SF2Error(f"{what} not present at {commit[:12]}")
    meta, _, path = ent[0].partition(b"\t")
    parts = meta.split(b" ")
    if path != rel.encode() or len(parts) != 3 or parts[0] != b"100644" or parts[1] != b"blob":
        raise SF2Error(f"{what} at {commit[:12]} is not a regular blob")
    return _git(root, "cat-file", "blob", parts[2].decode("ascii"))


def _safe_rel(rel: Any) -> str:
    if not (isinstance(rel, str) and _SAFE_REL.fullmatch(rel) and ".." not in rel.split("/")
            and not rel.startswith(".") and "/./" not in rel):
        raise SF2Error("pinned path must be a plain repo-relative path")
    return rel


def _excluded(rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1].lower()
    return any(w in name for w in CODE_EXCLUDE_WORDS)


def expected_code_paths(design_commit: str, repo_root: Path | None = None) -> tuple[str, ...]:
    """Frozen execution set discovered at ``design_commit`` (not HEAD), so later additive S8 files never
    change it. Fails closed if a required module is absent at that revision."""
    root = Path(S1.REPO_ROOT if repo_root is None else repo_root)
    _commit(root, design_commit, "design_commit")
    names = [n.decode("utf-8") for n in
             _git(root, "ls-tree", "-r", "-z", "--name-only", "--full-tree", design_commit).split(b"\0") if n]
    out = sorted(n for n in names if any(p.fullmatch(n) for p in CODE_PATTERNS) and not _excluded(n))
    missing = [r for r in REQUIRED_CODE if r not in out]
    if missing:
        raise SF2Error(f"design_commit lacks required frozen code: {missing}")
    return tuple(out)


# ---------------------------------------------------------------- context (production vs toy fixtures)
@dataclass(frozen=True)
class _Ctx:
    repo_root: Path
    layout: Any
    verify_state: Callable[[Any], tuple[dict, dict]]
    c1_ledger_sha256: str
    c1_freeze_sha256: str
    production: bool


def _production_ctx() -> _Ctx:
    root = Path(S1.REPO_ROOT).resolve()
    return _Ctx(root, S1.production_layout(root), S1.verify_state, C1_LEDGER_SHA256, C1_FREEZE_SHA256, True)


def _fixture_ctx(repo_root: Path, verify_state: Callable, c1_ledger_sha256: str, c1_freeze_sha256: str) -> _Ctx:
    """Tests only: a toy git checkout. It can never be the real checkout, so it can never write real markers."""
    root = Path(repo_root).resolve()
    if root == Path(S1.REPO_ROOT).resolve() or Path(S1.REPO_ROOT).resolve() in root.parents:
        raise SF2Error("fixture context may not point into the real checkout")
    return _Ctx(root, S1.production_layout(root), verify_state, c1_ledger_sha256, c1_freeze_sha256, False)


# ---------------------------------------------------------------- file primitives (no symlinks, once-only)
def _read_regular(path: Path, cap: int, what: str) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        raise SF2Error(f"{what} missing, unreadable or a symlink") from None
    with os.fdopen(fd, "rb") as fh:
        if not _stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise SF2Error(f"{what} is not a regular file")
        data = fh.read(cap + 1)
    if len(data) > cap:
        raise SF2Error(f"{what} exceeds size bound")
    return data


def _dir(root: Path, rel: str, create: bool) -> Path | None:
    """Walk ``rel`` below ``root`` one component at a time; every component must be a real directory."""
    cur = Path(os.path.realpath(root))
    for part in rel.split("/"):
        cur = cur / part
        if create:
            try:
                os.mkdir(cur, 0o755)
            except FileExistsError:
                pass
            except OSError:
                raise SF2Error(f"cannot create tracker directory {part}") from None
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            return None
        if not _stat.S_ISDIR(st.st_mode):
            raise SF2Error(f"tracker path component {part} is not a real directory (symlink refused)")
    return cur


def _write_once(final: Path, data: bytes, tmp_dir: Path) -> None:
    tmp = tmp_dir / f".{final.name}.{os.getpid()}.{os.urandom(8).hex()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), 0o444)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, final, follow_symlinks=False)
        except FileExistsError:
            raise SF2Error(f"{final.parent.name}/{final.name} already exists (once-only)") from None
    finally:
        try:
            os.unlink(tmp)  # the temp name only; recorded state is never deleted
        except OSError:
            pass
    dfd = os.open(final.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _now() -> str:
    return _dt.datetime.now(_JST).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------- C-1
def _check_c1(ctx: _Ctx, *, deep: bool = True) -> tuple[Any, dict[str, Any]]:
    """``deep`` runs the full S1.verify_state (authorize, verify_candidate). Per-job rechecks use ``deep=False``:
    the immutable ledger and C-1 freeze byte digests, gates and seal only (S1's deep check re-hashes the
    multi-GB masked HDF5, which a per-job recheck must not repeat)."""
    layout = ctx.layout
    if not getattr(layout, "canonical", False):
        raise SF2Error("only the canonical production layout is accepted")
    b0 = _read_regular(layout.ledger, S1.MAX_LINE_BYTES, "C-1 ledger")
    if not _same(_sha(b0), ctx.c1_ledger_sha256):
        raise SF2Error("C-1 ledger digest differs from the immutable C-1 pin")
    ledger = _loads(b0, "C-1 ledger")
    if not isinstance(ledger, dict) or not isinstance(ledger.get("entries"), list):
        raise SF2Error("C-1 ledger malformed")
    if deep:
        try:
            verified, _fm = ctx.verify_state(layout)
        except SF2Error:
            raise
        except Exception as exc:
            raise SF2Error(f"C-1 S1.verify_state refused: {type(exc).__name__}") from None
        b1 = _read_regular(layout.ledger, S1.MAX_LINE_BYTES, "C-1 ledger")
        if not hmac.compare_digest(b0, b1):
            raise SF2Error("C-1 ledger changed during verification")
        if S1.canonical_json_bytes(verified) != S1.canonical_json_bytes(ledger):
            raise SF2Error("C-1 verified ledger differs from the ledger bytes")
    if not (_same(ledger.get("freeze_manifest_sha256"), ctx.c1_freeze_sha256)
            and _same(_sha(_read_regular(layout.freeze, S1.MAX_LINE_BYTES, "C-1 freeze")), ctx.c1_freeze_sha256)):
        raise SF2Error("C-1 freeze digest differs from the immutable C-1 pin")
    if list(ledger.get("completed_gates", ())) != list(S1.STAGES[:3]):
        raise SF2Error("C-1 ledger completed gates are not exactly STAGES[:3]")
    try:
        seal = S1.seal_evidence_of(ledger)
    except (S1.LedgerError, KeyError, TypeError):
        raise SF2Error("C-1 seal entry malformed") from None
    if not (isinstance(seal, dict) and seal.get("sealed_by") == S1.COUNCIL_SEALED_BY
            and seal.get("human_adversarial") is False):
        raise SF2Error("C-1 seal is not the Council seal (sealed_by / human_adversarial)")
    return layout, copy.deepcopy(seal)


# ---------------------------------------------------------------- C-2 freeze
def _pin_map(root: Path, m: Any, design_commit: str, what: str) -> dict[str, str]:
    if not isinstance(m, dict) or not m:
        raise SF2Error(f"freeze {what} must be a nonempty mapping")
    for rel, digest in m.items():
        _safe_rel(rel)
        if not _hex64(digest):
            raise SF2Error(f"freeze {what} digest for {rel} malformed")
        if not _same(_sha(_blob_at(root, design_commit, rel, f"{what} {rel}")), digest):
            raise SF2Error(f"freeze {what} {rel} differs at design_commit")
        if not _same(_sha(_tracked(root, rel, f"{what} {rel}")), digest):
            raise SF2Error(f"freeze {what} {rel} changed in HEAD/index/working tree")
    return dict(m)


def validate_freeze_manifest(obj: Any) -> dict[str, Any]:
    """Shape-only checks of a ``mic35_freeze/1`` manifest (no git, no C-1). Used by manifest builders."""
    if not isinstance(obj, dict) or set(obj) != FREEZE_KEYS:
        raise SF2Error("freeze manifest keys differ from mic35_freeze/1")
    if obj["schema"] != FREEZE_SCHEMA:
        raise SF2Error("freeze schema mismatch")
    if not (_hex64(obj["c1_ledger_sha256"]) and _hex64(obj["c1_freeze_sha256"])):
        raise SF2Error("freeze C-1 digests malformed")
    for k in ("code", "evidence"):
        if not isinstance(obj[k], dict) or not obj[k] or not all(_hex64(v) for v in obj[k].values()):
            raise SF2Error(f"freeze {k} must be a nonempty path -> sha256 mapping")
        for rel in obj[k]:
            _safe_rel(rel)
    if set(obj["code"]) & set(obj["evidence"]) or set(obj["evidence"]) & NON_EVIDENCE:
        raise SF2Error("freeze evidence overlaps code or approval files")
    cfg = obj["config"]
    if not isinstance(cfg, dict) or set(cfg) != set(ARMS) or any(v is not None and not isinstance(v, dict)
                                                                   for v in cfg.values()):
        raise SF2Error("freeze config must map exactly the six arms to a dict or null")
    if not isinstance(obj["rules"], dict) or not obj["rules"]:
        raise SF2Error("freeze rules must be a nonempty mapping")
    if not isinstance(obj["design_commit"], str) or _HEX40.fullmatch(obj["design_commit"]) is None:
        raise SF2Error("freeze design_commit must be 40 hex")
    integ = obj["integrity"]
    if not isinstance(integ, dict) or set(integ) != set(INTEGRITY_KEYS) or any(integ[k] is not True
                                                                                for k in INTEGRITY_KEYS):
        raise SF2Error("freeze integrity must hold exactly the six literal-true booleans")
    return obj


def _check_freeze(ctx: _Ctx) -> tuple[dict[str, Any], str, str]:
    root = ctx.repo_root
    blob = _tracked(root, REL_FREEZE, "C-2 freeze manifest")
    fz = validate_freeze_manifest(_loads(blob, "C-2 freeze manifest"))
    if not (_same(fz["c1_ledger_sha256"], ctx.c1_ledger_sha256) and _same(fz["c1_freeze_sha256"], ctx.c1_freeze_sha256)):
        raise SF2Error("freeze does not bind the immutable C-1 ledger and freeze digests")
    dc = _commit(root, fz["design_commit"], "design_commit")
    _ancestor(root, dc, "HEAD", "design_commit is not an ancestor of HEAD")
    if set(fz["code"]) != set(expected_code_paths(dc, root)):
        raise SF2Error("freeze code set differs from expected_code_paths(design_commit)")
    _pin_map(root, fz["code"], dc, "code")
    _pin_map(root, fz["evidence"], dc, "evidence")
    return fz, _sha(blob), dc


# ---------------------------------------------------------------- Council receipts
def _check_votes(votes: Any, gate: str) -> None:
    if not isinstance(votes, dict) or set(votes) != set(COUNCIL_MODELS):
        raise SF2Error(f"{gate} votes must name exactly {COUNCIL_MODELS}")
    audits = []
    for m in COUNCIL_MODELS:
        v = votes[m]
        if not isinstance(v, dict) or set(v) != VOTE_KEYS or type(v["integrity"]) is not bool \
                or type(v["modeling"]) is not bool or not _hex64(v["audit_sha256"]):
            raise SF2Error(f"{gate} vote of {m} malformed")
        audits.append(v["audit_sha256"])
    if len(set(audits)) != len(audits):
        raise SF2Error(f"{gate} duplicate audit digests (one audit per model)")
    if not all(votes[m]["integrity"] for m in COUNCIL_MODELS):
        raise SF2Error(f"{gate} integrity is not 3/3")
    need = 2 if gate == "C-2" else 3
    if sum(votes[m]["modeling"] for m in COUNCIL_MODELS) < need:
        raise SF2Error(f"{gate} modeling below {need}/3")


def _check_receipt(ctx: _Ctx, gate: str, freeze_sha: str, after_commit: str, *, c2_sha: str | None = None,
                   lock_sha: str | None = None) -> tuple[str, str]:
    root = ctx.repo_root
    rel = REL_C2 if gate == "C-2" else REL_C3
    blob = _tracked(root, rel, f"{gate} Council receipt")
    r = _loads(blob, f"{gate} Council receipt")
    if not isinstance(r, dict) or set(r) != (C2_KEYS if gate == "C-2" else C3_KEYS):
        raise SF2Error(f"{gate} receipt keys differ from mic35_council/1")
    if r["schema"] != COUNCIL_SCHEMA or r["gate"] != gate:
        raise SF2Error(f"{gate} receipt schema or gate mismatch")
    if not _same(r["freeze_sha256"], freeze_sha):
        raise SF2Error(f"{gate} receipt approves a different freeze")
    _check_votes(r["votes"], gate)
    ac = _commit(root, r["approved_commit"], f"{gate} approved_commit")
    _ancestor(root, after_commit, ac, f"{gate} approved_commit does not descend from its predecessor")
    _ancestor(root, ac, "HEAD", f"{gate} approved_commit is not an ancestor of HEAD")
    if not _same(_sha(_blob_at(root, ac, REL_FREEZE, "freeze at approved_commit")), freeze_sha):
        raise SF2Error(f"{gate} approved_commit does not pin the same freeze")
    if gate == "C-3":
        if not (_same(r["c2_sha256"], c2_sha) and _same(r["calibration_lock_sha256"], lock_sha)):
            raise SF2Error("C-3 receipt binds a different C-2 receipt or calibration lock")
        if not (_same(_sha(_blob_at(root, ac, REL_C2, "C-2 at C-3 approved_commit")), c2_sha)
                and _same(_sha(_blob_at(root, ac, REL_CAL_LOCK, "lock at C-3 approved_commit")), lock_sha)):
            raise SF2Error("C-3 approved_commit does not pin the same C-2 receipt and calibration lock")
    return _sha(blob), ac


# ---------------------------------------------------------------- tracker state (checked, read-only)
def _enrollment(track: str, production: bool, ctx_c1: tuple[str, str], freeze_sha: str, c2_sha: str,
                c3_sha: str | None, lock_sha: str | None) -> bytes:
    return S1.canonical_json_bytes({
        "schema": ENROLL_SCHEMA, "track": track, "production": production,
        "c1_ledger_sha256": ctx_c1[0], "c1_freeze_sha256": ctx_c1[1], "freeze_sha256": freeze_sha,
        "c2_sha256": c2_sha, "c3_sha256": c3_sha, "calibration_lock_sha256": lock_sha,
        "jobs_sha256": jobs_sha256(track), "n_jobs": EXPECTED_JOB_COUNTS[track],
    })


def _scan(root: Path, track: str) -> dict[str, Any]:
    """Validate every marker of a track (chain, roster, order) without writing anything."""
    jobs = jobs_for(track)
    tdir = _dir(root, f"{TRACKER_REL}/{track}", create=False)
    state: dict[str, Any] = {"track": track, "n_jobs": len(jobs), "enrollment_bytes": None,
                             "reserve": [], "finish": {}}
    if tdir is None:
        return state
    names = set(os.listdir(tdir))
    if not names <= {"enrollment.json", "reserve", "finish", "tmp"}:
        raise SF2Error("foreign entry in the SF2 track directory")
    if "enrollment.json" not in names:
        if names - {"tmp"}:
            raise SF2Error("SF2 markers present without an enrollment")
        return state
    enroll = _read_regular(tdir / "enrollment.json", MAX_MARKER_BYTES, "enrollment")
    e = _loads(enroll, "enrollment")
    if not (isinstance(e, dict) and e.get("schema") == ENROLL_SCHEMA and e.get("track") == track
            and _same(e.get("jobs_sha256"), jobs_sha256(track))):
        raise SF2Error("enrollment malformed or bound to another roster")
    state["enrollment_bytes"] = enroll
    state["enrollment"] = e
    enroll_sha = _sha(enroll)
    rdir = _dir(root, f"{TRACKER_REL}/{track}/reserve", create=False)
    fdir = _dir(root, f"{TRACKER_REL}/{track}/finish", create=False)
    rnames = sorted(os.listdir(rdir)) if rdir else []
    fnames = sorted(os.listdir(fdir)) if fdir else []
    if any(_MARKER_NAME.fullmatch(n) is None for n in rnames + fnames):
        raise SF2Error("foreign file among SF2 markers")
    ridx = [int(n[:3]) for n in rnames]
    if ridx != list(range(len(ridx))) or len(ridx) > len(jobs):
        raise SF2Error("SF2 reservations are not a gap-free prefix of the roster")
    prev = None
    for i in ridx:
        raw = _read_regular(rdir / f"{i:03d}.json", MAX_MARKER_BYTES, f"reserve {i}")
        m = _loads(raw, f"reserve {i}")
        if not (isinstance(m, dict) and set(m) == {"schema", "track", "index", "job", "job_id", "enrollment_sha256",
                                                   "prev_reserve_sha256", "holder_sha256", "reserved_at_jst"}
                and m["schema"] == RESERVE_SCHEMA and m["track"] == track and m["index"] == i
                and m["job"] == jobs[i].as_dict() and m["job_id"] == jobs[i].job_id
                and _same(m["enrollment_sha256"], enroll_sha) and _hex64(m["holder_sha256"])
                and (m["prev_reserve_sha256"] is None if prev is None else _same(m["prev_reserve_sha256"], prev))):
            raise SF2Error(f"reserve marker {i} inconsistent (chain, roster or enrollment)")
        prev = _sha(raw)
        state["reserve"].append({"sha256": prev, "holder_sha256": m["holder_sha256"]})
    for n in fnames:
        i = int(n[:3])
        if i >= len(ridx):
            raise SF2Error(f"finish marker {i} without a reservation")
        raw = _read_regular(fdir / n, MAX_MARKER_BYTES, f"finish {i}")
        m = _loads(raw, f"finish {i}")
        if not (isinstance(m, dict) and set(m) == {"schema", "track", "index", "job_id", "reserve_sha256", "kind",
                                                   "failed", "result_sha256", "finished_at_jst"}
                and m["schema"] == FINISH_SCHEMA and m["track"] == track and m["index"] == i
                and m["job_id"] == jobs[i].job_id and _same(m["reserve_sha256"], state["reserve"][i]["sha256"])
                and m["kind"] in ("result", "crash") and type(m["failed"]) is bool
                and _hex64(m["result_sha256"])
                and (m["kind"] == "result" or (m["failed"] is True
                                               and m["result_sha256"] == S1.sha256_json(CRASH_ROW)))):
            raise SF2Error(f"finish marker {i} inconsistent")
        state["finish"][i] = {"kind": m["kind"], "failed": m["failed"], "result_sha256": m["result_sha256"]}
    open_ = [i for i in range(len(ridx)) if i not in state["finish"]]
    if len(open_) > 1 or (open_ and open_[0] != len(ridx) - 1):
        raise SF2Error("more than one unfinished reservation (sequence broken)")
    return state


def _summary(state: dict[str, Any]) -> dict[str, Any]:
    jobs = jobs_for(state["track"])
    n_res, fin = len(state["reserve"]), state["finish"]
    seq = []
    for i in range(n_res):
        f = fin.get(i)
        seq.append({"index": i, "job_id": jobs[i].job_id,
                    "state": "reserved" if f is None else ("crashed" if f["kind"] == "crash" else "finished"),
                    "failed": None if f is None else f["failed"],
                    "result_sha256": None if f is None else f["result_sha256"]})
    if state["enrollment_bytes"] is None:
        nxt = "enroll"
    elif n_res and (n_res - 1) not in fin:
        nxt = f"finish_or_record_crash:{n_res - 1}"
    elif n_res == len(jobs):
        nxt = "complete"
    else:
        nxt = f"reserve:{n_res}"
    return {"track": state["track"], "n_jobs": len(jobs), "enrolled": state["enrollment_bytes"] is not None,
            "n_reserved": n_res, "n_finished": len(fin),
            "n_failed": sum(1 for f in fin.values() if f["failed"]),
            "n_crashed": sum(1 for f in fin.values() if f["kind"] == "crash"),
            "next_action": nxt, "sequence": seq}


def _progress_at(root: Path, track: str) -> dict[str, Any]:
    _check_track(track)
    return _summary(_scan(Path(root), track))


def progress(track: str) -> dict[str, Any]:
    """Checked read-only progress of the production tracker (no authorization needed, nothing written)."""
    return _progress_at(Path(S1.REPO_ROOT).resolve(), track)


def calibration_finish_digests(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Per calibration job: case_seed, kind ('result'/'crash'), failed and the finish result_sha256 that the
    lock record must carry (read-only; refuses an incomplete roster)."""
    st = _scan(Path(S1.REPO_ROOT if repo_root is None else repo_root).resolve(), "calibration")
    s = _summary(st)
    if s["next_action"] != "complete":
        raise SF2Error("calibration roster incomplete (every job must be reserved and finished)")
    return [{"case_seed": j.case_seed, "kind": st["finish"][i]["kind"], "failed": st["finish"][i]["failed"],
             "result_sha256": st["finish"][i]["result_sha256"]} for i, j in enumerate(jobs_for("calibration"))]


# ---------------------------------------------------------------- C-3 calibration lock
# stats.calibrate() output contract (afm_3_5_phase2_stats.py, blob 1ba622ef). Constants are restated here so SF2
# stays standalone; tests assert equality with the stats module.
CAL_N_POINTS = 961 * 101
CAL_N_PAIRS = len(CALIBRATION_SEEDS) * CAL_N_POINTS  # 970,610
CAL_RANK_INDEX = 873548  # nearest-rank P90: ceil(0.9 * 970,610) - 1
CAL_OBJ_KEYS = frozenset({"target_field", "n_pairs", "nearest_rank_index_0based", "c", "c_is_infinite",
                          "calibrated", "ci_status", "failed_seeds", "loso_c", "loso_c_any_infinite", "per_seed"})
CAL_PER_SEED_KEYS = frozenset({"fit_failed", "at_locked_c", "at_c_1"})
COVERAGE_KEYS = frozenset({"n_points", "c", "interval_defined", "invalid_fraction", "coverage", "mean_width_ev",
                           "z_bands", "gauge_plane_z29"})
Z_BAND_NAMES = ("z_le_3", "z_3_to_8", "z_gt_8")
CAL_MAX_LIST = len(CALIBRATION_SEEDS)
_CAL_FORBIDDEN_PARTS = ("rmse", "nrmse", "truth", "pred", "salt", "secret", "residual", "error_ev", "abs_err")
_CAL_FORBIDDEN_KEYS = frozenset({"mean", "sigma", "u_total", "u_apex", "ratios", "r", "values", "array"})


def _num(v: Any) -> bool:
    return type(v) in (int, float)


def _frac(v: Any) -> bool:
    return _num(v) and 0.0 <= v <= 1.0


def _c_value(v: Any) -> bool:
    """A JSON-encoded c: finite >= 1, or None for +inf."""
    return v is None or (_num(v) and v >= 1.0)


def _no_hidden_payload(o: Any, where: str, depth: int = 1) -> None:
    """No NRMSE / error magnitudes / truth / predictions / secrets anywhere, and no arrays (lists <= 10)."""
    if depth > S1.MAX_FILE_JSON_DEPTH:
        raise SF2Error(f"{where}: nesting too deep")
    if isinstance(o, dict):
        for k, v in o.items():
            kl = str(k).lower()
            if kl in _CAL_FORBIDDEN_KEYS or any(p in kl for p in _CAL_FORBIDDEN_PARTS):
                raise SF2Error(f"{where}: key {k!r} refused (no NRMSE, error magnitudes, truth or predictions)")
            _no_hidden_payload(v, where, depth + 1)
    elif isinstance(o, list):
        if len(o) > CAL_MAX_LIST:
            raise SF2Error(f"{where}: list longer than {CAL_MAX_LIST} refused (no hidden arrays)")
        for v in o:
            _no_hidden_payload(v, where, depth + 1)
    elif not (o is None or type(o) in (bool, int, float, str)):
        raise SF2Error(f"{where}: non-JSON value")


def _check_coverage(cov: Any, *, c_expected: Any, defined: bool, where: str) -> None:
    if not isinstance(cov, dict) or set(cov) != COVERAGE_KEYS:
        raise SF2Error(f"{where}: coverage summary keys differ from stats.coverage_summary")
    if type(cov["n_points"]) is not int or cov["n_points"] != CAL_N_POINTS:
        raise SF2Error(f"{where}: n_points must be {CAL_N_POINTS}")
    if cov["c"] != c_expected or type(cov["c"]) is bool:
        raise SF2Error(f"{where}: c differs from the locked c")
    if cov["interval_defined"] is not defined:
        raise SF2Error(f"{where}: interval_defined inconsistent with fit_failed / c")
    if not _frac(cov["invalid_fraction"]):
        raise SF2Error(f"{where}: invalid_fraction malformed")
    if defined:
        if not _frac(cov["coverage"]) or not (cov["mean_width_ev"] is None or (_num(cov["mean_width_ev"])
                                                                              and cov["mean_width_ev"] >= 0)):
            raise SF2Error(f"{where}: defined interval needs coverage in [0, 1] and a width")
    elif cov["coverage"] is not None or cov["mean_width_ev"] is not None:
        raise SF2Error(f"{where}: undefined interval must report null coverage and width")
    zb = cov["z_bands"]
    if not isinstance(zb, dict) or set(zb) != set(Z_BAND_NAMES):
        raise SF2Error(f"{where}: z_bands keys differ")
    for b in Z_BAND_NAMES:
        e = zb[b]
        if not (isinstance(e, dict) and set(e) == {"coverage", "invalid_fraction"} and _frac(e["invalid_fraction"])
                and ((_frac(e["coverage"])) if defined else e["coverage"] is None)):
            raise SF2Error(f"{where}: z_band {b} malformed")
    g = cov["gauge_plane_z29"]
    if not (isinstance(g, dict) and set(g) == {"n", "invalid_fraction", "coverage"} and type(g["n"]) is int
            and g["n"] == 961 and _frac(g["invalid_fraction"])
            and ((_frac(g["coverage"])) if defined else g["coverage"] is None)):
        raise SF2Error(f"{where}: gauge_plane_z29 malformed")


def validate_calibration_object(c: Any, records: list[dict[str, Any]]) -> dict[str, Any]:
    """The physics_gp_adaptive_z entry must be exactly a stats.calibrate() output, consistent with the 10 ordered
    records: failed_seeds == seeds whose record failed; any failed seed forces c = +inf (None), uncalibrated."""
    if not isinstance(c, dict) or set(c) != CAL_OBJ_KEYS:
        raise SF2Error("calibration object keys differ from stats.calibrate output")
    _no_hidden_payload(c, "calibration")
    if c["target_field"] != "U_total":
        raise SF2Error("calibration target_field must be U_total")
    if type(c["n_pairs"]) is not int or c["n_pairs"] != CAL_N_PAIRS \
            or type(c["nearest_rank_index_0based"]) is not int or c["nearest_rank_index_0based"] != CAL_RANK_INDEX:
        raise SF2Error("calibration n_pairs / nearest_rank_index_0based differ from the registered values")
    failed = c["failed_seeds"]
    rec_failed = [r["case_seed"] for r in records if r["failed"]]
    if not (isinstance(failed, list) and all(type(x) is int for x in failed) and failed == rec_failed):
        raise SF2Error("calibration failed_seeds differ from the failed records (ordered)")
    if type(c["c_is_infinite"]) is not bool or type(c["calibrated"]) is not bool or not _c_value(c["c"]) \
            or type(c["c"]) is bool:
        raise SF2Error("calibration c / c_is_infinite / calibrated malformed")
    inf = c["c"] is None
    if c["c_is_infinite"] is not inf or c["calibrated"] is inf \
            or c["ci_status"] != ("FAIL/uncalibrated" if inf else "calibrated"):
        raise SF2Error("calibration c / c_is_infinite / calibrated / ci_status inconsistent")
    if failed and not inf:
        raise SF2Error("a failed calibration seed forces c = +inf (fail closed); finite c refused")
    keys = [str(s) for s in CALIBRATION_SEEDS]
    loso = c["loso_c"]
    if not isinstance(loso, dict) or list(loso) != keys or not all(_c_value(v) and type(v) is not bool
                                                                   for v in loso.values()):
        raise SF2Error("calibration loso_c must map exactly '20'..'29' (in order) to c values")
    for sd in CALIBRATION_SEEDS:
        if set(failed) - {sd} and loso[str(sd)] is not None:
            raise SF2Error(f"loso_c[{sd}] must be infinite while another seed failed")
    if c["loso_c_any_infinite"] is not any(v is None for v in loso.values()):
        raise SF2Error("loso_c_any_infinite inconsistent")
    ps = c["per_seed"]
    if not isinstance(ps, dict) or list(ps) != keys:
        raise SF2Error("calibration per_seed must be keyed by exactly '20'..'29' (in order)")
    for sd in CALIBRATION_SEEDS:
        e = ps[str(sd)]
        if not isinstance(e, dict) or set(e) != CAL_PER_SEED_KEYS or type(e["fit_failed"]) is not bool:
            raise SF2Error(f"per_seed[{sd}] malformed")
        if e["fit_failed"] is not (sd in failed):
            raise SF2Error(f"per_seed[{sd}].fit_failed differs from failed_seeds")
        _check_coverage(e["at_locked_c"], c_expected=c["c"], defined=not e["fit_failed"] and not inf,
                        where=f"per_seed[{sd}].at_locked_c")
        _check_coverage(e["at_c_1"], c_expected=1.0, defined=not e["fit_failed"], where=f"per_seed[{sd}].at_c_1")
    return c


def validate_calibration_lock(obj: Any, freeze_sha: str, c2_sha: str) -> dict[str, Any]:
    if not isinstance(obj, dict) or set(obj) != CAL_KEYS or obj["schema"] != CAL_SCHEMA:
        raise SF2Error("calibration lock keys or schema differ from mic35_calibration/1")
    if not (_same(obj["freeze_sha256"], freeze_sha) and _same(obj["c2_sha256"], c2_sha)):
        raise SF2Error("calibration lock binds a different freeze or C-2 receipt")
    _no_hidden_payload({k: obj[k] for k in ("calibration", "records", "timing")}, "calibration lock")
    rec = obj["records"]
    if not isinstance(rec, list) or len(rec) != len(CALIBRATION_SEEDS):
        raise SF2Error("calibration lock needs exactly 10 status records")
    for r, sd in zip(rec, CALIBRATION_SEEDS):
        if not (isinstance(r, dict) and set(r) == CAL_RECORD_KEYS and r["arm"] == CALIBRATION_ARM
                and r["condition"] == "noisy" and type(r["case_seed"]) is int and r["case_seed"] == sd
                and type(r["failed"]) is bool and _hex64(r["result_sha256"])
                and (r["timings"] is None or isinstance(r["timings"], dict))
                and (r["error"] is None or (isinstance(r["error"], str) and r["error"].isprintable()
                                            and len(r["error"]) <= MAX_ERROR_CHARS))):
            raise SF2Error("calibration record malformed or out of order")
    if not isinstance(obj["timing"], dict):
        raise SF2Error("calibration timing must be a mapping")
    cal = obj["calibration"]
    if not isinstance(cal, dict) or set(cal) != {CALIBRATION_ARM}:
        raise SF2Error("calibration lock must hold exactly the physics_gp_adaptive_z calibration")
    validate_calibration_object(cal[CALIBRATION_ARM], rec)
    return obj


def _check_lock(ctx: _Ctx, freeze_sha: str, c2_sha: str) -> tuple[dict[str, Any], str]:
    root = ctx.repo_root
    blob = _tracked(root, REL_CAL_LOCK, "C-3 calibration lock")
    lock = validate_calibration_lock(_loads(blob, "calibration lock"), freeze_sha, c2_sha)
    st = _scan(root, "calibration")
    want = _enrollment("calibration", ctx.production, (ctx.c1_ledger_sha256, ctx.c1_freeze_sha256),
                       freeze_sha, c2_sha, None, None)
    if st["enrollment_bytes"] is None or not hmac.compare_digest(st["enrollment_bytes"], want):
        raise SF2Error("original calibration enrollment missing or bound to another freeze/C-2")
    if _summary(st)["next_action"] != "complete":
        raise SF2Error("calibration markers incomplete (C-3 needs every original calibration marker)")
    for i, r in enumerate(lock["records"]):
        f = st["finish"][i]
        row = {k: r[k] for k in CAL_ROW_KEYS}
        if f["kind"] == "crash":
            ok = r["failed"] is True and r["error"] == CRASH_ROW["reason"]
        else:  # the record minus result_sha256 is exactly the row the runner passed to finish()
            ok = r["failed"] is f["failed"] and _same(S1.sha256_json(row), f["result_sha256"])
        if not (ok and _same(r["result_sha256"], f["result_sha256"])):
            raise SF2Error(f"calibration record {i} differs from its SF2 finish marker")
    return lock, _sha(blob)


# ---------------------------------------------------------------- authorization
@dataclass(frozen=True)
class _Auth:
    track: str
    layout: Any
    seal: dict
    freeze: dict
    freeze_sha256: str
    c2_sha256: str
    c3_sha256: str | None
    calibration_lock: dict | None
    enrollment: bytes


def _locked_after_calibration(root: Path) -> bool:
    for rel in (REL_CAL_LOCK, REL_C3):
        if os.path.lexists(root / rel):
            return True
        if _git(root, "ls-files", "-z", "--", rel).strip(b"\0") or \
                _git(root, "ls-tree", "-z", "--full-tree", "--name-only", "HEAD", "--", rel).strip(b"\0"):
            return True
    return False


def _check_all(ctx: _Ctx, track: str, *, deep_c1: bool = True) -> _Auth:
    _check_track(track)
    layout, seal = _check_c1(ctx, deep=deep_c1)
    fz, freeze_sha, dc = _check_freeze(ctx)
    c2_sha, c2_commit = _check_receipt(ctx, "C-2", freeze_sha, dc)
    if track == "calibration":
        if _locked_after_calibration(ctx.repo_root):
            raise SF2Error("calibration is locked (calibration lock or C-3 receipt exists); no reopening")
        c3_sha, lock = None, None
        lock_sha = None
    else:
        lock, lock_sha = _check_lock(ctx, freeze_sha, c2_sha)
        c3_sha, _ = _check_receipt(ctx, "C-3", freeze_sha, c2_commit, c2_sha=c2_sha, lock_sha=lock_sha)
    enroll = _enrollment(track, ctx.production, (ctx.c1_ledger_sha256, ctx.c1_freeze_sha256),
                         freeze_sha, c2_sha, c3_sha, lock_sha)
    st = _scan(ctx.repo_root, track)
    if st["enrollment_bytes"] is not None and not hmac.compare_digest(st["enrollment_bytes"], enroll):
        raise SF2Error("track already enrolled under a different freeze/approval/C-1 binding; no re-enrollment")
    return _Auth(track, layout, seal, fz, freeze_sha, c2_sha, c3_sha, lock, enroll)


def verify_candidate(gate: str) -> dict[str, Any]:
    """Read-only pre-approval check on the production checkout (writes nothing, opens nothing)."""
    return _verify_candidate_in(_production_ctx(), gate)


def _verify_candidate_in(ctx: _Ctx, gate: str) -> dict[str, Any]:
    if gate not in ("C-2", "C-3"):
        raise SF2Error("gate must be 'C-2' or 'C-3'")
    _check_c1(ctx)
    fz, freeze_sha, dc = _check_freeze(ctx)
    out: dict[str, Any] = {"gate": gate, "freeze_sha256": freeze_sha, "design_commit": dc,
                           "n_code": len(fz["code"]), "n_evidence": len(fz["evidence"])}
    if gate == "C-3":
        c2_sha, _ = _check_receipt(ctx, "C-2", freeze_sha, dc)
        _, lock_sha = _check_lock(ctx, freeze_sha, c2_sha)
        out.update(c2_sha256=c2_sha, calibration_lock_sha256=lock_sha)
    return out


def authorize(track: str) -> "Permit":
    """Canonical production authorization (see module docstring). No alternative roots."""
    return _authorize_in(_production_ctx(), track)


def _authorize_in(ctx: _Ctx, track: str) -> "Permit":
    return Permit(ctx, _check_all(ctx, track))


def _validate_result(job: Job, result: Any) -> bytes:
    if not isinstance(result, dict) or type(result.get("failed")) is not bool:
        raise SF2Error("result must be a JSON object with a literal boolean 'failed'")

    def walk(o: Any, depth: int) -> None:
        if depth > MAX_RESULT_DEPTH:
            raise SF2Error("result nesting too deep")
        if isinstance(o, dict):
            for k, v in o.items():
                if not isinstance(k, str):
                    raise SF2Error("result keys must be strings")
                kl = k.lower()
                if kl in FORBIDDEN_RESULT_KEYS or any(p in kl for p in FORBIDDEN_RESULT_PARTS):
                    raise SF2Error(f"result key {k!r} refused (no predictions, truth or secrets)")
                walk(v, depth + 1)
        elif isinstance(o, list):
            if len(o) > MAX_RESULT_LIST:
                raise SF2Error("result list too long (no arrays or predictions)")
            for v in o:
                walk(v, depth + 1)
        elif not (o is None or type(o) in (bool, int, float, str)):
            raise SF2Error("result holds a non-JSON value")

    walk(result, 1)
    for k, v in job.as_dict().items():
        if k in result and result[k] != v:
            raise SF2Error(f"result field {k} differs from the job")
    try:
        raw = S1.canonical_json_bytes(result)
    except (TypeError, ValueError):
        raise SF2Error("result is not strict JSON (non-finite number?)") from None
    if len(raw) > MAX_RESULT_BYTES or S1.canonical_json_bytes(_loads(raw, "result")) != raw:
        raise SF2Error("result too large or not round-trip strict JSON")
    return raw


class Permit:
    """Authorization for one track. Read-only attributes; reserve/finish are the only writers."""

    __slots__ = ("_ctx", "_auth", "_jobs", "_holder", "_mine")

    def __init__(self, ctx: _Ctx, auth: _Auth) -> None:
        self._ctx, self._auth = ctx, auth
        self._jobs = jobs_for(auth.track)
        self._holder = os.urandom(16).hex()  # per-process holder nonce (not a salt, never persisted raw)
        self._mine: dict[int, str] = {}

    track = property(lambda self: self._auth.track)
    layout = property(lambda self: self._auth.layout)
    seal = property(lambda self: copy.deepcopy(self._auth.seal))
    freeze = property(lambda self: copy.deepcopy(self._auth.freeze))
    freeze_sha256 = property(lambda self: self._auth.freeze_sha256)
    c2_sha256 = property(lambda self: self._auth.c2_sha256)
    c3_sha256 = property(lambda self: self._auth.c3_sha256)
    calibration_lock = property(lambda self: copy.deepcopy(self._auth.calibration_lock))
    jobs = property(lambda self: self._jobs)
    production = property(lambda self: self._ctx.production)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in Permit.__slots__ and not hasattr(self, name):
            object.__setattr__(self, name, value)
        else:
            raise AttributeError("Permit is read-only")

    def _tdirs(self) -> tuple[Path, Path, Path, Path]:
        root, t = self._ctx.repo_root, self.track
        return (_dir(root, f"{TRACKER_REL}/{t}", True), _dir(root, f"{TRACKER_REL}/{t}/reserve", True),
                _dir(root, f"{TRACKER_REL}/{t}/finish", True), _dir(root, f"{TRACKER_REL}/{t}/tmp", True))

    def _recheck(self) -> dict[str, Any]:
        """Re-run the authorization checks (C-1 digests, freeze, code pins, receipts, lock, markers); any drift
        since authorize() refuses."""
        now = _check_all(self._ctx, self.track, deep_c1=False)
        if not hmac.compare_digest(now.enrollment, self._auth.enrollment):
            raise SF2Error("authorization drifted since this permit was issued")
        return _scan(self._ctx.repo_root, self.track)

    def _index(self, job: Any) -> int:
        if type(job) is not Job or job not in self._jobs:
            raise SF2Error("job is not on this permit's frozen roster")
        return self._jobs.index(job)

    def enroll(self) -> dict[str, Any]:
        """Explicit enrollment (required before any reservation). Idempotent only when byte-identical."""
        st = self._recheck()
        if st["enrollment_bytes"] is None:
            tdir, _, _, tmp = self._tdirs()
            _write_once(tdir / "enrollment.json", self._auth.enrollment, tmp)
        return self.progress()

    def reserve(self, job: Job) -> dict[str, Any]:
        """Consume ``job`` before any job access or RNG derivation. Once ever; strictly in roster order."""
        i = self._index(job)
        st = self._recheck()
        if st["enrollment_bytes"] is None:
            raise SF2Error("track not enrolled; call enroll() first")
        n = len(st["reserve"])
        if i < n:
            raise SF2Error(f"job {i} already consumed (no retries)")
        if n and (n - 1) not in st["finish"]:
            raise SF2Error(f"job {n - 1} is reserved but unfinished; finish or record_crash it first")
        if i != n:
            raise SF2Error(f"out of order: next permitted reservation is job {n}")
        _, rdir, _, tmp = self._tdirs()
        marker = {"schema": RESERVE_SCHEMA, "track": self.track, "index": i, "job": job.as_dict(),
                  "job_id": job.job_id, "enrollment_sha256": _sha(self._auth.enrollment),
                  "prev_reserve_sha256": st["reserve"][-1]["sha256"] if n else None,
                  "holder_sha256": _sha(self._holder.encode()), "reserved_at_jst": _now()}
        raw = S1.canonical_json_bytes(marker)
        _write_once(rdir / f"{i:03d}.json", raw, tmp)
        self._mine[i] = _sha(raw)
        return self.progress()

    def require_reserved(self, job: Job) -> int:
        """Call immediately before opening any protected input (e.g. masked TipVoxel, clean fresh tiles):
        the job must be reserved by this permit in this process, its live marker byte-identical to the one
        written, and not yet finished. Returns the job index."""
        i = self._index(job)
        st = _scan(self._ctx.repo_root, self.track)
        if not (st["enrollment_bytes"] is not None
                and hmac.compare_digest(st["enrollment_bytes"], self._auth.enrollment)):
            raise SF2Error("enrollment missing or changed")
        if i not in self._mine or i >= len(st["reserve"]) or not _same(st["reserve"][i]["sha256"], self._mine[i]) \
                or not _same(st["reserve"][i]["holder_sha256"], _sha(self._holder.encode())):
            raise SF2Error("job not reserved by this permit (or its marker changed)")
        if i in st["finish"]:
            raise SF2Error("job already finished; no further access")
        return i

    def _close(self, i: int, kind: str, failed: bool, digest: str, st: dict[str, Any]) -> dict[str, Any]:
        if i >= len(st["reserve"]):
            raise SF2Error(f"job {i} was never reserved")
        if i in st["finish"]:
            raise SF2Error(f"job {i} already finished (digests are append-only)")
        _, _, fdir, tmp = self._tdirs()
        marker = {"schema": FINISH_SCHEMA, "track": self.track, "index": i, "job_id": self._jobs[i].job_id,
                  "reserve_sha256": st["reserve"][i]["sha256"], "kind": kind, "failed": failed,
                  "result_sha256": digest, "finished_at_jst": _now()}
        _write_once(fdir / f"{i:03d}.json", S1.canonical_json_bytes(marker), tmp)
        return self.progress()

    def finish(self, job: Job, result: Mapping[str, Any]) -> dict[str, Any]:
        """Record the SHA-256 of the strict JSON result row once. Only the permit that reserved the job."""
        i = self._index(job)
        raw = _validate_result(job, result)
        st = _scan(self._ctx.repo_root, self.track)
        if i not in self._mine or i >= len(st["reserve"]) or not _same(st["reserve"][i]["sha256"], self._mine[i]) \
                or not _same(st["reserve"][i]["holder_sha256"], _sha(self._holder.encode())):
            raise SF2Error("finish refused: this permit did not reserve the job (a restart may only record_crash)")
        return self._close(i, "result", result["failed"], _sha(raw), st)

    def record_crash(self, job: Job) -> dict[str, Any]:
        """Close a reserved, unfinished job as a consumed failure with a null outcome. Never a retry."""
        i = self._index(job)
        return self._close(i, "crash", True, S1.sha256_json(CRASH_ROW), _scan(self._ctx.repo_root, self.track))

    def progress(self) -> dict[str, Any]:
        return _progress_at(self._ctx.repo_root, self.track)


def result_sha256(result: Mapping[str, Any], job: Job) -> str:
    """The digest ``finish`` records for ``result`` (for runners that must report it alongside their rows)."""
    return _sha(_validate_result(job, result))


__all__ = [
    "SF2Error", "Job", "Permit", "TRACKS", "ARMS", "jobs_for", "jobs_sha256", "authorize", "verify_candidate",
    "progress", "calibration_finish_digests", "expected_code_paths", "validate_freeze_manifest",
    "validate_calibration_lock", "validate_calibration_object", "result_sha256", "C1_LEDGER_SHA256", "C1_FREEZE_SHA256", "REL_FREEZE",
    "REL_CAL_LOCK", "REL_C2", "REL_C3", "TRACKER_REL", "CRASH_ROW",
]
