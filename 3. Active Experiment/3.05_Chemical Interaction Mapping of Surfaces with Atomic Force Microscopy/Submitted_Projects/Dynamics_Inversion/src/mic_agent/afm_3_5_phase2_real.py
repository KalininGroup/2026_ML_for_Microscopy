# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 trusted real-replay helpers (``phase2_fresh_tiles``) and post-close gauges.

Everything here is evaluator-side or post-close. Nothing here is a policy, and nothing selects an arm.

* ``open_masked_sim(permit, job)`` returns a ``MaskedSim`` proxy over its own isolated child started by
  ``afm_3_5_phase2_real_worker.spawn_production`` (S1 keeps ``real_sampling`` stage-locked, so the S1 real
  client is not used): the dedicated TipVoxel uv venv, ``python -I -B -X pycache_prefix=<empty>``, the
  minimal evaluator environment, no argv beyond the src directory, a one-use authorization on the private
  stdin pipe backed by a persistent ``O_EXCL`` proof that the child consumes only after its own
  ``sf2.authorize("fresh")`` and live-reservation checks, the pinned checkout, the reviewed NaN-masked HDF5
  and the same nominal calibration as S1 ``_Worker._open_tipvoxel`` (Q=3000, tau_z=0.015 s, PLL 8/300,
  drift 0). The proxy exposes only ``reset``, ``measure`` and ``close``. It enforces one anchor reset,
  exactly 256 paid 0.05 s steps and exact 43x43 mesh nodes (min L-inf >= 17.9/84 - 1e-12 A to all 32 tile
  centers) before anything is sent to the child, and ``close`` raises unless the episode is complete.
  The simulator never receives a path, a tile list or any clean value.
* ``score_fresh(permit, job, fields)`` is the clean scorer. It runs in the privileged parent (project
  venv), never in the simulator child, and only after this process closed a complete episode for the
  same job. It checks the full mesh and every paid command again, then reads exactly the 64
  ``phase2_fresh_tiles`` pixels (2x2 per tile, 16 tiles) x 290 planes (``Z = arange(1, 291) / 10``)
  of both native channels (``FrequencyShift`` in Hz, ``Current`` in nA) from the pinned source HDF5
  ``[y, x, z]``, which only ``score_fresh`` opens (``score_fields`` and ``read_fresh_truth`` take a truth
  source object, never a path). It returns scalars only.
* ``postclose_prediction(obs, recon)`` is a pure export run in the scrubbed policy subprocess after
  close. It predicts the 64 x 290 fields at the public nominal geometry (``S1.fixture_mask`` axes) and
  builds the ``gauge_report``: sensitivity-only scalars from public measurements at sampled columns,
  never at fresh query locations, never used for selection.

Every real entry point requires the exact SF2 ``Permit`` and ``Job`` types (imported lazily: the SF2
module is developed in parallel), ``permit.production is True``, the ``fresh`` track, ``condition == "real"``, C-1 seal evidence,
C-3 calibration-lock evidence, the canonical S1 production layout, ``permit.require_reserved(job)``,
a parent started with ``python -I -B`` outside the TipVoxel venv, no salt-like variable in the parent
environment, and per-process plus persistent ``O_EXCL`` once-only records per job (the issued/consumed
authorization proof for the simulator, a marker for the score). This
module never reads ``MIC_3_5_SALT`` and accepts no path override on any real entry point.
"""

from __future__ import annotations

import hmac
import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mic_agent.afm_3_5_baseline import (
    EV_PER_A_TO_N,
    N_TO_NN,
    DeconvolvedColumn,
    ProbeDynamicsParams,
    ProbeMeasurement,
    blend_akima_powerlaw,
    deconvolve_sequence_dynamics,
    fit_pooled_bulk_vdw,
    invert_sader_jarvis,
    invert_tikhonov_matrix,
)
from mic_agent import afm_3_5_phase2_eval as _s1
from mic_agent import afm_3_5_phase2_real_worker as _rw
from mic_agent.afm_3_5_phase2_eval import (
    ANCHOR_XYZ,
    COPC_H5_BYTES,
    COPC_H5_SHA256,
    DWELL_TOL_S,
    MIN_LINF_A,
    PAID_STEPS,
    PHASE1_TILE_INDICES,
    PHASE2_TILE_INDICES,
    PUBLIC_CALIBRATION,
    PUBLIC_OBS_FIELDS,
    STEP_DWELL_S,
    WITHHELD_HALF_WIDTH_A,
    GuardViolation,
    Layout,
    assert_env_salt_free,
    assert_real_xy_allowed,
    check_finite_command,
    sha256_file,
    sha256_json,
    strict_dumps,
    strict_loads,
    tile_centers,
    validate_observation,
    verify_full_mesh,
    withheld_pixel_mask,
)
from mic_agent.afm_3_5_phase2_score import as_measurements, check_obs_ledger, obs_cmd_array

# ---------------------------------------------------------------------------
# Frozen constants
# ---------------------------------------------------------------------------

SF2_MODULE = "mic_agent.afm_3_5_phase2_sf2"
FRESH_TRACK = "fresh"
REAL_CONDITION = "real"
ARMS = ("uniform_4x4_tik", "uniform_4x4_sj", "random_16_tik", "coarse_to_fine_physics",
        "adaptive_z_physics", "physics_gp_adaptive_z")
RANDOM_ARM = "random_16_tik"
REAL_RANDOM_STRATEGY_SEEDS = (10000, 10001, 10002, 10003, 10004)

Z_FRESH_A = np.arange(1, 291, dtype=np.float64) / 10.0  # 0.1 .. 29.0 A, 290 planes
N_NEAR = 30  # first 30 planes: 0.1 .. 3.0 A
N_FRESH_PIXELS = 64
FIELD_SHAPE = (N_FRESH_PIXELS, len(Z_FRESH_A))
OBS_CMD_SHAPE = (PAID_STEPS + 1, 6)
FIELD_KEYS = ("df_hz", "current_na", "obs_cmd")
Z_MATCH_TOL_A = 1e-6
XY_MATCH_TOL_A = 1e-6
H5_CHANNELS = {"df_hz": "FrequencyShift", "current_na": "Current"}

REL_FREEZE = "bench/results/2026-12-16-afm-3-5-freeze/freeze_manifest.json"
REL_CAL_LOCK = "bench/results/2026-12-16-afm-3-5-calibration/calibration_lock.json"
CAL_LOCK_SCHEMA = "mic35_calibration/1"
ONCE_DIR_NAME = "phase2_real_once"
ONCE_SCHEMA = "mic35_real_once/1"
STAGES = ("sim", "score")

GAUGE_SCHEMA = "mic35_real_gauges/1"
GAUGE_Z_FAR_A = 29.0
BULK_Z_FIT_MIN_A = 8.0
BULK_MIN_SETTLED = 2
MIN_COLUMN_Z = 4
MIN_COLUMN_ZMAX_A = 9.0  # the far blend reaches full weight at 9 A, so no makima extrapolation above data
N_BARE_SITES = 4
TIK_LAM = 1e-2
SR_BLEND = (4.5, 9.0)  # reconstruct_3d_potentials short-range taper with default 3/9 blend
SD_A = PUBLIC_CALIBRATION["amplitude_pm"] / 100.0  # D = z_c - A, A = 0.40 A

RESULT_KEYS = ("arm", "strategy_seed", "df_rmse_full_hz", "df_rmse_near_hz", "current_rmse_full_na",
               "current_rmse_near_na", "guard_hits", "failed", "reason")
REAL_ROW_KEYS = ("arm", "strategy_seed", "df_rmse_full_hz", "df_rmse_near_hz", "guard_hits", "failed")

# Per-process state: (stage, job key) already started, and completed episodes' obs_cmd traces.
_STARTED: set[tuple[str, tuple]] = set()
_EPISODES: dict[tuple, np.ndarray] = {}


# ---------------------------------------------------------------------------
# Public geometry (no data)
# ---------------------------------------------------------------------------

def fresh_pixels(x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    """(64, 2) [iy, ix] of phase2_fresh_tiles: tiles in tile_centers order, 2x2 pixels (iy, ix) ascending."""
    x = np.asarray(x_axis, dtype=np.float64)
    y = np.asarray(y_axis, dtype=np.float64)
    mask = withheld_pixel_mask(x, y, PHASE2_TILE_INDICES)
    if int(mask.sum()) != N_FRESH_PIXELS or np.any(mask & withheld_pixel_mask(x, y, PHASE1_TILE_INDICES)):
        raise GuardViolation("fresh tile geometry must give 64 pixels disjoint from phase1_dev_tiles")
    tol = WITHHELD_HALF_WIDTH_A + 1e-9
    out: list[tuple[int, int]] = []
    for cx, cy in tile_centers(PHASE2_TILE_INDICES):
        iys = np.nonzero(np.abs(y - cy) <= tol)[0]
        ixs = np.nonzero(np.abs(x - cx) <= tol)[0]
        if len(iys) != 2 or len(ixs) != 2:
            raise GuardViolation("each fresh tile must be exactly 2x2 pixels")
        out.extend((int(iy), int(ix)) for iy in iys for ix in ixs)
    pix = np.array(out, dtype=np.int64)
    check = np.zeros_like(mask)
    check[pix[:, 0], pix[:, 1]] = True
    if len({tuple(p) for p in out}) != N_FRESH_PIXELS or not np.array_equal(check, mask):
        raise GuardViolation("fresh pixel list differs from the fresh mask")
    return pix


def fresh_query_xy() -> np.ndarray:
    """(64, 2) public (x, y) query points from the S1 nominal grid geometry (``fixture_mask`` axes)."""
    m = _s1.fixture_mask()
    pix = fresh_pixels(m["x_a"], m["y_a"])
    sel = np.zeros_like(m["phase2_fresh_tiles_mask"])
    sel[pix[:, 0], pix[:, 1]] = True
    if not np.array_equal(sel, m["phase2_fresh_tiles_mask"]):
        raise GuardViolation("nominal fresh geometry differs from S1 fixture_mask")
    return np.column_stack([m["x_a"][pix[:, 1]], m["y_a"][pix[:, 0]]]).astype(np.float64)


def z_plane_indices(z_axis: np.ndarray) -> list[int]:
    """Indices of the 290 scored planes; each must match exactly one HDF5 plane within 1e-6 A."""
    z = np.asarray(z_axis, dtype=np.float64)
    out = []
    for zq in Z_FRESH_A:
        hits = np.nonzero(np.abs(z - zq) <= Z_MATCH_TOL_A)[0]
        if len(hits) != 1:
            raise GuardViolation("scored z plane missing or ambiguous in the HDF5 z axis")
        out.append(int(hits[0]))
    if any(b <= a for a, b in zip(out, out[1:])):
        raise GuardViolation("scored z planes must be strictly increasing")
    return out


def count_guard_hits(obs_cmd: np.ndarray) -> int:
    """Paid commands that are not exact 43x43 nodes at min L-inf >= 17.9/84 - 1e-12 A from all 32 centers."""
    hits = 0
    for row in np.asarray(obs_cmd, dtype=np.float64)[1:]:
        try:
            assert_real_xy_allowed(float(row[0]), float(row[1]))
        except GuardViolation:
            hits += 1
    return hits


def require_exact_mesh() -> dict[str, Any]:
    rep = verify_full_mesh()
    if rep["n_allowed"] != rep["n_nodes"] or not rep["min_linf_a"] >= MIN_LINF_A or rep["n_centers"] != 32:
        raise GuardViolation("43x43 mesh fails the dual-set guard")
    return rep


# ---------------------------------------------------------------------------
# Fail-closed SF2 permit guard
# ---------------------------------------------------------------------------

def _sf2() -> Any:
    try:
        return importlib.import_module(SF2_MODULE)
    except ImportError:
        raise GuardViolation("SF2 permit module unavailable; real replay refused") from None


def job_key(job: Any) -> tuple:
    return (job.track, job.arm, job.condition, job.case_seed, job.strategy_seed)


def _parent_flags_ok() -> bool:
    return bool(sys.flags.isolated and sys.flags.dont_write_bytecode)


def _require_privileged_parent() -> None:
    if not _parent_flags_ok():
        raise GuardViolation("the permit holder must run under python -I -B")
    if Path(sys.prefix).resolve() == _s1.tipvoxel_venv_dir().resolve():
        raise GuardViolation("the permit holder must not run inside the TipVoxel venv")
    assert_env_salt_free(os.environ)


def _check_job_fields(job: Any) -> None:
    if job.track != FRESH_TRACK or job.condition != REAL_CONDITION or job.case_seed is not None:
        raise GuardViolation("real replay accepts only fresh-track jobs with condition 'real' and no case_seed")
    if job.arm not in ARMS:
        raise GuardViolation("unknown arm")
    ss = job.strategy_seed
    if job.arm == RANDOM_ARM:
        if type(ss) is not int or ss not in REAL_RANDOM_STRATEGY_SEEDS:
            raise GuardViolation("random_16_tik real strategy_seed must be in 10000..10004")
    elif ss is not None:
        raise GuardViolation("deterministic arms take strategy_seed=None")


def _load_json(path: Path, what: str) -> Any:
    try:
        return strict_loads(path.read_bytes(), max_depth=_s1.MAX_FILE_JSON_DEPTH)
    except OSError:
        raise GuardViolation(f"{what} missing") from None


def _check_evidence(permit: Any, layout: Layout) -> None:
    if permit.seal is None:
        raise GuardViolation("C-1 seal evidence missing")
    fsha = permit.freeze_sha256
    if not isinstance(fsha, str) or not _s1._is_hex64(fsha):
        raise GuardViolation("freeze_sha256 missing")
    fpath = layout.repo_root / REL_FREEZE
    if not fpath.is_file() or not hmac.compare_digest(sha256_file(fpath), fsha):
        raise GuardViolation("C-2 freeze manifest differs from the permit")
    if _load_json(fpath, "freeze manifest") != permit.freeze:
        raise GuardViolation("permit freeze content differs from the file")
    cfg = permit.freeze.get("config") if isinstance(permit.freeze, Mapping) else None
    if not isinstance(cfg, Mapping) or set(cfg) != set(ARMS):
        raise GuardViolation("freeze config must map exactly the six arms")
    lock = permit.calibration_lock
    if lock is None:
        raise GuardViolation("C-3 calibration lock evidence missing")
    if not isinstance(lock, Mapping) or lock.get("schema") != CAL_LOCK_SCHEMA or lock.get("freeze_sha256") != fsha:
        raise GuardViolation("calibration lock schema or freeze binding mismatch")
    if _load_json(layout.repo_root / REL_CAL_LOCK, "calibration lock") != lock:
        raise GuardViolation("permit calibration lock differs from the file")


def require_permit(permit: Any, job: Any) -> int:
    """Fail-closed SF2 guard for every real entry point. Returns the reserved job index."""
    sf2 = _sf2()
    if type(permit) is not sf2.Permit or type(job) is not sf2.Job:
        raise GuardViolation("exact SF2 Permit and Job types required")
    if permit.production is not True:
        raise GuardViolation("only a production SF2 permit may open real replay")
    _check_job_fields(job)
    jobs = permit.jobs
    if not isinstance(jobs, tuple) or job not in jobs or any(j.track != FRESH_TRACK for j in jobs):
        raise GuardViolation("job is not in a fresh-track permit")
    if getattr(permit, "track", FRESH_TRACK) != FRESH_TRACK:
        raise GuardViolation("permit track is not fresh")
    layout = permit.layout
    if type(layout) is not Layout or not layout.canonical or layout != _s1.production_layout():
        raise GuardViolation("permit layout must be the canonical S1 production layout")
    _check_evidence(permit, layout)
    _require_privileged_parent()
    idx = permit.require_reserved(job)
    if type(idx) is not int or not 0 <= idx < len(jobs) or jobs[idx] != job:
        raise GuardViolation("permit.require_reserved returned an inconsistent index")
    return idx


def _claim_once(layout: Layout, stage: str, job: Any, freeze_sha256: str) -> None:
    """Per-process and persistent O_EXCL once-only marker for (stage, job). Holds no data or secret."""
    if stage not in STAGES:
        raise GuardViolation("unknown stage")
    key = (stage, job_key(job))
    if key in _STARTED:
        raise GuardViolation(f"{stage} already started for this job in this process")
    rec = {"schema": ONCE_SCHEMA, "stage": stage, "track": job.track, "arm": job.arm,
           "condition": job.condition, "case_seed": job.case_seed, "strategy_seed": job.strategy_seed,
           "freeze_sha256": freeze_sha256}
    d = layout.runs_dir / ONCE_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{stage}-{sha256_json(rec)[:40]}.json"
    _STARTED.add(key)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise GuardViolation(f"{stage} already ran for this job (persistent marker)") from None
    try:
        os.write(fd, (strict_dumps(rec) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Masked simulator proxy (untrusted TipVoxel child, privileged parent)
# ---------------------------------------------------------------------------

class MaskedSim:
    """reset / measure / close proxy over one isolated real evaluator child. Fails closed on any deviation."""

    def __init__(self, client: Any, key: tuple, *, expected_mode: str = "real") -> None:
        self._client = client
        self._key = key
        self._mode = expected_mode
        self._trace: list[dict[str, Any]] = []
        self._closed = False
        self.poisoned = False
        pub = getattr(client, "public", None)
        if not isinstance(pub, Mapping) or pub.get("mode") != expected_mode or pub.get("calibration") != PUBLIC_CALIBRATION:
            self._abort()
            raise GuardViolation("real evaluator public info mismatch")

    def _abort(self) -> None:
        self.poisoned = True
        if not self._closed:
            self._closed = True
            try:
                self._client.close_process()
            except Exception:  # pragma: no cover - teardown is best effort, the episode is already failed
                pass

    def _fail(self, msg: str) -> None:
        self._abort()
        raise GuardViolation(msg)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = self._client.rpc(payload)
        except Exception as exc:
            self._fail(f"evaluator channel: {type(exc).__name__}: {str(exc)[:160]}")
        if resp.get("ok") is not True:
            self._fail(f"evaluator refused: {resp.get('error')}")
        return resp

    def reset(self, x: float, y: float, z: float) -> dict[str, Any]:
        if self._closed or self._trace:
            self._fail("exactly one anchor reset per episode")
        try:
            fx, fy, fz = check_finite_command(x, y, z)
        except GuardViolation as exc:
            self._fail(str(exc))
        if (fx, fy, fz) != tuple(float(v) for v in ANCHOR_XYZ):
            self._fail("reset must be the anchor (9.95, 9.95, 29.0)")
        o = validate_observation(self._rpc({"cmd": "reset", "x": fx, "y": fy, "z": fz})["obs"])
        self._trace.append(o)
        return dict(o)

    def measure(self, x: float, y: float, z: float, dwell_s: float) -> dict[str, Any]:
        if self._closed or not self._trace:
            self._fail("measure requires an open episode after the reset")
        if len(self._trace) > PAID_STEPS:
            self._fail("paid step budget exhausted")
        try:
            fx, fy, fz, fd = check_finite_command(x, y, z, dwell_s)
            if abs(fd - STEP_DWELL_S) > DWELL_TOL_S:
                raise GuardViolation("paid dwell must be 0.05 s")
            assert_real_xy_allowed(fx, fy)
        except GuardViolation as exc:
            self._fail(str(exc))
        resp = self._rpc({"cmd": "measure_batch", "points": [[fx, fy, fz, fd]]})
        if len(resp["obs_list"]) != 1:
            self._fail("one observation per paid step")
        o = validate_observation(resp["obs_list"][0])
        if (o["command_x_a"], o["command_y_a"], o["command_z_a"]) != (fx, fy, fz) or abs(o["dwell_s"] - fd) > DWELL_TOL_S:
            self._fail("observation does not echo the command")
        self._trace.append(o)
        return dict(o)

    def close(self) -> dict[str, Any]:
        if self._closed:
            raise GuardViolation("episode already closed")
        resp = self._rpc({"cmd": "close"})
        self._closed = True
        rc = self._client.close_process()
        led = resp["ledger"]
        complete = (led.get("complete") is True and led.get("poisoned") is False and led.get("resets") == 1
                    and led.get("paid_steps") == PAID_STEPS and not led.get("violations")
                    and len(self._trace) == PAID_STEPS + 1 and not self.poisoned and rc == 0)
        if not complete:
            self.poisoned = True
            raise GuardViolation("episode incomplete or poisoned; no score")
        arr = obs_cmd_array(as_measurements(self._trace))
        check_obs_ledger(as_measurements(self._trace))
        if self._mode == "real":
            _EPISODES[self._key] = arr
        return {"complete": True, "paid_steps": PAID_STEPS, "cumulative_dwell_s": led["cumulative_dwell_s"]}

    def __enter__(self) -> "MaskedSim":
        return self

    def __exit__(self, *exc: Any) -> None:
        if not self._closed:
            self._abort()


def open_masked_sim(permit: Any, job: Any) -> MaskedSim:
    """Open the masked TipVoxel child for one reserved fresh job (caller already ran SF2 reserve).

    The persistent once-only record is the child's one-use authorization proof (issued here, consumed by the
    child after its own SF2 checks); the per-process record is ``_STARTED``."""
    idx = require_permit(permit, job)
    key = ("sim", job_key(job))
    if key in _STARTED:
        raise GuardViolation("sim already started for this job in this process")
    _STARTED.add(key)
    return MaskedSim(_rw.spawn_production(permit, job, idx, _sf2()), job_key(job))


def as_probe(obs: Mapping[str, Any]) -> ProbeMeasurement:
    """Proxy observation dict -> baseline.ProbeMeasurement."""
    return as_measurements([{k: obs[k] for k in PUBLIC_OBS_FIELDS}])[0]


# ---------------------------------------------------------------------------
# Clean scorer (privileged parent only)
# ---------------------------------------------------------------------------

def validate_fields(fields: Any) -> bool:
    """Exact keys, float64 ndarrays, exact shapes. Returns whether all values are finite."""
    if not isinstance(fields, Mapping) or set(fields) != set(FIELD_KEYS):
        raise GuardViolation(f"fields must have keys exactly {sorted(FIELD_KEYS)}")
    finite = True
    for k in FIELD_KEYS:
        a = fields[k]
        shape = OBS_CMD_SHAPE if k == "obs_cmd" else FIELD_SHAPE
        if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.shape != shape:
            raise GuardViolation(f"fields[{k!r}] must be a float64 array of shape {shape}")
        finite = finite and bool(np.all(np.isfinite(a)))
    return finite


class ArraySource:
    """Pure in-memory truth source (tests and any caller holding arrays): axes plus [y, x, z] cubes."""

    def __init__(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, cubes: Mapping[str, Any]) -> None:
        self.x, self.y, self.z, self._cubes = x, y, z, cubes
        self.calls: list[tuple[str, int, int, tuple]] = []

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.x, self.y, self.z

    def shape(self, channel: str) -> tuple[int, ...]:
        return tuple(np.shape(self._cubes[channel]))

    def read(self, channel: str, iy: int, ix: int, zidx: list) -> np.ndarray:
        self.calls.append((channel, iy, ix, tuple(zidx)))
        return np.asarray(self._cubes[channel][iy, ix, zidx])


class _H5Source:
    """Pinned source HDF5 opened only inside ``score_fresh``; per-pixel reads of the scored planes only."""

    def __init__(self, f: Any) -> None:
        self._f = f

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return tuple(np.asarray(self._f[k][()], dtype=np.float64) for k in ("x", "y", "z"))  # type: ignore[return-value]

    def shape(self, channel: str) -> tuple[int, ...]:
        return tuple(self._f[channel].shape)

    def read(self, channel: str, iy: int, ix: int, zidx: list) -> np.ndarray:
        return self._f[channel][iy, ix, zidx]


def read_fresh_truth(source: Any) -> dict[str, np.ndarray]:
    """Exactly 64 fresh pixels x 290 planes of both channels from a truth source. Nothing else is requested."""
    want_xy = fresh_query_xy()
    x, y, z = (np.asarray(a, dtype=np.float64) for a in source.axes())
    pix = fresh_pixels(x, y)
    got_xy = np.column_stack([x[pix[:, 1]], y[pix[:, 0]]])
    if not np.all(np.abs(got_xy - want_xy) <= XY_MATCH_TOL_A):
        raise GuardViolation("source fresh pixel coordinates differ from the public nominal geometry")
    zidx = z_plane_indices(z)
    out = {}
    for key, ch in H5_CHANNELS.items():
        if source.shape(ch) != (len(y), len(x), len(z)):
            raise GuardViolation(f"{ch} shape differs from [y, x, z] axes")
        arr = np.empty(FIELD_SHAPE, dtype=np.float64)
        for i, (iy, ix) in enumerate(pix):
            v = np.asarray(source.read(ch, int(iy), int(ix), list(zidx)), dtype=np.float64)
            if v.shape != (len(Z_FRESH_A),):
                raise GuardViolation("source returned a wrong shape")
            arr[i] = v
        out[key] = arr
    return out


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.sqrt(float(np.mean((a - b) ** 2))))


def fresh_metrics(pred: Mapping[str, np.ndarray], truth: Mapping[str, np.ndarray]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for key, name, unit in (("df_hz", "df", "hz"), ("current_na", "current", "na")):
        t = truth[key]
        ok = bool(np.all(np.isfinite(t)))
        out[f"{name}_rmse_full_{unit}"] = _rmse(pred[key], t) if ok else None
        out[f"{name}_rmse_near_{unit}"] = _rmse(pred[key][:, :N_NEAR], t[:, :N_NEAR]) if ok else None
    return out


def _result(job: Any, metrics: Mapping[str, Any] | None, guard_hits: int | None, reason: str | None) -> dict[str, Any]:
    m = dict(metrics or {})
    failed = reason is not None or any(m.get(k) is None for k in RESULT_KEYS[2:6])
    row = {"arm": job.arm, "strategy_seed": job.strategy_seed,
           "df_rmse_full_hz": m.get("df_rmse_full_hz"), "df_rmse_near_hz": m.get("df_rmse_near_hz"),
           "current_rmse_full_na": m.get("current_rmse_full_na"), "current_rmse_near_na": m.get("current_rmse_near_na"),
           "guard_hits": guard_hits, "failed": bool(failed),
           "reason": reason if reason is not None else ("non-finite truth" if failed else None)}
    json.dumps(row, allow_nan=False)
    return row


def score_fields(job: Any, fields: Mapping[str, np.ndarray], source: Any) -> dict[str, Any]:
    """Core scorer (no permit, no path). Guard hits or non-finite predictions fail the row before any read."""
    finite = validate_fields(fields)
    require_exact_mesh()
    try:
        check_obs_ledger(as_measurements([_obs_from_cmd(i, r) for i, r in enumerate(fields["obs_cmd"])]))
    except GuardViolation as exc:
        return _result(job, None, None, f"obs ledger: {exc}")
    hits = count_guard_hits(fields["obs_cmd"])
    if hits:
        return _result(job, None, hits, "guard hits")
    if not finite:
        return _result(job, None, 0, "non-finite prediction")
    truth = read_fresh_truth(source)
    return _result(job, fresh_metrics(fields, truth), 0, None)


def _obs_from_cmd(i: int, row: np.ndarray) -> dict[str, Any]:
    """Minimal observation for the dwell/anchor ledger check from an obs_cmd row (x, y, z, dwell, t, df)."""
    return {"measurement_index": i, "time_s": float(row[4]), "dwell_s": float(row[3]),
            "command_x_a": float(row[0]), "command_y_a": float(row[1]), "command_z_a": float(row[2]),
            "current_na": 0.0, "frequency_shift_hz": float(row[5]), "amplitude_pm": PUBLIC_CALIBRATION["amplitude_pm"],
            "phase_error_rad": 0.0}


def score_fresh(permit: Any, job: Any, fields: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Score one closed fresh episode against the pinned source HDF5. Scalars only."""
    require_permit(permit, job)
    key = job_key(job)
    if key not in _EPISODES:
        raise GuardViolation("no complete closed episode for this job in this process")
    validate_fields(fields)
    if not np.array_equal(fields["obs_cmd"], _EPISODES[key]):
        raise GuardViolation("obs_cmd differs from the closed episode trace")
    _claim_once(permit.layout, "score", job, permit.freeze_sha256)
    # The only open of the native source HDF5, inline after every gate above (no separate opener exists).
    import h5py

    h5 = permit.layout.copc_h5
    if h5.is_symlink() or h5.stat().st_size != COPC_H5_BYTES or not hmac.compare_digest(sha256_file(h5), COPC_H5_SHA256):
        raise GuardViolation("source HDF5 differs from the pinned receipt")
    with h5py.File(h5, "r") as f:
        return score_fields(job, fields, _H5Source(f))


def real_row(result: Mapping[str, Any]) -> dict[str, Any]:
    """Project a score_fresh result to the stats.verdict real_rows schema."""
    return {k: result[k] for k in REAL_ROW_KEYS}


# ---------------------------------------------------------------------------
# Post-close export (scrubbed policy subprocess) and gauge report
# ---------------------------------------------------------------------------

def postclose_prediction(obs: Sequence[Any], recon: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pure: predicted fresh fields at the public nominal geometry plus the sensitivity-only gauge report."""
    ms = as_measurements(obs)
    check_obs_ledger(ms)
    for m in ms[1:]:
        assert_real_xy_allowed(m.command_x_a, m.command_y_a)
    pred = recon.predict_observables(fresh_query_xy(), Z_FRESH_A.copy())
    fields = {k: np.ascontiguousarray(np.asarray(pred[k], dtype=np.float64)) for k in ("df_hz", "current_na")}
    fields["obs_cmd"] = obs_cmd_array(ms)
    validate_fields(fields)
    return fields, gauge_report(ms)


def _unique_columns(columns: Sequence[DeconvolvedColumn]) -> list[DeconvolvedColumn]:
    """Merge revisits of the same XY into one column; average duplicate z within 1e-6 A; sort by z."""
    groups: dict[tuple[float, float], list[DeconvolvedColumn]] = {}
    for c in columns:
        groups.setdefault((float(c.x_a), float(c.y_a)), []).append(c)
    out = []
    for (x, y), cs in groups.items():
        z = np.concatenate([c.z_act_a for c in cs])
        zc = np.concatenate([c.z_cmd_a for c in cs])
        df = np.concatenate([c.df_eq_hz for c in cs])
        cur = np.concatenate([c.current_na for c in cs])
        o = np.argsort(z, kind="stable")
        z, zc, df, cur = z[o], zc[o], df[o], cur[o]
        brk = np.concatenate([[True], np.diff(z) > 1e-6])
        gid = np.cumsum(brk) - 1
        n = int(gid[-1]) + 1
        cnt = np.bincount(gid, minlength=n)

        def avg(v: np.ndarray) -> np.ndarray:
            return np.bincount(gid, weights=v, minlength=n) / cnt

        zu, zcu, dfu, curu = avg(z), avg(zc), avg(df), avg(cur)
        rms = float(np.mean([c.phase_residual_rms_rad for c in cs]))
        out.append(DeconvolvedColumn(x, y, zcu, zu, dfu, dfu, curu, np.zeros(n), np.zeros(n), rms))
    return out


def _invertible(c: DeconvolvedColumn) -> bool:
    return len(c.z_act_a) >= MIN_COLUMN_Z and float(c.z_act_a.max()) >= MIN_COLUMN_ZMAX_A \
        and float(c.z_act_a.min()) < GAUGE_Z_FAR_A


def _z_out(z_lo: float) -> np.ndarray:
    """Scored grid restricted to the sampled support (no makima extrapolation below data); ends at 29.0."""
    z = Z_FRESH_A[Z_FRESH_A >= z_lo - 1e-9]
    if len(z) < 10 or z[-1] != GAUGE_Z_FAR_A:
        raise GuardViolation("insufficient z support")
    return z


def _minima(u_total: list, u_apex: list | None, f_total: list) -> dict[str, Any]:
    ut = float(min(np.min(u) for u in u_total))
    ft = float(min(np.min(f) for f in f_total))
    out = {"min_u_total_ev": ut, "min_u_total_mev": ut * 1e3, "min_f_total_nn": ft}
    if u_apex is None:
        out.update({"min_u_apex_ev": None, "min_u_apex_mev": None})
    else:
        ua = float(min(np.min(u) for u in u_apex))
        out.update({"min_u_apex_ev": ua, "min_u_apex_mev": ua * 1e3})
    vals = [v for v in out.values() if v is not None]
    if not all(math.isfinite(v) for v in vals):
        raise GuardViolation("non-finite gauge minimum")
    return out


def _zero_far(s: Any) -> np.ndarray:
    return np.zeros_like(np.asarray(s, dtype=float))


def _gauge_bulk(cols: list[DeconvolvedColumn], p: int) -> tuple[dict[str, Any], Any]:
    elig = [c for c in cols if int(np.sum(c.z_act_a >= BULK_Z_FIT_MIN_A)) >= BULK_MIN_SETTLED]
    if not elig:
        raise GuardViolation("no column with >= 2 settled z >= 8 A")
    bulk = fit_pooled_bulk_vdw(elig, p=p, z_fit_min=BULK_Z_FIT_MIN_A)
    inv_cols = [c for c in cols if _invertible(c)]
    if not inv_cols:
        raise GuardViolation("no invertible column")
    ut, ua, ft = [], [], []
    for c in inv_cols:
        z = _z_out(float(c.z_act_a.min()))
        df_sr = c.df_eq_hz - bulk.df_hz(c.x_a, c.y_a, c.z_act_a)
        inv = invert_tikhonov_matrix(c.z_act_a, df_sr, z_out_a=z, lam=TIK_LAM, far_fn=_zero_far,
                                     far_force_tail_a=0.0, z_blend_lo=SR_BLEND[0], z_blend_hi=SR_BLEND[1])
        u_apex = inv.potential_ev - inv.potential_ev[-1]
        u_bulk = bulk.potential_ev(c.x_a, c.y_a, z, z_far_a=GAUGE_Z_FAR_A)
        ua.append(u_apex)
        ut.append(u_apex + u_bulk)
        ft.append((inv.force_ev_per_a + bulk.force_ev_per_a(c.x_a, c.y_a, z)) * EV_PER_A_TO_N * N_TO_NN)
    out = {"status": "ok", "bulk_p": p, "n_fit_columns": len(elig), "n_excluded_fit_columns": len(cols) - len(elig),
           "n_inverted_columns": len(inv_cols),
           "bulk_params": {"c0": bulk.c0, "cx": bulk.cx, "cy": bulk.cy, "delta_a": bulk.delta_a},
           **_minima(ut, ua, ft)}
    return out, bulk


def _gauge_bare_au(cols: list[DeconvolvedColumn]) -> dict[str, Any]:
    inv_cols = [c for c in cols if _invertible(c)]
    if len(inv_cols) < N_BARE_SITES + 1:
        raise GuardViolation("too few unique invertible sites for 4 bare-Au sites plus a molecule site")
    near = sorted(inv_cols, key=lambda c: (float(c.current_na[int(np.argmin(c.z_act_a))]), c.x_a, c.y_a))
    bare = near[:N_BARE_SITES]
    zb = max(float(c.z_act_a.min()) for c in bare)
    ut, ua, ft = [], [], []
    for c in inv_cols:
        z_col = _z_out(float(c.z_act_a.min()))
        tot = invert_tikhonov_matrix(c.z_act_a, c.df_eq_hz, z_out_a=z_col, lam=TIK_LAM)
        ut.append(tot.potential_ev - tot.potential_ev[-1])
        ft.append(tot.force_nn)
        z = _z_out(max(float(c.z_act_a.min()), zb))
        df_c = blend_akima_powerlaw(c.z_act_a, c.df_eq_hz, z)[0]
        df_b = np.mean([blend_akima_powerlaw(b.z_act_a, b.df_eq_hz, z)[0] for b in bare], axis=0)
        mol = invert_tikhonov_matrix(z, df_c - df_b, z_out_a=z, lam=TIK_LAM, far_fn=_zero_far,
                                     far_force_tail_a=0.0, z_blend_lo=5.0, z_blend_hi=9.0)
        ua.append(mol.potential_ev - mol.potential_ev[-1])
    return {"status": "ok", "n_bare_sites": len(bare), "bare_sites_xy_a": [[b.x_a, b.y_a] for b in bare],
            "n_inverted_columns": len(inv_cols), "u_apex_definition": "molecule minus mean bare-Au df, Tikhonov",
            **_minima(ut, ua, ft)}


def _gauge_raw_sj(cols: list[DeconvolvedColumn], convention: str, bulk_p1: Any) -> dict[str, Any]:
    inv_cols = [c for c in cols if _invertible(c)]
    if not inv_cols:
        raise GuardViolation("no invertible column")
    ut, ua, ft = [], [], []
    for c in inv_cols:
        z = _z_out(float(c.z_act_a.min()))
        inv = invert_sader_jarvis(c.z_act_a, c.df_eq_hz, z_out_a=z, z_convention=convention)
        u = inv.potential_ev - inv.potential_ev[-1]
        ut.append(u)
        ft.append(inv.force_nn)
        if bulk_p1 is not None:
            ua.append(u - bulk_p1.potential_ev(c.x_a, c.y_a, z, z_far_a=GAUGE_Z_FAR_A))
    return {"status": "ok", "z_convention": convention,
            "shift_a": SD_A if convention == "mean" else 0.0, "n_inverted_columns": len(inv_cols),
            "u_apex_definition": "raw total minus pooled p=1 bulk" if bulk_p1 is not None else "unavailable (p=1 fit failed)",
            **_minima(ut, ua if bulk_p1 is not None else None, ft)}


def _safe(fn: Callable[[], Any]) -> Any:
    try:
        return fn()
    except Exception as exc:  # gauges are sensitivities: report the failure, never break predictions
        return {"status": "fail", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def gauge_report(obs: Sequence[ProbeMeasurement]) -> dict[str, Any]:
    """Sensitivity-only scalar gauges from public measurements at sampled columns (never fresh locations)."""
    rep: dict[str, Any] = {"schema": GAUGE_SCHEMA, "sensitivity_only": True, "used_for_selection": False,
                           "conditional_k_n_per_m": PUBLIC_CALIBRATION["k_n_per_m"], "z_far_a": GAUGE_Z_FAR_A,
                           "z_grid": "arange(1, 291) / 10 restricted to each column's sampled support"}
    try:
        cols = _unique_columns(deconvolve_sequence_dynamics(list(obs), ProbeDynamicsParams(), correct_dynamics=True))
    except Exception as exc:
        rep.update({"status": "fail", "error": f"{type(exc).__name__}: {str(exc)[:160]}", "variants": {}})
        return rep
    rep.update({"status": "ok", "n_unique_xy": len(cols)})
    v: dict[str, Any] = {}
    fits: dict[int, Any] = {}
    for p in (1, 2):
        res = _safe(lambda p=p: _gauge_bulk(cols, p))
        if isinstance(res, tuple):
            v[f"bulk_p{p}"], fits[p] = res
        else:
            v[f"bulk_p{p}"] = res
    v["bare_au_wang"] = _safe(lambda: _gauge_bare_au(cols))
    v["raw_sj_D_shift_mean"] = _safe(lambda: _gauge_raw_sj(cols, "mean", fits.get(1)))
    v["raw_sj_unshifted_closest"] = _safe(lambda: _gauge_raw_sj(cols, "closest", fits.get(1)))
    for name, res in v.items():
        try:
            json.dumps(res, allow_nan=False)
        except (TypeError, ValueError):
            v[name] = {"status": "fail", "error": "non-JSON or non-finite gauge output"}
    rep["variants"] = v
    return rep
