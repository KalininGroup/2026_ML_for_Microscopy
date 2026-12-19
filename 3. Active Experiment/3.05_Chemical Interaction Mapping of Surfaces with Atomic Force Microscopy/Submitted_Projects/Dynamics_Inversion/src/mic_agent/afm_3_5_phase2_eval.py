# SPDX-License-Identifier: MIT
"""Challenge 3.5 Phase-2 isolation evaluator (Gate P2-ISO, ``bench/AFM_3_5_PROTOCOL.md`` section 1).

This module enforces the six Phase-2 isolation boundaries. It never changes the frozen Phase-1
baseline (``afm_3_5_baseline.py``), which it imports read-only.

1. Both twins (``SyntheticAFMTwin`` and ``TipVoxel@7e78275``) run only inside an isolated
   ``python -I -B`` evaluator subprocess. The subprocess speaks bounded, strict JSON lines with three
   commands: ``reset``, ``measure_batch`` and ``close``. Policies see only public bounds, nominal
   calibration and the public ``MeasurementResult`` fields. The upstream fields
   ``resonance_readout_hz`` and ``dataset_filename`` are stripped. Unknown fields and non-finite
   values are rejected.
2. Seed gating happens on the evaluator side. Seeds 0-9 are refused, as are negative and
   unregistered seeds and seeds >= 50. The truth and noise RNG streams are always explicit and
   derived with SHA-256. ``SyntheticAFMTwin``'s default ``noise_seed`` (``seed * 10007 + 31``) is
   never used. The salt ``MIC_3_5_SALT`` is read only inside the evaluator subprocess, only for
   salted splits, and is stripped from the policy environment. Derived seeds are never written to
   any output.
3. The empirical noise CSV is checked fail-closed. Before every noisy or drift_lag episode the
   evaluator checks the CSV SHA-256 and asserts ``twin.noise_source == "empirical_csv"``.
4. Non-finite and out-of-bounds coordinates, and non-finite or non-positive dwells, are rejected
   before any distance check.
5. Each episode has exactly one unpaid anchor reset at (9.95, 9.95, 29.0) A and exactly 256 paid
   steps. Each step must satisfy ``|dwell - 0.05| <= 1e-9`` s, and the total must be
   ``12.8 +/- 1e-6`` s. Any violation poisons the episode.
6. Real data is restricted to the 1,849 exact nodes of the 43x43 mesh. Each node must lie at least
   ``17.9/84 - 1e-12`` A in L-infinity from all 32 tile centers (dated resolution
   ``bench/results/2026-12-16-afm-3-5-iso/2026-12-16-s1-resolution.md``). Real-data drift is zero. TipVoxel
   only ever opens a pinned NaN-masked HDF5 copy. The mask is built from the axes and the source
   split mask alone, and the masked copy is written by hyperslab reads that never touch a withheld
   pixel.

A hash-chained restart ledger fixes the order of the stages. A stage opens only after the stages
before it have completed. Pins are immutable, and any mismatch fails closed.

Threat model, as in ``mic_agent.evaluator``: the policy is honest but possibly buggy. It runs in a
different process from the twins, holds no reference to them and receives only public data. A
policy that deliberately reads files under ``data/`` with the same OS user is out of scope.
"""

from __future__ import annotations

import atexit
import datetime as _dt
import hashlib
import hmac
import importlib
import io
import json
import math
import os
import re
import shutil
import stat as _stat
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from mic_agent.afm_3_5_baseline import (
    ProbeDynamicsParams,
    SyntheticAFMTwin,
    candidate_mesh_43,
    make_synthetic_truth,
)

# ---------------------------------------------------------------------------
# Frozen pins (bench/AFM_3_5_PROTOCOL.md, S0 receipt)
# ---------------------------------------------------------------------------

STUDY_CARD_SHA256 = "e1febc6b01c1d97aa710078cc47bf4020ca744f27bb37b29071a17fceee0177f"
BASELINE_GIT_BLOB = "4c92a22f12678fdf8e092b30b71d44e46bd0a5bf"
NOISE_CSV_SHA256 = "d23e9904b69383dc4caf68d952aa5a2dd4c8c3e2ebc63f522e0cdd4575a5980e"
COPC_H5_SHA256 = "441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398"
COPC_H5_BYTES = 286_240_479
COPC_GRID_SHAPE = (200, 200, 3001)
SPLIT_NPZ_SHA256 = "33fb13c57625fad0025442023453b2eed7f7fad3f14ea6506669e0a675582410"
TIPVOXEL_COMMIT = "7e7827567af4ac62e67e88ad788c1be5f5c39daa"

REL_PROTOCOL = "bench/AFM_3_5_PROTOCOL.md"
REL_STUDY_CARD = "bench/study_card_3_5.json"
REL_BASELINE = "src/mic_agent/afm_3_5_baseline.py"
REL_MODULE = "src/mic_agent/afm_3_5_phase2_eval.py"
REL_TESTS = "tests/test_afm_3_5_phase2_isolation.py"
REL_CLI = "scripts/afm_3_5_phase2_iso.py"
REL_RESOLUTION = "bench/results/2026-12-16-afm-3-5-iso/2026-12-16-s1-resolution.md"  # adopted location
REL_RESOLUTION_CHILD = "submission/challenge_3_5/2026-12-16-s1-resolution.md"  # child commit ef30d03 only
REL_SRC_H5 = "data/challenges_2026/3.5/raw/CoPc_Current_FrequencyShift_clean.h5"
REL_SRC_NOISE_CSV = "data/challenges_2026/3.5/preprocessed/noise_profiles_aligned.csv"
REL_SRC_SPLIT_NPZ = "data/challenges_2026/3.5/preprocessed/split_mask_200x200.npz"
REL_SRC_TIPVOXEL = "third_party/challenges_2026_data/3.5/TipVoxel"
DEFAULT_DATA_OUT = "data/challenges_2026/3.5/phase2"
DEFAULT_RUNS_OUT = "runs/afm_3_5_phase2"
MASK_NPZ_NAME = "phase2_split_mask_200x200.npz"
MASKED_H5_NAME = "CoPc_Current_FrequencyShift_clean.phase2_masked.h5"
MASKED_MANIFEST_NAME = "phase2_masked_h5_manifest.json"
# Versioned v2 ledger and freeze (2026-12-16 audit MUST_FIX). They sit beside the legacy v1 files, which
# are never modified: a pre-seal refresh pins the legacy files by SHA-256 as the predecessor.
# C-1 amendment (2026-12-16): the current ledger and freeze move to new .c1 names. A refresh-pre-seal still
# starts from the unmodified legacy v1 pair. The earlier unsealed v2 pair is left in place and never written.
FREEZE_MANIFEST_NAME = "freeze_manifest.c1.json"
LEDGER_NAME = "checkpoint_ledger.c1.json"
PRIOR_V2_FREEZE_MANIFEST_NAME = "freeze_manifest.v2.json"  # preserved, never written
PRIOR_V2_LEDGER_NAME = "checkpoint_ledger.v2.json"  # preserved, never written
LEGACY_FREEZE_MANIFEST_NAME = "freeze_manifest.json"
LEGACY_LEDGER_NAME = "checkpoint_ledger.json"
REL_RECEIPT_DRAFT = "bench/results/2026-12-16-afm-3-5-iso/stop_h1_receipt.draft.json"  # historical, unchanged
# Same receipt schema v3 at a new C-1 path (coordinator-generated). stop_h1_receipt.v3.json stays unchanged.
REL_RECEIPT_V3 = "bench/results/2026-12-16-afm-3-5-iso/stop_h1_receipt.c1.json"
REL_COUNCIL_AMENDMENT = "bench/results/2026-12-16-afm-3-5-iso/2026-12-16-council-c1-amendment.md"

# ---------------------------------------------------------------------------
# Public geometry, calibration and ledger constants
# ---------------------------------------------------------------------------

MESH_AXIS_A = candidate_mesh_43()  # numpy.linspace(1.0, 18.9, 43)
MESH_STEP_A = (18.9 - 1.0) / 42.0
PHASE1_TILE_INDICES = (2.5, 12.5, 22.5, 32.5)
PHASE2_TILE_INDICES = (7.5, 17.5, 27.5, 37.5)
# Dated resolution 2026-12-16: 0.21310 A in the protocol is a rounded display of 17.9/84 A.
MIN_LINF_A = 17.9 / 84.0 - 1e-12
WITHHELD_HALF_WIDTH_A = 0.10
N_WITHHELD_PER_SET = 64

ANCHOR_XYZ = (9.95, 9.95, 29.0)
STEP_DWELL_S = 0.05
DWELL_TOL_S = 1e-9
PAID_STEPS = 256
TOTAL_DWELL_S = 12.8
TOTAL_TOL_S = 1e-6
XY_BOUNDS_A = (0.0, 19.9)
Z_BOUNDS_A = (0.0, 30.0)
REAL_DRIFT_A_PER_S = (0.0, 0.0, 0.0)

PUBLIC_CALIBRATION = {"k_n_per_m": 2080.0, "f0_hz": 28520.0, "amplitude_pm": 40.0}
PUBLIC_OBS_FIELDS = (
    "measurement_index",
    "time_s",
    "dwell_s",
    "command_x_a",
    "command_y_a",
    "command_z_a",
    "frequency_shift_hz",
    "current_na",
    "amplitude_pm",
    "phase_error_rad",
)
STRIPPED_UPSTREAM_FIELDS = ("resonance_readout_hz", "dataset_filename")

# Synthetic split registry (bench/study_card_3_5.json, protocol section 2.1).
BASELINE_EXPOSED_SEEDS = range(0, 10)
SPLITS: dict[str, range] = {
    "design_dev": range(10, 20),
    "calibration_dev": range(20, 30),
    "internal_holdback": range(30, 50),
}
SALTED_SPLITS = frozenset({"calibration_dev", "internal_holdback"})
STREAMS = ("truth", "noise")
SALT_ENV = "MIC_3_5_SALT"
# design_dev streams: the protocol salts only 20-49. design_dev uses the same SHA-256 stream
# formula with this public label in place of the salt. It is explicit, separates the streams,
# and is never the twin's default noise_seed.
DESIGN_DEV_PUBLIC_LABEL = "mic-3-5-phase2-design-dev-public-v1"
# Test-only registry. It is disjoint from 0-49, refused by the production gate, and accepted
# only by a worker started in a fixture mode.
FIXTURE_SPLIT = "fixture"
FIXTURE_SEEDS = range(900000, 900010)
FIXTURE_PUBLIC_LABEL = "mic-3-5-phase2-fixture-public-v1"

CONDITIONS: dict[str, dict[str, Any]] = {
    "noisy": {"noise_scale": 1.0, "tau_z_s": 0.015, "drift": (0.0, 0.0, 0.0)},
    "clean": {"noise_scale": 0.0, "tau_z_s": 0.015, "drift": (0.0, 0.0, 0.0)},
    "drift_lag": {"noise_scale": 1.0, "tau_z_s": 0.030, "drift": (0.003, 0.0, 0.0)},
}

# Strict JSON bounds
MAX_LINE_BYTES = 1 << 20
MAX_BATCH_POINTS = PAID_STEPS
MAX_INT_DIGITS = 20
MAX_JSON_DEPTH = 5
MAX_FILE_JSON_DEPTH = 10  # ledger, freeze manifest and masked-HDF5 manifest files

# Restart ledger stages, in their only allowed order.
STAGES = (
    "p2_iso_artifacts_pinned",
    "p2_iso_tests_passed",
    "stop_h1_human_seal",
    "design_dev_frozen",
    "calibration_locked",
    "internal_holdback_done",
    "phase2_fresh_tiles_done",
)
NEXT_ACTIONS = {
    "p2_iso_artifacts_pinned": "Run `scripts/afm_3_5_phase2_iso.py init` (pins mask, masked HDF5 manifest, split manifests).",
    "p2_iso_tests_passed": "Run `scripts/afm_3_5_phase2_iso.py record-tests` (isolation tests must exit 0).",
    "stop_h1_human_seal": "STOP-H1: a human provisions MIC_3_5_SALT outside tracked files and runs `seal`.",
    # C-1: the stage id is kept as a legacy compatibility key. Under the C-1 amendment the same stage may
    # instead be recorded by the Controller via `council-seal` (sealed_by=controller_council_c1).
    "design_dev_frozen": "Develop on design_dev 10-19 only, then record the design freeze.",
    "calibration_locked": "Open calibration_dev 20-29 once and lock c.",
    "internal_holdback_done": "Evaluate internal_holdback 30-49 once per frozen arm.",
    "phase2_fresh_tiles_done": "Run the single phase2_fresh_tiles evaluation pass per frozen arm.",
}
# Only these stages have evidence validators. Later stages stay disabled (fail closed) and are refused
# both when appended and when found in a ledger.
SUPPORTED_STAGES = STAGES[:3]
LEGACY_LEDGER_SCHEMA = "mic_3_5_phase2_ledger/1"
LEDGER_SCHEMA = "mic_3_5_phase2_ledger/2"
LEGACY_FREEZE_SCHEMA = "mic_3_5_phase2_freeze/1"
FREEZE_SCHEMA = "mic_3_5_phase2_freeze/2"
TESTS_EVIDENCE_SCHEMA = "mic_3_5_phase2_tests_evidence/1"
RECEIPT_V3_SCHEMA = "mic_3_5_stop_h1_receipt/3"
MASKED_MANIFEST_SCHEMA = "mic_3_5_phase2_masked_h5/1"
SPLIT_MANIFEST_SCHEMA = "mic_3_5_phase2_split/1"
SALT_FORMULA = 'seed_u64 = int.from_bytes(SHA-256(f"{MIC_3_5_SALT}:{split}:{case_seed}:{stream}").digest()[:8], "big")'
JST = _dt.timezone(_dt.timedelta(hours=9))


class GuardViolation(ValueError):
    """A Phase-2 isolation boundary was violated. The caller must fail closed."""


class LedgerError(RuntimeError):
    """The restart ledger, freeze manifest or a pinned artifact failed verification."""


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------

def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def git_blob_sha1(path: str | Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite_number(v: Any) -> bool:
    return _is_number(v) and math.isfinite(float(v))


# ---------------------------------------------------------------------------
# Boundary 6: mesh geometry and dual-set tile guard
# ---------------------------------------------------------------------------

def tile_centers(indices: Sequence[float]) -> np.ndarray:
    coords = [1.0 + idx * MESH_STEP_A for idx in indices]
    return np.array([(x, y) for y in coords for x in coords], dtype=float)


def all_tile_centers() -> np.ndarray:
    """All 32 centers: phase1_dev_tiles (16) followed by phase2_fresh_tiles (16)."""
    return np.vstack([tile_centers(PHASE1_TILE_INDICES), tile_centers(PHASE2_TILE_INDICES)])


def min_linf_to_centers(x_a: float, y_a: float, centers: np.ndarray | None = None) -> float:
    c = all_tile_centers() if centers is None else centers
    return float(np.min(np.maximum(np.abs(c[:, 0] - x_a), np.abs(c[:, 1] - y_a))))


def mesh_index(value: float) -> int:
    """Return the index of an exact mesh coordinate, or raise. Matching is bitwise; no tolerance."""
    hits = np.nonzero(MESH_AXIS_A == float(value))[0]
    if len(hits) != 1:
        raise GuardViolation("real-data command is not an exact 43x43 mesh node")
    return int(hits[0])


def check_finite_command(x: Any, y: Any, z: Any, dwell: Any | None = None) -> tuple[float, ...]:
    """Boundary 4: finite and in-bounds checks before any distance computation."""
    vals = (x, y, z) if dwell is None else (x, y, z, dwell)
    if not all(_finite_number(v) for v in vals):
        raise GuardViolation("non-finite or non-numeric coordinate or dwell")
    fx, fy, fz = float(x), float(y), float(z)
    if not (XY_BOUNDS_A[0] <= fx <= XY_BOUNDS_A[1] and XY_BOUNDS_A[0] <= fy <= XY_BOUNDS_A[1]
            and Z_BOUNDS_A[0] <= fz <= Z_BOUNDS_A[1]):
        raise GuardViolation("coordinate outside public bounds")
    if dwell is None:
        return fx, fy, fz
    fd = float(dwell)
    if not fd > 0.0:
        raise GuardViolation("dwell must be positive")
    return fx, fy, fz, fd


def assert_real_xy_allowed(x: float, y: float) -> float:
    """Boundary 6: exact mesh node and min L-inf >= 17.9/84 - 1e-12 A to all 32 centers."""
    mesh_index(x)
    mesh_index(y)
    d = min_linf_to_centers(x, y)
    if not d >= MIN_LINF_A:
        raise GuardViolation("real-data command inside the dual-set tile guard")
    return d


def verify_full_mesh() -> dict[str, Any]:
    """Check all 1,849 mesh nodes against both tile sets."""
    gx, gy = np.meshgrid(MESH_AXIS_A, MESH_AXIS_A, indexing="xy")
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    c = all_tile_centers()
    linf = np.max(np.abs(pts[:, None, :] - c[None, :, :]), axis=2)
    per_node = linf.min(axis=1)
    return {
        "n_nodes": int(len(pts)),
        "n_allowed": int(np.sum(per_node >= MIN_LINF_A)),
        "min_linf_a": float(per_node.min()),
        "threshold_a": MIN_LINF_A,
        "exact_ratio_a": 17.9 / 84.0,
        "n_centers": int(len(c)),
        "phase1_phase2_min_center_sep_a": float(
            np.min(np.max(np.abs(tile_centers(PHASE1_TILE_INDICES)[:, None, :]
                                 - tile_centers(PHASE2_TILE_INDICES)[None, :, :]), axis=2))
        ),
        "anchor_is_mesh_node": bool(np.any(MESH_AXIS_A == ANCHOR_XYZ[0])),
    }


# ---------------------------------------------------------------------------
# Boundary 2: seed gate, explicit streams and policy environment
# ---------------------------------------------------------------------------

def check_seed(split: Any, case_seed: Any, *, fixture: bool = False) -> tuple[str, int]:
    """Explicit allow/deny gate. Production refuses 0-9, negative, unregistered and >= 50 seeds."""
    if not isinstance(split, str) or isinstance(case_seed, bool) or not isinstance(case_seed, int):
        raise GuardViolation("split must be a string and case_seed a plain integer")
    if case_seed < 0:
        raise GuardViolation("negative case_seed refused")
    if fixture:
        if split != FIXTURE_SPLIT or case_seed not in FIXTURE_SEEDS:
            raise GuardViolation("fixture worker accepts only the fixture registry")
        return split, case_seed
    if case_seed in BASELINE_EXPOSED_SEEDS:
        raise GuardViolation("baseline-exposed seed 0-9 refused")
    if split not in SPLITS:
        raise GuardViolation("unregistered split refused")
    if case_seed not in SPLITS[split]:
        raise GuardViolation("case_seed not registered for this split (>= 50 needs a dated B-2 amendment)")
    return split, case_seed


def derive_stream_seed(secret_or_label: str, split: str, case_seed: int, stream: str) -> int:
    """seed_u64 = int.from_bytes(SHA-256(f"{salt}:{split}:{case_seed}:{stream}").digest()[:8], "big")."""
    if not isinstance(secret_or_label, str) or not secret_or_label:
        raise GuardViolation("stream derivation needs a non-empty salt or public label")
    if stream not in STREAMS:
        raise GuardViolation("stream must be 'truth' or 'noise'")
    digest = hashlib.sha256(f"{secret_or_label}:{split}:{case_seed}:{stream}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# MF3: the human-provisioned salt must be lowercase hex, 64-128 characters (32-64 random bytes).
# The value is never printed, logged, committed or compared except as a SHA-256 commitment.
SALT_FORMAT_DOC = "lowercase hex, 64-128 characters (32-64 random bytes)"
_SALT_RE = re.compile(r"[0-9a-f]{64,128}")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_SEAL_EVIDENCE_KEYS = {"salt_commitment_sha256", "salt_format", "split_manifest_sha256", "sealed_by",
                       "operator_confirmation"}
# C-1 (2026-12-16): Controller-provisioned, Worker-isolated salt (not human-adversarial).
COUNCIL_SEALED_BY = "controller_council_c1"
_COUNCIL_SEAL_EVIDENCE_KEYS = _SEAL_EVIDENCE_KEYS | {"human_adversarial", "authorization_ref", "amendment_sha256"}
MAX_AUTHORIZATION_REF_CHARS = 256


def validate_salt_format(salt: Any) -> None:
    if not isinstance(salt, str) or _SALT_RE.fullmatch(salt) is None:
        raise GuardViolation(f"salt must be {SALT_FORMAT_DOC} (value not shown)")


def salt_commitment(salt: str) -> str:
    """SHA-256 commitment of a format-valid salt (hex digest). The salt itself is never returned."""
    validate_salt_format(salt)
    return hashlib.sha256(salt.encode("ascii")).hexdigest()


def expected_seal_phrase(freeze_manifest_sha256: str) -> str:
    """The exact confirmation the human operator types at STOP-H1. It is bound to the freeze SHA-256."""
    if not isinstance(freeze_manifest_sha256, str) or not _HEX64_RE.fullmatch(freeze_manifest_sha256):
        raise LedgerError("freeze manifest SHA-256 malformed")
    return f"SEAL STOP-H1 {freeze_manifest_sha256[:12]}"


def expected_council_seal_phrase(freeze_manifest_sha256: str) -> str:
    """C-1: the exact confirmation the Controller passes to `council-seal`, bound to the freeze SHA-256."""
    if not isinstance(freeze_manifest_sha256, str) or not _HEX64_RE.fullmatch(freeze_manifest_sha256):
        raise LedgerError("freeze manifest SHA-256 malformed")
    return f"COUNCIL SEAL C-1 {freeze_manifest_sha256[:12]}"


def validate_authorization_ref(ref: Any) -> str:
    if not (isinstance(ref, str) and ref and ref == ref.strip() and ref.isprintable()
            and len(ref) <= MAX_AUTHORIZATION_REF_CHARS):
        raise LedgerError("council seal authorization_ref must be a non-empty printable single-line string")
    return ref


def verify_seal_evidence(evidence: Any, freeze_split_manifests: Mapping[str, str],
                         freeze_manifest_sha256: str, *, repo_root: Path | None = None) -> dict[str, Any]:
    """MF1: the sealed commitment and split commitments must be well formed and match the freeze.

    A null or partial seal is never accepted. Exactly one of two schemas is accepted (fail closed):
    the unchanged human schema (sealed_by=human_operator, phrase SEAL STOP-H1 ...), or the C-1 council
    schema (sealed_by=controller_council_c1, phrase COUNCIL SEAL C-1 ..., human_adversarial literally
    False, a non-empty authorization_ref and an amendment_sha256 equal to the amendment file on disk).
    The operator confirmation must equal the phrase bound to this ledger's freeze manifest SHA-256.
    """
    if not isinstance(evidence, dict):
        raise LedgerError("seal evidence schema mismatch")
    keys = set(evidence)
    if keys == _SEAL_EVIDENCE_KEYS:
        sealed_by, phrase = "human_operator", expected_seal_phrase(freeze_manifest_sha256)
    elif keys == _COUNCIL_SEAL_EVIDENCE_KEYS:
        sealed_by, phrase = COUNCIL_SEALED_BY, expected_council_seal_phrase(freeze_manifest_sha256)
    else:
        raise LedgerError("seal evidence schema mismatch")
    if not (isinstance(evidence["operator_confirmation"], str)
            and hmac.compare_digest(evidence["operator_confirmation"].encode("utf-8"), phrase.encode("utf-8"))):
        raise LedgerError("seal operator_confirmation differs from the phrase bound to the freeze manifest")
    if not isinstance(evidence["salt_commitment_sha256"], str) or not _HEX64_RE.fullmatch(evidence["salt_commitment_sha256"]):
        raise LedgerError("seal commitment is not a SHA-256 hex digest")
    if evidence["salt_format"] != SALT_FORMAT_DOC or evidence["sealed_by"] != sealed_by:
        raise LedgerError("seal evidence format or operator mismatch")
    if sealed_by == COUNCIL_SEALED_BY:
        if evidence["human_adversarial"] is not False:
            raise LedgerError("council seal must record human_adversarial = false")
        validate_authorization_ref(evidence["authorization_ref"])
        try:
            live = sha256_file(Path(REPO_ROOT if repo_root is None else repo_root) / REL_COUNCIL_AMENDMENT)
        except OSError:
            raise LedgerError("council seal amendment missing on disk (fails closed)") from None
        if not (isinstance(evidence["amendment_sha256"], str) and _HEX64_RE.fullmatch(evidence["amendment_sha256"])
                and hmac.compare_digest(evidence["amendment_sha256"], live)):
            raise LedgerError("council seal amendment_sha256 differs from the amendment on disk")
    sealed = evidence["split_manifest_sha256"]
    if not isinstance(sealed, dict) or set(sealed) != set(SPLITS) or set(freeze_split_manifests) != set(SPLITS):
        raise LedgerError("sealed split commitments incomplete")
    for split in SPLITS:
        current = sha256_json(split_manifest(split))
        if not (isinstance(sealed[split], str) and _HEX64_RE.fullmatch(sealed[split])
                and hmac.compare_digest(sealed[split], current)
                and isinstance(freeze_split_manifests[split], str) and freeze_split_manifests[split] == current):
            raise LedgerError("sealed split commitment differs from the current split manifest")
    return evidence


def authorize_salted_key(seal_evidence: Mapping[str, Any] | None, split: str, salt: str | None) -> str:
    """MF1: compare SHA-256(runtime salt) to the sealed commitment in constant time before any use."""
    if split not in SALTED_SPLITS:
        raise GuardViolation("not a salted split")
    if seal_evidence is None:
        raise GuardViolation("salted split requires the STOP-H1 seal (fail closed)")
    if salt is None:
        raise GuardViolation("salted split requires the provisioned salt inside the evaluator (fail closed)")
    if not hmac.compare_digest(salt_commitment(salt), str(seal_evidence["salt_commitment_sha256"])):
        raise GuardViolation("runtime salt does not match the sealed commitment")
    if not hmac.compare_digest(sha256_json(split_manifest(split)), str(seal_evidence["split_manifest_sha256"][split])):
        raise GuardViolation("split manifest differs from the sealed commitment")
    return salt


def _stream_key(split: str, *, salt: str | None = None, seal_evidence: Mapping[str, Any] | None = None) -> str:
    if split == FIXTURE_SPLIT:
        return FIXTURE_PUBLIC_LABEL
    if split == "design_dev":
        return DESIGN_DEV_PUBLIC_LABEL
    if split in SALTED_SPLITS:
        return authorize_salted_key(seal_evidence, split, salt)
    raise GuardViolation("no stream key for split")


def is_secret_env_key(key: str) -> bool:
    return "SALT" in key.upper()


def policy_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment with every salt-like variable removed."""
    src = os.environ if environ is None else environ
    return {k: v for k, v in src.items() if not is_secret_env_key(k)}


def evaluator_env() -> dict[str, str]:
    """Minimal evaluator environment. It never contains a salt (MF4: see EvaluatorClient)."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HDF5_USE_FILE_LOCKING": "FALSE",
    }


def take_salt(environ: dict[str, str] | None = None, name: str = SALT_ENV) -> str | None:
    """Pop a salt variable from a launcher environment so policy code cannot read it afterwards."""
    env = os.environ if environ is None else environ
    return env.pop(name, None)


def assert_env_salt_free(environ: Mapping[str, str]) -> None:
    if any(is_secret_env_key(k) for k in environ):
        raise GuardViolation("fixture workers must never see a salt-like variable")


def split_manifest(split: str) -> dict[str, Any]:
    """Public per-split manifest. It holds no salt and no derived seed."""
    if split not in SPLITS:
        raise GuardViolation("unknown split")
    return {
        "schema": SPLIT_MANIFEST_SCHEMA,
        "split": split,
        "case_seeds": list(SPLITS[split]),
        "streams": list(STREAMS),
        "salted": split in SALTED_SPLITS,
        "derivation": SALT_FORMULA if split in SALTED_SPLITS
        else SALT_FORMULA.replace("{MIC_3_5_SALT}", DESIGN_DEV_PUBLIC_LABEL),
        "denied": {"baseline_exposed": [0, 9], "negative": True, "min_unregistered": 50},
    }


# ---------------------------------------------------------------------------
# Boundary 1: strict bounded JSON lines
# ---------------------------------------------------------------------------

def _reject_constant(token: str) -> Any:
    raise GuardViolation(f"non-finite JSON constant {token!r} refused")


def _parse_float(text: str) -> float:
    val = float(text)
    if not math.isfinite(val):
        raise GuardViolation("non-finite JSON number refused")
    return val


def _parse_int(text: str) -> int:
    if len(text.lstrip("-")) > MAX_INT_DIGITS:
        raise GuardViolation("oversized JSON integer refused")
    return int(text)


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise GuardViolation(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _depth(obj: Any, level: int = 1) -> int:
    if isinstance(obj, dict):
        return max([level] + [_depth(v, level + 1) for v in obj.values()])
    if isinstance(obj, list):
        return max([level] + [_depth(v, level + 1) for v in obj])
    return level


def strict_loads(line: str | bytes, *, max_depth: int = MAX_JSON_DEPTH) -> Any:
    raw = line.encode("utf-8") if isinstance(line, str) else bytes(line)
    if len(raw) > MAX_LINE_BYTES:
        raise GuardViolation("JSON line exceeds size bound")
    try:
        obj = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_constant,
            parse_float=_parse_float,
            parse_int=_parse_int,
            object_pairs_hook=_no_duplicates,
        )
    except GuardViolation:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError) as exc:
        raise GuardViolation(f"malformed JSON line: {type(exc).__name__}") from None
    try:
        too_deep = _depth(obj) > max_depth
    except RecursionError:
        too_deep = True
    if too_deep:
        raise GuardViolation("JSON nesting exceeds bound")
    return obj


def strict_dumps(obj: Any) -> str:
    text = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    if len(text.encode("utf-8")) > MAX_LINE_BYTES:
        raise GuardViolation("JSON line exceeds size bound")
    return text


def _exact_keys(obj: Any, required: set[str], what: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise GuardViolation(f"{what} must be a JSON object")
    keys = set(obj)
    if keys != required:
        extra = sorted(keys - required)
        missing = sorted(required - keys)
        raise GuardViolation(f"{what} fields mismatch (unknown={extra}, missing={missing})")
    return obj


def validate_request(obj: Any, mode: str) -> dict[str, Any]:
    """Validate a policy -> evaluator request against the exact schema for this worker mode."""
    if not isinstance(obj, dict) or not isinstance(obj.get("cmd"), str):
        raise GuardViolation("request must be an object with a string cmd")
    cmd = obj["cmd"]
    synthetic = mode in ("synthetic", "fixture")
    if cmd == "reset":
        keys = {"cmd", "x", "y", "z"} | ({"split", "case_seed", "condition"} if synthetic else set())
        _exact_keys(obj, keys, "reset request")
        if synthetic and not isinstance(obj["condition"], str):
            raise GuardViolation("condition must be a string")
    elif cmd == "measure_batch":
        _exact_keys(obj, {"cmd", "points"}, "measure_batch request")
        pts = obj["points"]
        if not isinstance(pts, list) or not 1 <= len(pts) <= MAX_BATCH_POINTS:
            raise GuardViolation("points must be a list of 1..256 entries")
        for p in pts:
            if not isinstance(p, list) or len(p) != 4:
                raise GuardViolation("each point must be [x, y, z, dwell_s]")
    elif cmd == "close":
        _exact_keys(obj, {"cmd"}, "close request")
    else:
        raise GuardViolation("unknown cmd")
    return obj


def sanitize_observation(record: Mapping[str, Any]) -> dict[str, float | int]:
    """Strip upstream-only fields, then require exactly the public, finite fields."""
    if not isinstance(record, Mapping):
        raise GuardViolation("observation must be a mapping")
    pub = {k: v for k, v in record.items() if k not in STRIPPED_UPSTREAM_FIELDS}
    return validate_observation(pub)


def validate_observation(obj: Any) -> dict[str, float | int]:
    _exact_keys(obj, set(PUBLIC_OBS_FIELDS), "observation")
    out: dict[str, float | int] = {}
    for k in PUBLIC_OBS_FIELDS:
        v = obj[k]
        if not _finite_number(v):
            raise GuardViolation(f"non-finite or non-numeric observation field {k}")
        out[k] = int(v) if k == "measurement_index" else float(v)
    if isinstance(obj["measurement_index"], float) and not float(obj["measurement_index"]).is_integer():
        raise GuardViolation("measurement_index must be integral")
    return out


def validate_response(obj: Any, cmd: str) -> dict[str, Any]:
    """Validate an evaluator -> policy response. Unknown fields are refused."""
    if not isinstance(obj, dict) or obj.get("ok") not in (True, False):
        raise GuardViolation("response must be an object with boolean ok")
    if obj["ok"] is False:
        _exact_keys(obj, {"ok", "error"}, "error response")
        if not isinstance(obj["error"], str) or len(obj["error"]) > 500:
            raise GuardViolation("error must be a short string")
        return obj
    if cmd == "hello":
        _exact_keys(obj, {"ok", "public"}, "hello response")
        validate_public_info(obj["public"])
    elif cmd == "reset":
        _exact_keys(obj, {"ok", "obs"}, "reset response")
        validate_observation(obj["obs"])
    elif cmd == "measure_batch":
        _exact_keys(obj, {"ok", "obs_list", "elapsed_time_s", "measurement_count"}, "measure_batch response")
        if not isinstance(obj["obs_list"], list) or len(obj["obs_list"]) > MAX_BATCH_POINTS:
            raise GuardViolation("obs_list bound")
        for o in obj["obs_list"]:
            validate_observation(o)
        mc = obj["measurement_count"]
        if not _finite_number(obj["elapsed_time_s"]) or isinstance(mc, bool) or not isinstance(mc, int):
            raise GuardViolation("bad elapsed_time_s or measurement_count")
    elif cmd == "close":
        _exact_keys(obj, {"ok", "ledger"}, "close response")
        validate_episode_summary(obj["ledger"])
    else:
        raise GuardViolation("unknown response kind")
    return obj


_PUBLIC_INFO_KEYS = {"mode", "xy_bounds_a", "z_bounds_a", "calibration", "anchor_xyz_a", "step_dwell_s",
                     "paid_steps", "total_dwell_s", "mesh_axis_n", "conditions"}


def public_info(mode: str) -> dict[str, Any]:
    return {
        "mode": mode,
        "xy_bounds_a": list(XY_BOUNDS_A),
        "z_bounds_a": list(Z_BOUNDS_A),
        "calibration": dict(PUBLIC_CALIBRATION),
        "anchor_xyz_a": list(ANCHOR_XYZ),
        "step_dwell_s": STEP_DWELL_S,
        "paid_steps": PAID_STEPS,
        "total_dwell_s": TOTAL_DWELL_S,
        "mesh_axis_n": int(len(MESH_AXIS_A)),
        "conditions": sorted(CONDITIONS) if mode in ("synthetic", "fixture") else [],
    }


def validate_public_info(obj: Any) -> dict[str, Any]:
    _exact_keys(obj, _PUBLIC_INFO_KEYS, "public info")
    if obj["calibration"] != PUBLIC_CALIBRATION:
        raise GuardViolation("public calibration mismatch")
    return obj


_SUMMARY_KEYS = {"resets", "paid_steps", "cumulative_dwell_s", "complete", "poisoned", "violations"}


def validate_episode_summary(obj: Any) -> dict[str, Any]:
    _exact_keys(obj, _SUMMARY_KEYS, "episode summary")
    if not isinstance(obj["violations"], list) or len(obj["violations"]) > 32:
        raise GuardViolation("violations bound")
    return obj


# ---------------------------------------------------------------------------
# Boundary 5: per-episode ledger
# ---------------------------------------------------------------------------

@dataclass
class EpisodeLedger:
    """Single unpaid reset, exactly 256 paid 50 ms steps, cumulative 12.8 s. Violations poison it."""

    resets: int = 0
    dwells: list[float] = field(default_factory=list)
    poisoned: bool = False
    violations: list[str] = field(default_factory=list)

    def _fail(self, msg: str) -> None:
        self.poisoned = True
        if len(self.violations) < 32:
            self.violations.append(msg)
        raise GuardViolation(msg)

    def on_reset(self, x: float, y: float, z: float) -> None:
        if self.resets >= 1:
            self._fail("extra reset refused (exactly one unpaid anchor reset per episode)")
        if (x, y, z) != ANCHOR_XYZ:
            self._fail("reset must be exactly at the anchor (9.95, 9.95, 29.0) A")
        self.resets = 1

    def on_measure(self, dwell_s: float) -> None:
        if self.poisoned:
            raise GuardViolation("episode poisoned by an earlier violation; close it")
        if self.resets != 1:
            self._fail("measure before reset")
        if len(self.dwells) >= PAID_STEPS:
            self._fail("paid step beyond 256 refused")
        if not abs(dwell_s - STEP_DWELL_S) <= DWELL_TOL_S:
            self._fail("per-step dwell must be 0.05 s within 1e-9 s")
        self.dwells.append(float(dwell_s))

    def summary(self) -> dict[str, Any]:
        total = math.fsum(self.dwells)
        complete = (not self.poisoned and self.resets == 1 and len(self.dwells) == PAID_STEPS
                    and abs(total - TOTAL_DWELL_S) <= TOTAL_TOL_S)
        return {
            "resets": self.resets,
            "paid_steps": len(self.dwells),
            "cumulative_dwell_s": total,
            "complete": bool(complete),
            "poisoned": bool(self.poisoned),
            "violations": list(self.violations),
        }


# ---------------------------------------------------------------------------
# Boundary 3: empirical noise CSV
# ---------------------------------------------------------------------------

def verify_noise_csv(path: str | Path | None) -> Path:
    if path is None:
        raise GuardViolation("noise CSV path required for noisy/drift_lag (no silent fallback)")
    p = Path(path)
    if not p.is_file():
        raise GuardViolation("noise CSV missing (no silent fallback)")
    if sha256_file(p) != NOISE_CSV_SHA256:
        raise GuardViolation("noise CSV SHA-256 mismatch")
    return p


def require_empirical_noise(twin: SyntheticAFMTwin) -> None:
    if twin.noise_source != "empirical_csv":
        raise GuardViolation("twin.noise_source must be 'empirical_csv'")


def build_synthetic_twin(
    truth_seed: int,
    noise_seed: int,
    condition: str,
    noise_csv: str | Path | None,
) -> SyntheticAFMTwin:
    """Build the twin with explicit truth and noise streams. The default noise_seed is never used."""
    assert truth_seed is not None and noise_seed is not None, "explicit truth and noise streams required"
    if not (isinstance(truth_seed, int) and isinstance(noise_seed, int)) or isinstance(noise_seed, bool):
        raise GuardViolation("stream seeds must be integers")
    if condition not in CONDITIONS:
        raise GuardViolation("unknown condition")
    cond = CONDITIONS[condition]
    noisy = cond["noise_scale"] > 0.0
    csv_path = verify_noise_csv(noise_csv) if noisy else (Path(noise_csv) if noise_csv else None)
    if noisy is False and csv_path is not None and sha256_file(csv_path) != NOISE_CSV_SHA256:
        raise GuardViolation("noise CSV SHA-256 mismatch")
    truth = make_synthetic_truth(truth_seed, bulk_p=1)
    twin = SyntheticAFMTwin(
        truth,
        params=ProbeDynamicsParams(tau_z_s=float(cond["tau_z_s"])),
        noise_scale=float(cond["noise_scale"]),
        noise_seed=int(noise_seed),
        noise_csv_path=csv_path,
        drift_velocity_a_per_s=tuple(cond["drift"]),
    )
    assert twin._noise_seed == int(noise_seed)  # never the default seed * 10007 + 31
    if noisy:
        require_empirical_noise(twin)
    return twin


# ---------------------------------------------------------------------------
# Restart ledger, freeze manifest and stage locks
# ---------------------------------------------------------------------------

def now_jst() -> str:
    return _dt.datetime.now(JST).replace(microsecond=0).isoformat()


def _entry_hash(entry: Mapping[str, Any]) -> str:
    return sha256_json({k: v for k, v in entry.items() if k != "entry_sha256"})


_ENTRY_KEYS = {"index", "stage", "completed_at_jst", "evidence", "prev_entry_sha256", "entry_sha256"}
_LEDGER_KEYS = {"schema", "freeze_manifest_sha256", "entries", "completed_gates", "next_stage", "next_action"}


def next_stage_after(completed: Sequence[str]) -> str | None:
    return STAGES[len(completed)] if len(completed) < len(STAGES) else None


def new_ledger(freeze_manifest_sha256: str, evidence: Mapping[str, Any]) -> dict[str, Any]:
    ledger = {"schema": LEDGER_SCHEMA, "freeze_manifest_sha256": freeze_manifest_sha256, "entries": []}
    return append_stage(ledger, STAGES[0], dict(evidence))


def append_stage(ledger: dict[str, Any], stage: str, evidence: Mapping[str, Any]) -> dict[str, Any]:
    entries = list(ledger["entries"])
    completed = [e["stage"] for e in entries]
    expected = next_stage_after(completed)
    if stage != expected:
        raise LedgerError(f"stage {stage!r} out of order (next allowed: {expected!r})")
    if stage not in SUPPORTED_STAGES:
        raise LedgerError(f"stage {stage!r} is disabled (no reviewed evidence validator yet; fail closed)")
    if not isinstance(evidence, Mapping):
        raise LedgerError("stage evidence must be an object (null evidence refused)")
    prev = entries[-1]["entry_sha256"] if entries else "0" * 64
    entry = {
        "index": len(entries),
        "stage": stage,
        "completed_at_jst": now_jst(),
        "evidence": dict(evidence),
        "prev_entry_sha256": prev,
    }
    entry["entry_sha256"] = _entry_hash(entry)
    entries.append(entry)
    done = [e["stage"] for e in entries]
    nxt = next_stage_after(done)
    return {
        "schema": LEDGER_SCHEMA,
        "freeze_manifest_sha256": ledger["freeze_manifest_sha256"],
        "entries": entries,
        "completed_gates": done,
        "next_stage": nxt,
        "next_action": NEXT_ACTIONS[nxt] if nxt else "All Phase-2 stages complete.",
    }


def verify_ledger_structure(ledger: Any, *, schema: str = LEDGER_SCHEMA) -> list[str]:
    """Verify schema, hash chain, stage order and derived fields. Returns the completed stages.

    Structure only: per-stage evidence is validated by ``verify_state`` (v2) against the freeze.
    """
    if not isinstance(ledger, dict) or set(ledger) != _LEDGER_KEYS or ledger["schema"] != schema:
        raise LedgerError("ledger schema mismatch")
    entries = ledger["entries"]
    if not isinstance(entries, list) or not entries:
        raise LedgerError("ledger has no entries")
    if not (isinstance(ledger["freeze_manifest_sha256"], str) and _HEX64_RE.fullmatch(ledger["freeze_manifest_sha256"])):
        raise LedgerError("ledger freeze manifest pin malformed")
    prev = "0" * 64
    done: list[str] = []
    for i, e in enumerate(entries):
        if not isinstance(e, dict) or set(e) != _ENTRY_KEYS:
            raise LedgerError("ledger entry schema mismatch")
        if i >= len(STAGES) or type(e["index"]) is not int or e["index"] != i or e["stage"] != STAGES[i]:
            raise LedgerError("ledger stage order mismatch")
        if not isinstance(e["evidence"], dict):
            raise LedgerError(f"ledger stage {e['stage']!r} has null or non-object evidence")
        if e["prev_entry_sha256"] != prev or _entry_hash(e) != e["entry_sha256"]:
            raise LedgerError("ledger hash chain broken (tampered or reordered)")
        prev = e["entry_sha256"]
        done.append(e["stage"])
    if entries[0]["evidence"].get("freeze_manifest_sha256") != ledger["freeze_manifest_sha256"]:
        raise LedgerError("freeze manifest pin differs from the first entry (pins are immutable)")
    nxt = next_stage_after(done)
    if ledger["completed_gates"] != done or ledger["next_stage"] != nxt:
        raise LedgerError("completed_gates/next_stage inconsistent with entries")
    if ledger["next_action"] != (NEXT_ACTIONS[nxt] if nxt else "All Phase-2 stages complete."):
        raise LedgerError("next_action inconsistent with entries")
    return done


def load_ledger(path: str | Path, *, schema: str = LEDGER_SCHEMA) -> dict[str, Any]:
    try:
        obj = strict_loads(Path(path).read_bytes(), max_depth=MAX_FILE_JSON_DEPTH)
    except (OSError, GuardViolation) as exc:
        raise LedgerError(f"cannot load ledger: {exc}") from None
    verify_ledger_structure(obj, schema=schema)
    return obj


def _load_json_file(path: Path, what: str) -> Any:
    try:
        return strict_loads(Path(path).read_bytes(), max_depth=MAX_FILE_JSON_DEPTH)
    except (OSError, GuardViolation) as exc:
        raise LedgerError(f"cannot load {what}: {exc}") from None


def write_json_new(path: str | Path, obj: Any, *, overwrite: bool = False) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=1, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    if p.exists() and not overwrite:
        raise LedgerError(f"refusing to overwrite immutable file {p.name}")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, p)
    return hashlib.sha256(data).hexdigest()


_FREEZE_KEYS_V1 = {"schema", "protocol", "study_card", "baseline", "evaluator_module", "isolation_tests", "cli",
                   "resolution", "sources", "artifacts", "split_manifests", "mesh_guard", "drift_real_a_per_s"}
_FREEZE_KEYS_V2 = _FREEZE_KEYS_V1 | {"test_collection", "predecessor"}


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and _HEX64_RE.fullmatch(v) is not None


def verify_freeze_manifest(
    runs_dir: Path,
    ledger: Mapping[str, Any],
    *,
    deep: bool = False,
    name: str = FREEZE_MANIFEST_NAME,
    schema: str = FREEZE_SCHEMA,
) -> dict[str, Any]:
    """Recompute every pin the freeze manifest names. Any mismatch raises LedgerError."""
    fm_path = runs_dir / name
    if not fm_path.is_file() or sha256_file(fm_path) != ledger["freeze_manifest_sha256"]:
        raise LedgerError("freeze manifest missing or SHA-256 differs from the ledger pin")
    fm = _load_json_file(fm_path, "freeze manifest")
    keys = _FREEZE_KEYS_V2 if schema == FREEZE_SCHEMA else _FREEZE_KEYS_V1
    if not isinstance(fm, dict) or fm.get("schema") != schema or set(fm) != keys:
        raise LedgerError("freeze manifest schema mismatch")
    if schema == FREEZE_SCHEMA:
        tc = fm["test_collection"]
        if not isinstance(tc, dict) or set(tc) != {"sha256"} or not _is_hex64(tc["sha256"]):
            raise LedgerError("freeze manifest test_collection pin malformed")
    if not isinstance(fm["split_manifests"], dict) or set(fm["split_manifests"]) != set(SPLITS):
        raise LedgerError("freeze manifest split manifests incomplete")
    src = fm["sources"]
    if (src["copc_h5"]["sha256"] != COPC_H5_SHA256 or src["noise_csv"]["sha256"] != NOISE_CSV_SHA256
            or src["split_npz"]["sha256"] != SPLIT_NPZ_SHA256 or src["tipvoxel"]["commit"] != TIPVOXEL_COMMIT
            or fm["study_card"]["sha256"] != STUDY_CARD_SHA256 or fm["baseline"]["git_blob"] != BASELINE_GIT_BLOB):
        raise LedgerError("freeze manifest source pins differ from the frozen protocol pins")
    art = fm["artifacts"]
    data_dir = Path(art["data_dir"])
    checks = {
        "mask_npz": (data_dir / MASK_NPZ_NAME, art["mask_npz_sha256"]),
        "masked_manifest": (data_dir / MASKED_MANIFEST_NAME, art["masked_manifest_sha256"]),
    }
    for name, (p, want) in checks.items():
        if not p.is_file() or sha256_file(p) != want:
            raise LedgerError(f"pinned artifact {name} missing or changed")
    mm = _load_json_file(data_dir / MASKED_MANIFEST_NAME, "masked HDF5 manifest")
    if mm["mask_npz_sha256"] != art["mask_npz_sha256"] or mm["source_sha256"] != COPC_H5_SHA256:
        raise LedgerError("masked HDF5 manifest does not bind the pinned mask and source")
    h5 = data_dir / MASKED_H5_NAME
    if not h5.is_file() or h5.stat().st_size != mm["file_bytes"]:
        raise LedgerError("masked HDF5 missing or size changed")
    if deep and sha256_file(h5) != mm["file_sha256"]:
        raise LedgerError("masked HDF5 SHA-256 changed")
    for split, want in fm["split_manifests"].items():
        if sha256_json(split_manifest(split)) != want:
            raise LedgerError("split manifest changed")
    return fm


def build_freeze_manifest(
    repo_root: Path,
    sources: Mapping[str, Path],
    data_dir: Path,
    mask_npz_sha256: str,
    masked_manifest_sha256: str,
    mesh_summary: Mapping[str, Any],
    test_collection_sha256: str,
) -> dict[str, Any]:
    """Immutable v2 freeze manifest: frozen inputs, evaluator code, sources, pinned artifacts and the
    reviewed test-collection digest (``--expect-collection-sha256``). ``predecessor`` is null for init."""
    if not _is_hex64(test_collection_sha256):
        raise LedgerError("test collection digest must be a lowercase SHA-256 hex digest")

    def rel(r: str) -> dict[str, str]:
        return {"path": r, "sha256": sha256_file(repo_root / r)}

    return {
        "schema": FREEZE_SCHEMA,
        "protocol": rel(REL_PROTOCOL),
        "study_card": rel(REL_STUDY_CARD),
        "baseline": {"path": REL_BASELINE, "git_blob": git_blob_sha1(repo_root / REL_BASELINE)},
        "evaluator_module": rel(REL_MODULE),
        "isolation_tests": rel(REL_TESTS),
        "cli": rel(REL_CLI),
        "resolution": rel(resolution_rel_path(repo_root)),
        "sources": {
            "copc_h5": {"sha256": sha256_file(sources["copc_h5"]), "bytes": sources["copc_h5"].stat().st_size},
            "noise_csv": {"sha256": sha256_file(sources["noise_csv"])},
            "split_npz": {"sha256": sha256_file(sources["split_npz"])},
            "tipvoxel": {"commit": _git(sources["tipvoxel"], "rev-parse", "HEAD")},
        },
        "artifacts": {
            "data_dir": str(Path(data_dir).resolve()),
            "mask_npz_sha256": mask_npz_sha256,
            "masked_manifest_sha256": masked_manifest_sha256,
        },
        "split_manifests": {s: sha256_json(split_manifest(s)) for s in SPLITS},
        "mesh_guard": dict(mesh_summary),
        "drift_real_a_per_s": list(REAL_DRIFT_A_PER_S),
        "test_collection": {"sha256": test_collection_sha256},
        "predecessor": None,
    }


def verify_code_pins(repo_root: Path, fm: Mapping[str, Any]) -> None:
    """Fail closed if the evaluator code, tests, CLI or frozen inputs changed after the freeze."""
    for key in ("protocol", "study_card", "evaluator_module", "isolation_tests", "cli", "resolution"):
        if sha256_file(repo_root / fm[key]["path"]) != fm[key]["sha256"]:
            raise LedgerError(f"{key} changed after the freeze")
    if git_blob_sha1(repo_root / REL_BASELINE) != BASELINE_GIT_BLOB:
        raise LedgerError("frozen baseline changed")


def stage_requirements(kind: str, split: str | None = None) -> tuple[str, str | None]:
    """(required completed stage, stage that must NOT be complete yet) for an access kind.

    SF2/SF3: only design_dev (after the STOP-H1 seal) is reachable. calibration_dev,
    internal_holdback, real-data sampling and the fresh-tile evaluation stay fail-closed until
    once-only open tracking and their stage records are implemented and reviewed.
    """
    if kind == "synthetic" and split == "design_dev":
        return "stop_h1_human_seal", None
    if kind == "synthetic" and split in ("calibration_dev", "internal_holdback"):
        raise GuardViolation(f"stage lock: {split} disabled until once-only tracking is implemented (fail closed)")
    if kind in ("real_sampling", "real_fresh_eval"):
        raise GuardViolation(f"stage lock: {kind} disabled until design freeze and once-only tracking are implemented")
    raise GuardViolation("no stage rule for this access")


def require_stage(completed: Sequence[str], kind: str, split: str | None = None) -> None:
    need, before = stage_requirements(kind, split)
    if need not in completed:
        raise GuardViolation(f"stage lock: {need} not complete")
    if before is not None and before in completed:
        raise GuardViolation(f"stage lock: {before} already complete (opened once only)")


# ---------------------------------------------------------------------------
# MF2: pinned production layout, reviewed artifact digests and restart verification
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
# Reviewed in S1 (two independent child init runs on the pinned sources, 2026-12-16).
REVIEWED_ARTIFACTS: dict[str, Any] = {
    "mask_npz_sha256": "bbe558b898c25d789679bf44ba1cb85c45a3c994740c061f329db1db5928946a",
    "masked_content_sha256": {
        "Current": "c9d5b50fdffaf83a83f5915b74997c1a7d181ba42f40c255a9e30bed335475ca",
        "FrequencyShift": "a1cc6fabe2deb8195140fe08b5d423615a1a654c65dd43cbbaa9261a63727455",
    },
    "masked_h5_file_sha256": "cb34babaf3d3dcfc2f8fb559177f0fa6e57d423faaf6a5eb457b3be0b33d1367",
}
REHEARSAL_PARENT = DEFAULT_RUNS_OUT
RESERVED_RUNS_ENTRIES = ("wheel_controller", ".git_sync.lock")


@dataclass(frozen=True)
class Layout:
    repo_root: Path
    source_root: Path
    runs_dir: Path
    data_dir: Path
    canonical: bool

    @property
    def ledger(self) -> Path:
        return self.runs_dir / LEDGER_NAME

    @property
    def freeze(self) -> Path:
        return self.runs_dir / FREEZE_MANIFEST_NAME

    @property
    def mask_npz(self) -> Path:
        return self.data_dir / MASK_NPZ_NAME

    @property
    def masked_h5(self) -> Path:
        return self.data_dir / MASKED_H5_NAME

    @property
    def masked_manifest(self) -> Path:
        return self.data_dir / MASKED_MANIFEST_NAME

    @property
    def noise_csv(self) -> Path:
        return self.source_root / REL_SRC_NOISE_CSV

    @property
    def split_npz(self) -> Path:
        return self.source_root / REL_SRC_SPLIT_NPZ

    @property
    def copc_h5(self) -> Path:
        return self.source_root / REL_SRC_H5

    @property
    def tipvoxel_dir(self) -> Path:
        return self.source_root / REL_SRC_TIPVOXEL


def production_layout(repo_root: Path = REPO_ROOT) -> Layout:
    """The only layout a production worker accepts: everything under this checkout's root."""
    root = Path(repo_root).resolve()
    return Layout(root, root, root / DEFAULT_RUNS_OUT, root / DEFAULT_DATA_OUT, True)


def rehearsal_layout(repo_root: Path, rehearsal_root: Path, source_root: Path) -> Layout:
    """Non-canonical rehearsal (child verification). Never accepted by a production worker."""
    root = Path(repo_root).resolve()
    reh = Path(rehearsal_root).resolve()
    parent = (root / REHEARSAL_PARENT).resolve()
    if reh == parent or parent not in reh.parents:
        raise LedgerError("rehearsal root must be a new subdirectory of runs/afm_3_5_phase2/")
    if reh.relative_to(parent).parts[0] in RESERVED_RUNS_ENTRIES:
        raise LedgerError("rehearsal root collides with a reserved runs/afm_3_5_phase2 entry")
    return Layout(root, Path(source_root).resolve(), reh / "runs", reh / "data", False)


def resolution_rel_path(repo_root: Path) -> str:
    for rel in (REL_RESOLUTION, REL_RESOLUTION_CHILD):
        if (Path(repo_root) / rel).is_file():
            return rel
    raise LedgerError("dated S1 resolution not found")


def _load_freeze_unverified(layout: Layout, ledger: Mapping[str, Any], name: str = FREEZE_MANIFEST_NAME) -> dict[str, Any]:
    path = layout.runs_dir / name
    if not path.is_file() or sha256_file(path) != ledger["freeze_manifest_sha256"]:
        raise LedgerError("freeze manifest missing or SHA-256 differs from the ledger pin")
    fm = _load_json_file(path, "freeze manifest")
    if not isinstance(fm, dict) or not isinstance(fm.get("artifacts"), dict) or not isinstance(fm["artifacts"].get("data_dir"), str):
        raise LedgerError("freeze manifest schema mismatch")
    return fm


def verify_reviewed_artifacts(layout: Layout, fm: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    art = fm["artifacts"]
    if not hmac.compare_digest(art["mask_npz_sha256"], expected["mask_npz_sha256"]):
        raise LedgerError("mask NPZ differs from the reviewed digest")
    mm = _load_json_file(layout.masked_manifest, "masked HDF5 manifest")
    for ch in CUBE_CHANNELS:
        if not hmac.compare_digest(mm["datasets"][ch]["content_sha256"], expected["masked_content_sha256"][ch]):
            raise LedgerError(f"masked {ch} content differs from the reviewed digest")
    if not hmac.compare_digest(mm["file_sha256"], expected["masked_h5_file_sha256"]):
        raise LedgerError("masked HDF5 file differs from the reviewed digest")


def seal_evidence_of(ledger: Mapping[str, Any]) -> dict[str, Any] | None:
    for e in ledger["entries"]:
        if e["stage"] == "stop_h1_human_seal":
            if not isinstance(e["evidence"], dict):
                raise LedgerError("null seal evidence refused")
            return e["evidence"]
    return None


# -- stage 1 evidence: p2_iso_artifacts_pinned ------------------------------

SOURCE_CHECK_KEYS = ("copc_h5_bytes", "copc_h5_sha256", "noise_csv_sha256", "split_npz_sha256",
                     "study_card_sha256", "baseline_git_blob", "tipvoxel_commit_clean")
ARTIFACT_EVIDENCE_KINDS = ("init", "refresh_pre_seal")
_ARTIFACT_EVIDENCE_KEYS = {"kind", "freeze_manifest_sha256", "mask_npz_sha256", "masked_manifest_sha256",
                           "masked_h5_file_sha256", "masked_content_sha256", "source_checks", "mesh_guard",
                           "canonical_layout", "tipvoxel_executed", "predecessor"}


def _check_source_checks(checks: Any) -> dict[str, bool]:
    if not isinstance(checks, Mapping) or set(checks) != set(SOURCE_CHECK_KEYS) or any(checks[k] is not True for k in checks):
        raise LedgerError("source pin checks incomplete or failed")
    return {k: True for k in SOURCE_CHECK_KEYS}


def artifacts_evidence(
    kind: str,
    freeze_manifest_sha256: str,
    fm: Mapping[str, Any],
    masked_manifest: Mapping[str, Any],
    source_checks: Mapping[str, bool],
    canonical: bool,
) -> dict[str, Any]:
    """Exact stage-1 evidence (v2). ``predecessor`` is copied from the freeze manifest."""
    if kind not in ARTIFACT_EVIDENCE_KINDS:
        raise LedgerError("unknown stage-1 evidence kind")
    return {
        "kind": kind,
        "freeze_manifest_sha256": freeze_manifest_sha256,
        "mask_npz_sha256": fm["artifacts"]["mask_npz_sha256"],
        "masked_manifest_sha256": fm["artifacts"]["masked_manifest_sha256"],
        "masked_h5_file_sha256": masked_manifest["file_sha256"],
        "masked_content_sha256": {ch: masked_manifest["datasets"][ch]["content_sha256"] for ch in CUBE_CHANNELS},
        "source_checks": _check_source_checks(source_checks),
        "mesh_guard": json.loads(json.dumps(fm["mesh_guard"])),
        "canonical_layout": bool(canonical),
        "tipvoxel_executed": False,
        "predecessor": json.loads(json.dumps(fm["predecessor"])),
    }


def verify_artifacts_evidence(ev: Any, ledger: Mapping[str, Any], fm: Mapping[str, Any], layout: Layout) -> None:
    if not isinstance(ev, dict) or set(ev) != _ARTIFACT_EVIDENCE_KEYS or ev["kind"] not in ARTIFACT_EVIDENCE_KINDS:
        raise LedgerError("stage p2_iso_artifacts_pinned evidence schema mismatch")
    if (ev["kind"] == "init") != (fm["predecessor"] is None):
        raise LedgerError("stage-1 evidence kind does not match the freeze predecessor")
    if canonical_json_bytes(fm["mesh_guard"]) != canonical_json_bytes(verify_full_mesh()):
        raise LedgerError("freeze mesh guard differs from the recomputed 43x43 guard")
    mm = _load_json_file(layout.masked_manifest, "masked HDF5 manifest")
    want = artifacts_evidence(ev["kind"], ledger["freeze_manifest_sha256"], fm, mm,
                              dict.fromkeys(SOURCE_CHECK_KEYS, True), layout.canonical)
    if canonical_json_bytes(ev) != canonical_json_bytes(want):
        raise LedgerError("stage p2_iso_artifacts_pinned evidence differs from the freeze and pinned artifacts")


# -- stage 2 evidence: p2_iso_tests_passed (full-suite pytest record) --------

# Fixed pytest arguments: no ini/pyproject config (-c /dev/null), no conftest, no cache, rootdir pinned to
# the cwd (the repository root). Combined with a scrubbed environment (no PYTEST_ADDOPTS/PYTEST_PLUGINS,
# plugin autoload disabled, python -I) nothing can inject -k/-m/--deselect filters or result-altering plugins.
PYTEST_FIXED_ARGS = ("-q", "-p", "no:cacheprovider", "-c", "/dev/null", "--rootdir=.", "--noconftest")
PYTEST_ENV_KEYS = ("HDF5_USE_FILE_LOCKING", "HOME", "LANG", "MIC_3_5_REQUIRE_SOURCES", "MIC_3_5_SOURCE_ROOT",
                   "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PATH",
                   "PYTEST_DISABLE_PLUGIN_AUTOLOAD")
PYTEST_RUNNER_DOC = ("python -I -B pytest.main(PYTEST_FIXED_ARGS + [tests]) with an in-process recorder plugin; "
                     "scrubbed env (PYTEST_ENV_KEYS only), plugin autoload disabled, private HOME")
_PY_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_TESTS_EVIDENCE_KEYS = {"schema", "runner", "pytest_args", "env_keys", "returncode", "exitstatus", "outcomes",
                        "n_tests", "nodeids", "collection_sha256", "deselected", "collection_errors",
                        "isolation_tests_sha256", "evaluator_module_sha256", "cli_sha256", "tipvoxel_venv_lock",
                        "tipvoxel_venv_marker_sha256", "python"}
_PYTEST_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from mic_agent.afm_3_5_phase2_eval import _pytest_boot_main; "
    "raise SystemExit(_pytest_boot_main(sys.argv[2], sys.argv[3:]))"
)


class _PytestRecorder:
    """pytest plugin: records the final collected node set, deselections, collection errors and every
    per-phase report (outcome and xfail marker) as machine-readable evidence."""

    def __init__(self) -> None:
        self.collected: list[str] = []
        self.deselected: list[str] = []
        self.collection_errors: list[str] = []
        self.reports: list[list[Any]] = []
        self.exitstatus: int | None = None

    def pytest_deselected(self, items) -> None:
        self.deselected.extend(str(i.nodeid) for i in items)

    def pytest_collectreport(self, report) -> None:
        if not report.passed:
            self.collection_errors.append(str(report.nodeid))

    def pytest_collection_finish(self, session) -> None:
        self.collected = [str(i.nodeid) for i in session.items]

    def pytest_runtest_logreport(self, report) -> None:
        self.reports.append([str(report.nodeid), str(report.when), str(report.outcome), hasattr(report, "wasxfail")])

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        self.exitstatus = int(exitstatus)


def _pytest_boot_main(out_path: str, args: Sequence[str]) -> int:
    import pytest

    rec = _PytestRecorder()
    rc = int(pytest.main(list(args), plugins=[rec]))
    Path(out_path).write_text(json.dumps({
        "collected": rec.collected, "deselected": rec.deselected, "collection_errors": rec.collection_errors,
        "reports": rec.reports, "exitstatus": rec.exitstatus,
    }, allow_nan=False), encoding="utf-8")
    return rc


def scrubbed_pytest_env(source_root: Path, home: Path) -> dict[str, str]:
    """Built from scratch (never inherited): only PYTEST_ENV_KEYS, no salt, no pytest/python overrides."""
    env = evaluator_env()
    env.update({"HOME": str(home), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "MIC_3_5_REQUIRE_SOURCES": "1",
                "MIC_3_5_SOURCE_ROOT": str(Path(source_root).resolve())})
    assert_env_salt_free(env)
    if tuple(sorted(env)) != PYTEST_ENV_KEYS:
        raise LedgerError("scrubbed pytest environment has unexpected keys")
    return env


def run_pytest_recorded(cwd: Path, test_rel: str, source_root: Path, *, collect_only: bool = False,
                        timeout_s: float = 3600.0) -> tuple[int, dict[str, Any] | None, list[str], str]:
    """Run pytest on ``test_rel`` (relative to ``cwd``) in a scrubbed isolated subprocess.

    Returns (returncode, record or None, environment keys, last stdout line). The record is the
    recorder's JSON; the stdout line is for humans only and is never used as evidence.
    """
    src = str(Path(__file__).resolve().parents[1])
    tmp = tempfile.mkdtemp(prefix="mic35_pytest_")
    try:
        home = Path(tmp) / "home"
        home.mkdir()
        out = Path(tmp) / "record.json"
        env = scrubbed_pytest_env(source_root, home)
        args = [*PYTEST_FIXED_ARGS, *(["--collect-only"] if collect_only else []), test_rel]
        proc = subprocess.run([sys.executable, "-I", "-B", "-c", _PYTEST_BOOT, src, str(out), *args],
                              cwd=str(cwd), env=env, stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=timeout_s)
        try:
            record = strict_loads(out.read_bytes(), max_depth=MAX_FILE_JSON_DEPTH)
        except (OSError, GuardViolation):
            record = None
        lines = [ln for ln in proc.stdout.decode("utf-8", "replace").splitlines() if ln.strip()]
        return proc.returncode, record, sorted(env), (lines[-1] if lines else "")[-300:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def collection_digest(nodeids: Sequence[str]) -> str:
    """SHA-256 of the canonical JSON of the sorted node-ID list."""
    return sha256_json(sorted(nodeids))


def _record_nodeids(record: Any, test_rel: str) -> list[str]:
    if not isinstance(record, dict) or set(record) != {"collected", "deselected", "collection_errors", "reports", "exitstatus"}:
        raise LedgerError("pytest record missing or malformed (no machine-readable evidence)")
    if record["deselected"] != [] or record["collection_errors"] != [] or not isinstance(record["reports"], list):
        raise LedgerError("pytest deselected tests or had collection errors (partial suite refused)")
    col = record["collected"]
    if (not isinstance(col, list) or not col or not all(isinstance(n, str) for n in col) or len(set(col)) != len(col)
            or not all(n.startswith(test_rel + "::") for n in col)):
        raise LedgerError("pytest collected node set empty, duplicated or outside the isolation test file")
    return sorted(col)


def validate_collection_record(returncode: int, record: Any, test_rel: str) -> list[str]:
    """Clean isolated collection (--collect-only): returns the sorted node IDs."""
    nodeids = _record_nodeids(record, test_rel)
    if returncode != 0 or record["exitstatus"] != 0 or record["reports"]:
        raise LedgerError("pytest collection did not exit cleanly")
    return nodeids


def validate_pytest_record(returncode: int, record: Any, test_rel: str, expected_collection_sha256: str) -> dict[str, Any]:
    """Full pass only: exact pinned node set; each node setup/call/teardown passed; no skip, xfail,
    xpass, deselection, collection error or missing report. Anything else raises LedgerError."""
    nodeids = _record_nodeids(record, test_rel)
    if type(returncode) is not int or returncode != 0 or record["exitstatus"] != 0:
        raise LedgerError("pytest did not exit 0")
    digest = collection_digest(nodeids)
    if not (_is_hex64(expected_collection_sha256) and hmac.compare_digest(digest, expected_collection_sha256)):
        raise LedgerError("collected node set differs from the pinned full-suite collection digest")
    phases: dict[str, list[tuple[str, str, bool]]] = {n: [] for n in nodeids}
    for rep in record["reports"]:
        if not (isinstance(rep, list) and len(rep) == 4 and isinstance(rep[0], str) and rep[0] in phases):
            raise LedgerError("pytest report for an uncollected node or malformed report")
        phases[rep[0]].append((rep[1], rep[2], rep[3]))
    want = [("setup", "passed", False), ("call", "passed", False), ("teardown", "passed", False)]
    bad = sorted(n for n, ph in phases.items() if ph != want)
    if bad:
        raise LedgerError(f"{len(bad)} test(s) not a clean pass (skip/xfail/xpass/fail/missing), e.g. {bad[0][-120:]}")
    return {"nodeids": nodeids, "n_tests": len(nodeids), "collection_sha256": digest,
            "outcomes": {"passed": len(nodeids)}}


def _venv_marker_sha256(repo_root: Path) -> str:
    marker = tipvoxel_venv_dir(repo_root) / TIPVOXEL_VENV_MARKER
    meta = _load_json_file(marker, "TipVoxel venv marker")
    lock = meta.get("lock") if isinstance(meta, dict) else None
    if not isinstance(meta, dict) or meta.get("schema") != TIPVOXEL_VENV_SCHEMA or not isinstance(lock, list) \
            or [tuple(x) if isinstance(x, list) else x for x in lock] != list(TIPVOXEL_VENV_LOCK):
        raise LedgerError("TipVoxel venv marker does not match the lock")
    return sha256_file(marker)


def tests_evidence(returncode: int, record: Any, env_keys: Sequence[str], fm: Mapping[str, Any], layout: Layout) -> dict[str, Any]:
    """Build the exact stage-2 evidence from a validated pytest record (raises unless a full pass)."""
    summary = validate_pytest_record(returncode, record, REL_TESTS, fm["test_collection"]["sha256"])
    return {
        "schema": TESTS_EVIDENCE_SCHEMA,
        "runner": PYTEST_RUNNER_DOC,
        "pytest_args": [*PYTEST_FIXED_ARGS, REL_TESTS],
        "env_keys": list(env_keys),
        "returncode": 0,
        "exitstatus": 0,
        "outcomes": summary["outcomes"],
        "n_tests": summary["n_tests"],
        "nodeids": summary["nodeids"],
        "collection_sha256": summary["collection_sha256"],
        "deselected": [],
        "collection_errors": [],
        "isolation_tests_sha256": fm["isolation_tests"]["sha256"],
        "evaluator_module_sha256": fm["evaluator_module"]["sha256"],
        "cli_sha256": fm["cli"]["sha256"],
        "tipvoxel_venv_lock": [list(x) for x in TIPVOXEL_VENV_LOCK],
        "tipvoxel_venv_marker_sha256": _venv_marker_sha256(layout.repo_root),
        "python": sys.version.split()[0],
    }


def verify_tests_evidence(ev: Any, fm: Mapping[str, Any], layout: Layout) -> None:
    """Restart validation of stage-2 evidence: exact schema, pinned test/module/CLI/venv, full pass."""
    if not isinstance(ev, dict) or set(ev) != _TESTS_EVIDENCE_KEYS:
        raise LedgerError("stage p2_iso_tests_passed evidence schema mismatch")
    nodeids = ev["nodeids"]
    if not (isinstance(nodeids, list) and nodeids and all(isinstance(n, str) for n in nodeids)
            and nodeids == sorted(set(nodeids)) and all(n.startswith(REL_TESTS + "::") for n in nodeids)):
        raise LedgerError("stage-2 node list malformed")
    n = len(nodeids)
    checks = {
        "schema": ev["schema"] == TESTS_EVIDENCE_SCHEMA,
        "runner": ev["runner"] == PYTEST_RUNNER_DOC,
        "pytest_args": ev["pytest_args"] == [*PYTEST_FIXED_ARGS, REL_TESTS],
        "env_keys": ev["env_keys"] == list(PYTEST_ENV_KEYS),
        "returncode": type(ev["returncode"]) is int and ev["returncode"] == 0,
        "exitstatus": type(ev["exitstatus"]) is int and ev["exitstatus"] == 0,
        "n_tests": type(ev["n_tests"]) is int and ev["n_tests"] == n,
        "outcomes": canonical_json_bytes(ev["outcomes"]) == canonical_json_bytes({"passed": n}),
        "deselected": ev["deselected"] == [],
        "collection_errors": ev["collection_errors"] == [],
        "collection_sha256": _is_hex64(ev["collection_sha256"]) and ev["collection_sha256"] == collection_digest(nodeids)
                             == fm["test_collection"]["sha256"],
        "isolation_tests_sha256": ev["isolation_tests_sha256"] == fm["isolation_tests"]["sha256"],
        "evaluator_module_sha256": ev["evaluator_module_sha256"] == fm["evaluator_module"]["sha256"],
        "cli_sha256": ev["cli_sha256"] == fm["cli"]["sha256"],
        "tipvoxel_venv_lock": ev["tipvoxel_venv_lock"] == [list(x) for x in TIPVOXEL_VENV_LOCK],
        "python": isinstance(ev["python"], str) and _PY_VERSION_RE.fullmatch(ev["python"]) is not None,
    }
    bad = sorted(k for k, ok in checks.items() if not ok)
    if bad:
        raise LedgerError(f"stage p2_iso_tests_passed evidence invalid: {bad}")
    if not (_is_hex64(ev["tipvoxel_venv_marker_sha256"])
            and hmac.compare_digest(ev["tipvoxel_venv_marker_sha256"], _venv_marker_sha256(layout.repo_root))):
        raise LedgerError("TipVoxel venv marker changed since the tests were recorded")


# -- predecessor (legacy v1 ledger/freeze) pins ------------------------------

_PREDECESSOR_KEYS = {"ledger_name", "ledger_file_sha256", "freeze_name", "freeze_file_sha256", "completed_gates",
                     "last_entry_sha256", "replaced_pins"}
REFRESHABLE_PINS = (("evaluator_module", REL_MODULE), ("isolation_tests", REL_TESTS), ("cli", REL_CLI))


# -- tracked receipt v3 binding (RT-12 round 2) -------------------------------
#
# The canonical layout is bound to the coordinator-generated receipt v3. It must be committed in HEAD at
# the pinned path REL_RECEIPT_V3 (no path override) and be byte-identical in the index and the working
# tree. Every git read disables replacement objects, and any refs/replace/* ref is refused. The receipt
# is independent of the freeze and the ledger, so a consistently rehashed freeze + ledger (a reduced test
# collection, other code pins, a dropped or forged predecessor) cannot pass. There is no test bypass:
# fixtures commit their own public fake receipt in a temporary toy git repository. Rehearsal layouts are
# never bound (they use their own synthetic pins and production workers never accept them).

GIT_NO_REPLACE_ARGS = ("--no-replace-objects",)
_RECEIPT_ARTIFACT_KEYS = {"mask_npz_sha256", "masked_content_sha256", "masked_h5_file_sha256", "masked_manifest_sha256"}
_REVIEWED_KEYS = ("mask_npz_sha256", "masked_content_sha256", "masked_h5_file_sha256")


def git_env_no_replace() -> dict[str, str]:
    """``evaluator_env()`` plus GIT_NO_REPLACE_OBJECTS=1 (no salt, no HOME, no user git config)."""
    env = evaluator_env()
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return env


def _git_receipt(repo: Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(["git", *GIT_NO_REPLACE_ARGS, "-C", str(repo), "-c", "core.fsmonitor=false", *args],
                              env=git_env_no_replace(), stdin=subprocess.DEVNULL, capture_output=True)
    except OSError:
        raise LedgerError("git unavailable (tracked v3 receipt check fails closed)") from None
    if proc.returncode != 0:
        raise LedgerError(f"git {args[0]} failed (tracked v3 receipt missing or untracked; fails closed)")
    return proc.stdout


@dataclass(frozen=True)
class ReceiptBinding:
    """Independent pins read from the tracked v3 receipt (constructed only by ``parse_receipt_v3``)."""

    collection_sha256: str
    n_tests: int
    code_pins: dict[str, str]
    expected_artifacts: dict[str, Any]
    legacy_ledger_sha256: str
    legacy_freeze_sha256: str
    receipt_sha256: str
    council_amendment_sha256: str


def parse_receipt_v3(data: bytes) -> ReceiptBinding:
    """Strict schema check of the receipt bytes. Extra top-level keys (notes) are allowed."""
    try:
        r = strict_loads(data, max_depth=MAX_FILE_JSON_DEPTH)
    except GuardViolation as exc:
        raise LedgerError(f"tracked v3 receipt is not strict JSON: {exc}") from None

    def obj(v: Any, keys: set[str], what: str) -> dict[str, Any]:
        if not isinstance(v, dict) or set(v) != keys:
            raise LedgerError(f"tracked v3 receipt {what} malformed")
        return v

    if not isinstance(r, dict) or r.get("schema") != RECEIPT_V3_SCHEMA:
        raise LedgerError("tracked v3 receipt schema mismatch")
    pins = obj(r.get("code_pins"), {k for k, _ in REFRESHABLE_PINS}, "code_pins")
    code: dict[str, str] = {}
    for key, rel in REFRESHABLE_PINS:
        p = obj(pins[key], {"path", "sha256"}, f"code pin {key}")
        if p["path"] != rel or not _is_hex64(p["sha256"]):
            raise LedgerError(f"tracked v3 receipt code pin {key} malformed")
        code[key] = p["sha256"]
    tc = obj(r.get("test_collection"), {"sha256", "n_tests"}, "test_collection")
    if not _is_hex64(tc["sha256"]) or type(tc["n_tests"]) is not int or tc["n_tests"] <= 0:
        raise LedgerError("tracked v3 receipt test_collection malformed")
    leg = obj(r.get("legacy_state"), {"ledger_file_sha256", "freeze_file_sha256"}, "legacy_state")
    if not all(_is_hex64(v) for v in leg.values()):
        raise LedgerError("tracked v3 receipt legacy_state malformed")
    art = obj(r.get("expected_artifacts"), _RECEIPT_ARTIFACT_KEYS, "expected_artifacts")
    mc = obj(art["masked_content_sha256"], {"Current", "FrequencyShift"}, "masked_content_sha256")
    if not (all(_is_hex64(art[k]) for k in _RECEIPT_ARTIFACT_KEYS - {"masked_content_sha256"})
            and all(_is_hex64(v) for v in mc.values())):
        raise LedgerError("tracked v3 receipt expected_artifacts malformed")
    pr = obj(r.get("predecessor_receipt"), {"path", "sha256"}, "predecessor_receipt")
    if pr["path"] != REL_RECEIPT_DRAFT or not _is_hex64(pr["sha256"]):
        raise LedgerError("tracked v3 receipt predecessor_receipt malformed")
    ca = obj(r.get("council_amendment"), {"path", "sha256"}, "council_amendment")
    if ca["path"] != REL_COUNCIL_AMENDMENT or not _is_hex64(ca["sha256"]):
        raise LedgerError("tracked v3 receipt council_amendment malformed")
    return ReceiptBinding(tc["sha256"], tc["n_tests"], code, json.loads(json.dumps(art)),
                          leg["ledger_file_sha256"], leg["freeze_file_sha256"], hashlib.sha256(data).hexdigest(),
                          ca["sha256"])


def load_tracked_receipt(repo_root: Path) -> ReceiptBinding:
    """Read REL_RECEIPT_V3 from HEAD (replacement objects disabled, refs/replace refused) and require the
    identical blob in the index and identical bytes in the working tree (no symlinks). Fails closed."""
    return parse_receipt_v3(_tracked_blob(repo_root, REL_RECEIPT_V3, "v3 receipt"))


def tracked_amendment_sha256(repo_root: Path) -> str:
    """C-1: SHA-256 of the committed council amendment (HEAD, index and working tree identical)."""
    return hashlib.sha256(_tracked_blob(repo_root, REL_COUNCIL_AMENDMENT, "council amendment")).hexdigest()


def _tracked_blob(repo_root: Path, rel_path: str, what: str) -> bytes:
    root = Path(os.path.realpath(repo_root))
    top = _git_receipt(root, "rev-parse", "--show-toplevel").rstrip(b"\n")
    if os.path.realpath(os.fsdecode(top)) != str(root):
        raise LedgerError(f"tracked {what}: repository root is not the git top level (fails closed)")
    if _git_receipt(root, "for-each-ref", "--format=%(refname)", "refs/replace/").strip():
        raise LedgerError(f"git replacement refs present (refs/replace); tracked {what} refused")
    rel = rel_path.encode()
    head = _git_receipt(root, "ls-tree", "-z", "--full-tree", "HEAD", "--", rel_path).split(b"\0")
    head = [h for h in head if h]
    if len(head) != 1:
        raise LedgerError(f"tracked {what} not committed in HEAD (fails closed)")
    meta, _, path = head[0].partition(b"\t")
    parts = meta.split(b" ")
    if path != rel or len(parts) != 3 or parts[0] != b"100644" or parts[1] != b"blob":
        raise LedgerError(f"tracked {what} HEAD entry is not a regular blob")
    oid = parts[2]
    index = [i for i in _git_receipt(root, "ls-files", "-z", "--stage", "--", rel_path).split(b"\0") if i]
    if len(index) != 1 or index[0] != b"100644 " + oid + b" 0\t" + rel:
        raise LedgerError(f"tracked {what} index entry differs from HEAD (fails closed)")
    blob = _git_receipt(root, "cat-file", "blob", oid.decode("ascii"))
    path_wt = root / rel_path
    if os.path.realpath(path_wt.parent) != os.path.join(str(root), *Path(rel_path).parent.parts):
        raise LedgerError(f"tracked {what} has a symlinked parent (fails closed)")
    try:
        fd = os.open(path_wt, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0))
    except OSError:
        raise LedgerError(f"tracked {what} working copy missing, unreadable or a symlink") from None
    with os.fdopen(fd, "rb") as fh:
        if not _stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise LedgerError(f"tracked {what} working copy is not a regular file")
        work = fh.read(MAX_LINE_BYTES + 1)
    if not hmac.compare_digest(work, blob):
        raise LedgerError(f"tracked {what} working copy differs from HEAD (fails closed)")
    return blob


def _same_hex(got: Any, want: str) -> bool:
    return _is_hex64(got) and _is_hex64(want) and hmac.compare_digest(got, want)


def _legacy_present(layout: Layout) -> list[str]:
    return [n for n in (LEGACY_LEDGER_NAME, LEGACY_FREEZE_MANIFEST_NAME) if os.path.lexists(layout.runs_dir / n)]


def receipt_precheck(
    layout: Layout,
    test_collection_sha256: str,
    legacy: tuple[str, str] | None = None,
) -> ReceiptBinding:
    """Before any canonical init (``legacy`` None) or pre-seal refresh (``legacy`` = the expected legacy
    ledger/freeze byte SHA-256) write: bind the reviewed collection digest, the current code files and the
    legacy state to the tracked v3 receipt. Init is refused while any legacy v1 file exists."""
    if not layout.canonical:
        raise LedgerError("receipt binding applies to the canonical layout only (rehearsals use their own pins)")
    r = load_tracked_receipt(layout.repo_root)
    bad = []
    if not _same_hex(test_collection_sha256, r.collection_sha256):
        bad.append("collection_sha256")
    for key, rel in REFRESHABLE_PINS:
        if not _same_hex(sha256_file(layout.repo_root / rel), r.code_pins[key]):
            bad.append(f"code_pin:{key}")
    if legacy is None:
        if _legacy_present(layout):
            bad.append("legacy_present")
    elif not (_same_hex(legacy[0], r.legacy_ledger_sha256) and _same_hex(legacy[1], r.legacy_freeze_sha256)):
        bad.append("legacy_state")
    if not _same_hex(tracked_amendment_sha256(layout.repo_root), r.council_amendment_sha256):
        bad.append("council_amendment")
    if bad:
        raise LedgerError(f"canonical write refused: differs from the tracked v3 receipt: {bad}")
    return r


def verify_receipt_binding(
    layout: Layout,
    ledger: Mapping[str, Any],
    fm: Mapping[str, Any],
    *,
    expected: Mapping[str, Any] = REVIEWED_ARTIFACTS,
) -> ReceiptBinding:
    """Canonical restart binding: freeze schema, collection digest, code pins and reviewed artifacts equal
    the tracked v3 receipt; every recorded stage-2 count and digest equal it; a predecessor is present
    whenever a legacy v1 file exists and both of its legacy byte hashes equal the receipt legacy_state."""
    if not layout.canonical:
        raise LedgerError("receipt binding applies to the canonical layout only (rehearsals use their own pins)")
    r = load_tracked_receipt(layout.repo_root)
    bad = []
    if fm.get("schema") != FREEZE_SCHEMA or ledger.get("schema") != LEDGER_SCHEMA:
        bad.append("schema")
    tc = fm.get("test_collection")
    if not (isinstance(tc, dict) and _same_hex(tc.get("sha256"), r.collection_sha256)):
        bad.append("collection_sha256")
    for key, rel in REFRESHABLE_PINS:
        pin = fm.get(key)
        if not (isinstance(pin, dict) and pin.get("path") == rel and _same_hex(pin.get("sha256"), r.code_pins[key])):
            bad.append(f"code_pin:{key}")
    if canonical_json_bytes({k: r.expected_artifacts[k] for k in _REVIEWED_KEYS}) \
            != canonical_json_bytes({k: expected[k] for k in _REVIEWED_KEYS}):
        bad.append("expected_artifacts")
    if not _same_hex(fm["artifacts"].get("masked_manifest_sha256"), r.expected_artifacts["masked_manifest_sha256"]):
        bad.append("masked_manifest_sha256")
    for e in ledger["entries"]:
        if e["stage"] == "p2_iso_tests_passed":
            ev = e["evidence"]
            ids = ev.get("nodeids") if isinstance(ev, dict) else None
            if not (isinstance(ids, list) and type(ev.get("n_tests")) is int
                    and ev["n_tests"] == len(ids) == r.n_tests
                    and _same_hex(ev.get("collection_sha256"), r.collection_sha256)):
                bad.append("recorded_tests")
    pred = fm.get("predecessor")
    if pred is None:
        if _legacy_present(layout):
            bad.append("predecessor_omitted")
    elif not (isinstance(pred, dict) and _same_hex(pred.get("ledger_file_sha256"), r.legacy_ledger_sha256)
              and _same_hex(pred.get("freeze_file_sha256"), r.legacy_freeze_sha256)):
        bad.append("predecessor_legacy_state")
    if not _same_hex(tracked_amendment_sha256(layout.repo_root), r.council_amendment_sha256):
        bad.append("council_amendment")
    if bad:
        raise LedgerError(f"canonical state differs from the tracked v3 receipt: {sorted(bad)}")
    return r


def verify_predecessor(layout: Layout, fm: Mapping[str, Any]) -> None:
    """The legacy files must still be byte-identical to the refresh pins (refuses an old-code seal)."""
    pred = fm["predecessor"]
    if pred is None:
        return
    if not isinstance(pred, dict) or set(pred) != _PREDECESSOR_KEYS or pred["ledger_name"] != LEGACY_LEDGER_NAME \
            or pred["freeze_name"] != LEGACY_FREEZE_MANIFEST_NAME \
            or pred["completed_gates"] not in (list(STAGES[:1]), list(STAGES[:2])):
        raise LedgerError("freeze predecessor block malformed")
    for name, key in ((LEGACY_LEDGER_NAME, "ledger_file_sha256"), (LEGACY_FREEZE_MANIFEST_NAME, "freeze_file_sha256")):
        p = layout.runs_dir / name
        if not (_is_hex64(pred[key]) and p.is_file() and hmac.compare_digest(sha256_file(p), pred[key])):
            raise LedgerError(f"predecessor {name} missing or changed (legacy divergence, e.g. an old-code seal, refused)")


def verify_state(
    layout: Layout,
    *,
    expected: Mapping[str, Any] = REVIEWED_ARTIFACTS,
    claimed_ledger: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Restart verification (always deep): pinned paths, ledger chain, freeze, artifacts, code pins,
    predecessor pins and the exact evidence of every completed stage. Unsupported stages are refused."""
    if claimed_ledger is not None and Path(claimed_ledger).resolve() != layout.ledger.resolve():
        raise LedgerError("relocated ledger refused (production ledger path is pinned)")
    ledger = load_ledger(layout.ledger)
    done = ledger["completed_gates"]
    if any(s not in SUPPORTED_STAGES for s in done):
        raise LedgerError("ledger records an unsupported later stage (disabled; fail closed)")
    fm0 = _load_freeze_unverified(layout, ledger)
    if Path(fm0["artifacts"]["data_dir"]).resolve() != layout.data_dir.resolve():
        raise LedgerError("freeze manifest data_dir is not the pinned location (forged relocation)")
    fm = verify_freeze_manifest(layout.runs_dir, ledger, deep=True)
    verify_reviewed_artifacts(layout, fm, expected)
    verify_code_pins(layout.repo_root, fm)
    verify_predecessor(layout, fm)
    if layout.canonical:  # RT-12: independent tracked v3 receipt (rehearsals keep their own synthetic pins)
        verify_receipt_binding(layout, ledger, fm, expected=expected)
    for e in ledger["entries"]:
        if e["stage"] == "p2_iso_artifacts_pinned":
            verify_artifacts_evidence(e["evidence"], ledger, fm, layout)
        elif e["stage"] == "p2_iso_tests_passed":
            verify_tests_evidence(e["evidence"], fm, layout)
        elif e["stage"] == "stop_h1_human_seal":
            verify_seal_evidence(e["evidence"], fm["split_manifests"], ledger["freeze_manifest_sha256"],
                                 repo_root=layout.repo_root)
        else:  # pragma: no cover - unreachable after the SUPPORTED_STAGES check
            raise LedgerError("unsupported stage")
    return ledger, fm


def refresh_pre_seal(
    layout: Layout,
    expect_legacy_ledger_sha256: str,
    expect_legacy_freeze_sha256: str,
    test_collection_sha256: str,
    verify_sources_fn: Callable[[], Mapping[str, bool]],
    *,
    expected: Mapping[str, Any] = REVIEWED_ARTIFACTS,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Adopt changed evaluator/test/CLI code at an unsealed STOP-H1 without touching prior evidence.

    Reads the exact legacy v1 ledger and freeze (byte SHA-256 supplied by the coordinator), refuses a
    sealed or unexpected legacy ledger, re-verifies every unmodified pin (sources via
    ``verify_sources_fn``, deep artifacts, reviewed digests, protocol, study card, resolution,
    baseline, split manifests, mesh guard), then writes NEW v2 freeze + ledger (stage 1 only, kind
    ``refresh_pre_seal``) that pin the legacy files as predecessor. The legacy files and the data
    artifacts are never written. The next step is ``record-tests``.
    """
    if layout.ledger.exists() or layout.freeze.exists():
        raise LedgerError("versioned v2 ledger or freeze already exists; refresh runs once (use verify)")
    if not (_is_hex64(test_collection_sha256) and _is_hex64(expect_legacy_ledger_sha256)
            and _is_hex64(expect_legacy_freeze_sha256)):
        raise LedgerError("expected digests must be lowercase SHA-256 hex")
    legacy_ledger = layout.runs_dir / LEGACY_LEDGER_NAME
    legacy_freeze = layout.runs_dir / LEGACY_FREEZE_MANIFEST_NAME
    for p, want in ((legacy_ledger, expect_legacy_ledger_sha256), (legacy_freeze, expect_legacy_freeze_sha256)):
        if not p.is_file() or not hmac.compare_digest(sha256_file(p), want):
            raise LedgerError(f"legacy {p.name} missing or differs from the expected original bytes")
    if layout.canonical:  # RT-12: both legacy hashes, the collection and the code must match the tracked receipt
        receipt_precheck(layout, test_collection_sha256, (expect_legacy_ledger_sha256, expect_legacy_freeze_sha256))
    old = load_ledger(legacy_ledger, schema=LEGACY_LEDGER_SCHEMA)
    done = list(old["completed_gates"])
    if "stop_h1_human_seal" in done or done not in (list(STAGES[:1]), list(STAGES[:2])):
        raise LedgerError("legacy ledger is sealed or past STOP-H1; pre-seal refresh refused")
    fm0 = _load_freeze_unverified(layout, old, LEGACY_FREEZE_MANIFEST_NAME)
    if Path(fm0["artifacts"]["data_dir"]).resolve() != layout.data_dir.resolve():
        raise LedgerError("legacy freeze data_dir is not the pinned location")
    old_fm = verify_freeze_manifest(layout.runs_dir, old, deep=True, name=LEGACY_FREEZE_MANIFEST_NAME,
                                    schema=LEGACY_FREEZE_SCHEMA)
    verify_reviewed_artifacts(layout, old_fm, expected)
    for key in ("protocol", "study_card", "resolution"):
        if sha256_file(layout.repo_root / old_fm[key]["path"]) != old_fm[key]["sha256"]:
            raise LedgerError(f"unmodified pin {key} changed; refresh covers only evaluator/test/CLI code")
    if old_fm["baseline"] != {"path": REL_BASELINE, "git_blob": BASELINE_GIT_BLOB} \
            or git_blob_sha1(layout.repo_root / REL_BASELINE) != BASELINE_GIT_BLOB:
        raise LedgerError("frozen baseline changed")
    if canonical_json_bytes(old_fm["mesh_guard"]) != canonical_json_bytes(verify_full_mesh()):
        raise LedgerError("legacy mesh guard differs from the recomputed guard")
    mm = _load_json_file(layout.masked_manifest, "masked HDF5 manifest")
    old_ev = old["entries"][0]["evidence"]
    for k, v in (("mask_npz_sha256", old_fm["artifacts"]["mask_npz_sha256"]),
                 ("masked_manifest_sha256", old_fm["artifacts"]["masked_manifest_sha256"]),
                 ("masked_h5_file_sha256", mm["file_sha256"]),
                 ("masked_content_sha256", {ch: mm["datasets"][ch]["content_sha256"] for ch in CUBE_CHANNELS})):
        if canonical_json_bytes(old_ev.get(k)) != canonical_json_bytes(v):
            raise LedgerError(f"legacy stage-1 evidence {k} differs from the pinned artifacts")
    source_checks = _check_source_checks(verify_sources_fn())
    replaced = {}
    fm = json.loads(json.dumps(old_fm))
    for key, rel in REFRESHABLE_PINS:
        if old_fm[key].get("path") != rel:
            raise LedgerError(f"legacy {key} pin path differs")
        new = sha256_file(layout.repo_root / rel)
        replaced[key] = {"old": old_fm[key]["sha256"], "new": new}
        fm[key] = {"path": rel, "sha256": new}
    fm["schema"] = FREEZE_SCHEMA
    fm["test_collection"] = {"sha256": test_collection_sha256}
    fm["predecessor"] = {
        "ledger_name": LEGACY_LEDGER_NAME,
        "ledger_file_sha256": expect_legacy_ledger_sha256,
        "freeze_name": LEGACY_FREEZE_MANIFEST_NAME,
        "freeze_file_sha256": expect_legacy_freeze_sha256,
        "completed_gates": done,
        "last_entry_sha256": old["entries"][-1]["entry_sha256"],
        "replaced_pins": replaced,
    }
    fm_sha = write_json_new(layout.freeze, fm)
    ledger = new_ledger(fm_sha, artifacts_evidence("refresh_pre_seal", fm_sha, fm, mm, source_checks, layout.canonical))
    write_json_new(layout.ledger, ledger)
    ledger, fm = verify_state(layout, expected=expected)
    return ledger, fm, fm_sha


# ---------------------------------------------------------------------------
# L-3: dedicated uv venv for every TipVoxel execution
# ---------------------------------------------------------------------------

TIPVOXEL_VENV_REL = "runs/afm_3_5_phase2/tipvoxel_venv"
TIPVOXEL_VENV_MARKER = ".mic_3_5_tipvoxel_venv.json"
TIPVOXEL_VENV_SCHEMA = "mic_3_5_tipvoxel_venv/1"
# Offline uv cache resolution of TipVoxel@7e78275 requirements.txt on 2026-12-16 (no network).
TIPVOXEL_VENV_LOCK = (
    ("contourpy", "1.3.3"), ("cycler", "0.12.1"), ("fonttools", "4.63.0"), ("h5py", "3.16.0"),
    ("kiwisolver", "1.5.0"), ("matplotlib", "3.11.1"), ("numpy", "2.4.4"), ("packaging", "26.4"),
    ("pillow", "12.3.0"), ("pyparsing", "3.3.2"), ("python-dateutil", "4.0.0"), ("scipy", "1.17.1"),
    ("tzdata", "2026.6"),
)


def tipvoxel_venv_dir(repo_root: Path = REPO_ROOT) -> Path:
    return Path(repo_root).resolve() / TIPVOXEL_VENV_REL


def tipvoxel_venv_python(repo_root: Path = REPO_ROOT) -> Path:
    return tipvoxel_venv_dir(repo_root) / "bin" / "python"


def verify_tipvoxel_runtime(venv_dir: Path) -> None:
    """Inside the worker: refuse to touch TipVoxel unless running in the dedicated, locked uv venv."""
    venv = Path(venv_dir).resolve()
    if Path(sys.prefix).resolve() != venv or sys.prefix == sys.base_prefix:
        raise GuardViolation("TipVoxel requires the dedicated uv venv (L-3); project venv refused")
    marker = venv / TIPVOXEL_VENV_MARKER
    try:
        meta = strict_loads(marker.read_bytes(), max_depth=MAX_FILE_JSON_DEPTH)
    except (OSError, GuardViolation):
        raise GuardViolation("TipVoxel venv marker missing or invalid") from None
    if meta.get("schema") != TIPVOXEL_VENV_SCHEMA or [tuple(x) for x in meta.get("lock", [])] != list(TIPVOXEL_VENV_LOCK):
        raise GuardViolation("TipVoxel venv marker does not match the lock")
    for entry in sys.path:
        if "site-packages" in entry and venv not in Path(entry).resolve().parents:
            raise GuardViolation("foreign site-packages on sys.path (shared packages refused)")
    from importlib import metadata

    for name, ver in TIPVOXEL_VENV_LOCK:
        try:
            if metadata.version(name) != ver:
                raise GuardViolation(f"TipVoxel venv package {name} differs from the lock")
        except metadata.PackageNotFoundError:
            raise GuardViolation(f"TipVoxel venv package {name} missing") from None


def import_tipvoxel_api(tipvoxel_dir: Path) -> Any:
    """Import TipVoxel_API from the exact, clean, pinned checkout; only tracked .py files may load."""
    tv = Path(tipvoxel_dir).resolve()
    verify_tipvoxel_checkout(tv)
    prefix = sys.pycache_prefix
    if not sys.flags.dont_write_bytecode or prefix is None or not Path(prefix).is_dir() or any(Path(prefix).iterdir()):
        raise GuardViolation("TipVoxel import requires -B and an empty private pycache_prefix")
    tracked = set(_git(tv, "ls-files").splitlines())
    if any(n in sys.modules for n in ("TipVoxel_API", "TipVoxel_1_1", "probe_dynamics")):
        raise GuardViolation("TipVoxel modules already imported")
    sys.path.insert(0, str(tv))
    try:
        api = importlib.import_module("TipVoxel_API")
    finally:
        sys.path.remove(str(tv))
    if Path(api.__file__).resolve() != tv / "TipVoxel_API.py":
        raise GuardViolation("TipVoxel_API imported from an unexpected path")
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        rp = Path(f).resolve()
        if tv in rp.parents:
            rel = rp.relative_to(tv).as_posix()
            if rp.suffix != ".py" or rel not in tracked:
                raise GuardViolation("TipVoxel import touched an untracked or ignored file")
    return api.Simulator


# ---------------------------------------------------------------------------
# Mask construction and hyperslab-only HDF5 masking (boundary 6)
# ---------------------------------------------------------------------------

def withheld_pixel_mask(x_axis: np.ndarray, y_axis: np.ndarray, indices: Sequence[float]) -> np.ndarray:
    """[y, x] boolean mask of pixels within 0.10 A (L-inf) of the given tile centers. Axes only."""
    coords = [1.0 + idx * MESH_STEP_A for idx in indices]
    tol = WITHHELD_HALF_WIDTH_A + 1e-9
    mx = np.zeros(len(x_axis), dtype=bool)
    my = np.zeros(len(y_axis), dtype=bool)
    out = np.zeros((len(y_axis), len(x_axis)), dtype=bool)
    for cy in coords:
        for cx in coords:
            mx[:] = np.abs(np.asarray(x_axis) - cx) <= tol
            my[:] = np.abs(np.asarray(y_axis) - cy) <= tol
            out |= my[:, None] & mx[None, :]
    return out


def build_phase2_mask(x_axis: np.ndarray, y_axis: np.ndarray, source_guard_mask: np.ndarray) -> dict[str, np.ndarray]:
    p1 = withheld_pixel_mask(x_axis, y_axis, PHASE1_TILE_INDICES)
    p2 = withheld_pixel_mask(x_axis, y_axis, PHASE2_TILE_INDICES)
    if int(p1.sum()) != N_WITHHELD_PER_SET or int(p2.sum()) != N_WITHHELD_PER_SET:
        raise GuardViolation("each tile set must withhold exactly 64 pixels")
    if np.any(p1 & p2):
        raise GuardViolation("tile sets overlap")
    if source_guard_mask.shape != p1.shape or not np.array_equal(p1, source_guard_mask.astype(bool)):
        raise GuardViolation("phase1 mask differs from the source split test_guard_mask")
    withheld = p1 | p2
    if int(withheld.sum()) != 2 * N_WITHHELD_PER_SET:
        raise GuardViolation("withheld mask must cover exactly 128 pixels")
    return {
        "x_a": np.asarray(x_axis, dtype=np.float64),
        "y_a": np.asarray(y_axis, dtype=np.float64),
        "phase1_dev_tiles_mask": p1,
        "phase2_fresh_tiles_mask": p2,
        "withheld_mask": withheld,
        "phase1_tile_centers_a": tile_centers(PHASE1_TILE_INDICES),
        "phase2_tile_centers_a": tile_centers(PHASE2_TILE_INDICES),
    }


def write_deterministic_npz(path: str | Path, arrays: Mapping[str, np.ndarray]) -> str:
    """Write an .npz with fixed zip timestamps and order so its SHA-256 is reproducible."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            arr_buf = io.BytesIO()
            np.lib.format.write_array(arr_buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, arr_buf.getvalue())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(buf.getvalue())
    return sha256_file(p)


SLAB_ROW_BLOCK = 40


def unmasked_hyperslabs(withheld: np.ndarray, row_block: int = SLAB_ROW_BLOCK) -> list[tuple[slice, slice]]:
    """Rectangles [y0:y1, x0:x1] that tile exactly the non-withheld pixels."""
    ny, nx = withheld.shape
    slabs: list[tuple[slice, slice]] = []
    for b0 in range(0, ny, row_block):
        b1 = min(ny, b0 + row_block)
        r = b0
        while r < b1:
            pattern = withheld[r]
            r_end = r + 1
            while r_end < b1 and np.array_equal(withheld[r_end], pattern):
                r_end += 1
            x = 0
            while x < nx:
                if pattern[x]:
                    x += 1
                    continue
                x_end = x
                while x_end < nx and not pattern[x_end]:
                    x_end += 1
                slabs.append((slice(r, r_end), slice(x, x_end)))
                x = x_end
            r = r_end
    covered = np.zeros_like(withheld)
    for ys, xs in slabs:
        if withheld[ys, xs].any():
            raise GuardViolation("hyperslab plan intersects a withheld pixel")
        covered[ys, xs] = True
    if not np.array_equal(covered, ~withheld):
        raise GuardViolation("hyperslab plan does not cover the non-withheld pixels exactly")
    return slabs


CUBE_CHANNELS = ("Current", "FrequencyShift")


def mask_hdf5(
    src_path: str | Path,
    dst_path: str | Path,
    withheld: np.ndarray,
    *,
    read_slab: Callable[[Any, slice, slice], np.ndarray] | None = None,
) -> None:
    """Copy src to dst with withheld [y, x] pixels left as NaN (fill value) across all z.

    Withheld pixels are never requested from the source: each cube channel is copied only through
    hyperslabs from ``unmasked_hyperslabs``. HDF5 may decompress whole chunks inside the library,
    but no withheld value is ever handed to Python.
    """
    import h5py

    reader = read_slab or (lambda ds, ys, xs: ds[ys, xs, :])
    dst = Path(dst_path)
    if dst.exists():
        raise LedgerError("refusing to overwrite an existing masked HDF5")
    slabs = unmasked_hyperslabs(withheld)
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    with h5py.File(src_path, "r") as src, h5py.File(tmp, "w", libver="earliest", track_order=False) as out:
        for k in sorted(src.attrs):
            out.attrs[k] = src.attrs[k]
        for name in ("x", "y", "z"):
            out.create_dataset(name, data=np.asarray(src[name][:]), track_times=False)
        for grp in ("Noise/Current", "Noise/FrequencyShift"):
            if grp in src:
                for leaf in ("zMeasured", "sigmaMeasured"):
                    key = f"{grp}/{leaf}"
                    if key in src:
                        out.create_dataset(key, data=np.asarray(src[key][:]), track_times=False)
        for ch in CUBE_CHANNELS:
            sds = src[ch]
            if sds.shape[:2] != withheld.shape:
                raise GuardViolation("cube XY shape differs from the mask")
            dds = out.create_dataset(
                ch, shape=sds.shape, dtype=sds.dtype, chunks=sds.chunks,
                compression=sds.compression, shuffle=sds.shuffle, fillvalue=np.nan, track_times=False,
            )
            # Assemble each 40-row block in memory (NaN, then non-withheld hyperslabs only) and write it
            # once, so every chunk is written exactly once and the file bytes are reproducible.
            ny, nx, nz = sds.shape
            for b0 in range(0, ny, SLAB_ROW_BLOCK):
                b1 = min(ny, b0 + SLAB_ROW_BLOCK)
                block = np.full((b1 - b0, nx, nz), np.nan, dtype=sds.dtype)
                for ys, xs in slabs:
                    if b0 <= ys.start < b1:
                        block[ys.start - b0:ys.stop - b0, xs, :] = np.asarray(reader(sds, ys, xs))
                dds[b0:b1, :, :] = block
    os.replace(tmp, dst)


# ---------------------------------------------------------------------------
# Trusted synthetic fixture for fixture_real (built inside the worker; no external HDF5 accepted)
# ---------------------------------------------------------------------------

FIXTURE_NZ = 31
FIXTURE_ATTRS: dict[str, Any] = {
    "data_description": "Clean continuous fixture (synthetic)", "axis_order": "y, x, z",
    "resonance_frequency": 28520.0, "resonance_frequency_unit": "Hz",
    "oscillation_amplitude": 40.0, "oscillation_amplitude_unit": "pm", "spring_constant": 2080.0,
}


def fixture_axes() -> np.ndarray:
    return np.arange(200, dtype=np.float64) / 10.0


def fixture_mask() -> dict[str, np.ndarray]:
    x = fixture_axes()
    return build_phase2_mask(x, x, withheld_pixel_mask(x, x, PHASE1_TILE_INDICES))


def fixture_datasets(withheld_fill: float = float("nan")) -> dict[str, np.ndarray]:
    """Deterministic synthetic 200x200x31 fixture. Withheld pixels hold ``withheld_fill`` (NaN = masked)."""
    x = fixture_axes()
    z = np.linspace(0.0, 30.0, FIXTURE_NZ)
    xx, yy, zz = np.meshgrid(x, x, z, indexing="xy")  # [y, x, z]
    df = (-1.0 / (zz + 1.0) - 0.05 * np.cos(xx) * np.sin(yy) * np.exp(-zz)).astype(np.float32)
    cur = (0.01 * np.exp(-zz) * (1.0 + 0.1 * np.cos(xx + yy))).astype(np.float32)
    w = fixture_mask()["withheld_mask"]
    df[w] = np.float32(withheld_fill)
    cur[w] = np.float32(withheld_fill)
    out = {"x": x, "y": x.copy(), "z": z, "Current": cur, "FrequencyShift": df}
    for ch in CUBE_CHANNELS:
        out[f"Noise/{ch}/zMeasured"] = np.linspace(0, 30, 5)
        out[f"Noise/{ch}/sigmaMeasured"] = np.full(5, 0.01)
    return out


def write_fixture_h5(path: str | Path, withheld_fill: float = float("nan")) -> None:
    import h5py

    with h5py.File(path, "w") as f:
        f.attrs.update(FIXTURE_ATTRS)
        for name, arr in fixture_datasets(withheld_fill).items():
            if name in CUBE_CHANNELS:
                f.create_dataset(name, data=arr, chunks=(40, 40, 8), compression="lzf", shuffle=True)
            else:
                f.create_dataset(name, data=arr)


def verify_fixture_h5(path: str | Path) -> None:
    """Fail closed unless the file holds exactly the deterministic masked fixture (every value, NaN wall,
    dataset set, dtypes and root attributes), independent of file size or shape heuristics."""
    import h5py

    want = fixture_datasets()
    try:
        with h5py.File(path, "r") as f:
            names: list[str] = []
            f.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
            if sorted(names) != sorted(want):
                raise GuardViolation("fixture_real: fixture dataset set differs (untrusted fixture refused)")
            if set(f.attrs) != set(FIXTURE_ATTRS) or any(
                    np.asarray(f.attrs[k]).tolist() != v for k, v in FIXTURE_ATTRS.items()):
                raise GuardViolation("fixture_real: fixture attributes differ (untrusted fixture refused)")
            for name, arr in want.items():
                got = f[name][()]
                if got.dtype != arr.dtype or got.shape != arr.shape or not np.array_equal(got, arr, equal_nan=True):
                    raise GuardViolation(f"fixture_real: fixture {name} differs (untrusted fixture refused)")
    except OSError:
        raise GuardViolation("fixture_real: fixture unreadable") from None


def masked_hdf5_manifest(
    masked_path: str | Path, withheld: np.ndarray, mask_npz_sha256: str, source_sha256: str
) -> dict[str, Any]:
    """Read back the masked copy, verify NaN exactly at withheld pixels, and hash its content."""
    import h5py

    p = Path(masked_path)
    datasets: dict[str, Any] = {}
    with h5py.File(p, "r") as f:
        for name in ("x", "y", "z", "Noise/Current/zMeasured", "Noise/Current/sigmaMeasured",
                     "Noise/FrequencyShift/zMeasured", "Noise/FrequencyShift/sigmaMeasured"):
            if name in f:
                arr = np.ascontiguousarray(f[name][:])
                datasets[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                                  "content_sha256": hashlib.sha256(arr.tobytes()).hexdigest()}
        nz = None
        for ch in CUBE_CHANNELS:
            ds = f[ch]
            h = hashlib.sha256()
            nan_count = 0
            nonfinite_outside = 0
            nz = ds.shape[2]
            for y0 in range(0, ds.shape[0], 40):
                blk = np.ascontiguousarray(ds[y0:y0 + 40, :, :])
                h.update(blk.tobytes())
                bad = ~np.isfinite(blk)
                wm = withheld[y0:y0 + 40, :]
                if not np.all(np.isnan(blk[wm])):
                    raise GuardViolation(f"{ch}: a withheld pixel is not NaN in the masked copy")
                nan_count += int(np.isnan(blk[wm]).sum())
                nonfinite_outside += int(bad[~wm].sum())
            if nonfinite_outside:
                raise GuardViolation(f"{ch}: non-finite values outside the withheld mask")
            datasets[ch] = {"shape": list(ds.shape), "dtype": str(ds.dtype), "chunks": list(ds.chunks or []),
                            "compression": ds.compression, "content_sha256": h.hexdigest(),
                            "nan_count": nan_count}
        attrs_sha = sha256_json({k: str(f.attrs[k]) for k in sorted(f.attrs)})
    n_withheld = int(withheld.sum())
    for ch in CUBE_CHANNELS:
        if datasets[ch]["nan_count"] != n_withheld * int(nz):
            raise GuardViolation("NaN count differs from withheld pixels x z planes")
    return {
        "schema": MASKED_MANIFEST_SCHEMA,
        "source_sha256": source_sha256,
        "mask_npz_sha256": mask_npz_sha256,
        "file_name": p.name,
        "file_bytes": p.stat().st_size,
        "file_sha256": sha256_file(p),
        "n_withheld_pixels": n_withheld,
        "datasets": datasets,
        "root_attrs_sha256": attrs_sha,
        "fill": "NaN at withheld [y, x] across all z; values copied only by non-withheld hyperslabs",
    }


# ---------------------------------------------------------------------------
# Evaluator worker (runs only inside `python -I -B`)
# ---------------------------------------------------------------------------

_BOOT = (
    "import sys; sys.path.insert(0, sys.argv[1]); "
    "from mic_agent.afm_3_5_phase2_eval import worker_main; "
    "raise SystemExit(worker_main(sys.argv[2:]))"
)
PRODUCTION_MODES = ("synthetic", "real")
TIPVOXEL_MODES = ("real", "fixture_real")


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True,
                                   stderr=subprocess.DEVNULL, env=evaluator_env()).strip()


def verify_tipvoxel_checkout(tipvoxel_dir: Path) -> None:
    if _git(tipvoxel_dir, "rev-parse", "HEAD") != TIPVOXEL_COMMIT:
        raise GuardViolation("TipVoxel commit mismatch")
    if _git(tipvoxel_dir, "status", "--porcelain"):
        raise GuardViolation("TipVoxel checkout is not clean")


class _Worker:
    def __init__(self, args: dict[str, Any]) -> None:
        self.mode: str = args["mode"]
        self.inject_leak = float(args.get("inject_leak", 0.0))
        self.completed: list[str] = []
        self.seal: dict[str, Any] | None = None
        self.episode: EpisodeLedger | None = None
        self.twin: Any = None
        self.sim: Any = None
        self.leak_carry = 0.0
        self._last_df = 0.0
        self._episodes_opened = 0
        self._salt: str | None = None
        fixture = self.mode not in PRODUCTION_MODES
        if self.inject_leak and self.mode != "fixture":
            raise GuardViolation("leak injection is fixture-only")
        if fixture:
            assert_env_salt_free(os.environ)
            self.noise_csv = args.get("noise_csv")
        else:
            # MF2: production paths are pinned to this checkout; no path argument is accepted.
            self._salt = os.environ.pop(SALT_ENV, None) if self.mode == "synthetic" else None
            assert_env_salt_free(os.environ)
            layout = production_layout()
            try:
                ledger, _fm = verify_state(layout)
            except (LedgerError, OSError, KeyError) as exc:
                raise GuardViolation(f"ledger verification failed: {exc}") from None
            self.completed = list(ledger["completed_gates"])
            self.seal = seal_evidence_of(ledger)
            self.layout = layout
            self.noise_csv = str(layout.noise_csv)
        if self.mode in TIPVOXEL_MODES:
            self._open_tipvoxel(args, fixture)

    # -- real data -------------------------------------------------------
    def _open_tipvoxel(self, args: dict[str, Any], fixture: bool) -> None:
        # L-3 first: nothing TipVoxel-related happens outside the dedicated uv venv.
        verify_tipvoxel_runtime(tipvoxel_venv_dir())
        if fixture:
            # MUST_FIX 1: no external HDF5 is accepted. The worker builds the deterministic synthetic
            # fixture in a private directory and verifies every value before any simulator import.
            if "masked_h5" in args:
                raise GuardViolation("fixture_real builds its own trusted fixture; external HDF5 refused")
            tv = Path(args["tipvoxel_dir"]).resolve()
            fixture_dir = tempfile.mkdtemp(prefix="mic35_fixture_")
            atexit.register(shutil.rmtree, fixture_dir, True)
            h5 = Path(fixture_dir) / "fixture_masked.h5"
            write_fixture_h5(h5)
            verify_fixture_h5(h5)
        else:
            require_stage(self.completed, "real_sampling")
            tv, h5 = self.layout.tipvoxel_dir.resolve(), self.layout.masked_h5.resolve()
            if not hmac.compare_digest(sha256_file(h5), REVIEWED_ARTIFACTS["masked_h5_file_sha256"]):
                raise GuardViolation("TipVoxel may open only the reviewed NaN-masked HDF5 copy")
        simulator_cls = import_tipvoxel_api(tv)
        self.sim = simulator_cls(
            str(h5), quality_factor=3000.0, z_settling_tau_s=0.015, pll_kp_hz_per_rad=8.0,
            pll_ki_hz_per_rad_s=300.0, drift_velocity_a_per_s=REAL_DRIFT_A_PER_S,
        )
        meta = self.sim.get_metadata()
        if (float(meta["resonance_frequency"]) != PUBLIC_CALIBRATION["f0_hz"]
                or float(meta["oscillation_amplitude"]) != PUBLIC_CALIBRATION["amplitude_pm"]):
            raise GuardViolation("TipVoxel metadata differs from the public calibration")

    def _real_obs(self, res: Any) -> dict[str, Any]:
        from dataclasses import asdict

        return sanitize_observation(asdict(res))

    # -- commands --------------------------------------------------------
    def reset(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.episode is not None:
            self.episode.poisoned = True
            raise GuardViolation("extra reset refused (exactly one unpaid anchor reset per episode)")
        x, y, z = check_finite_command(req["x"], req["y"], req["z"])
        ep = EpisodeLedger()
        if self.mode in TIPVOXEL_MODES:
            if self._episodes_opened >= 1:
                raise GuardViolation("one real episode per evaluator process")
            assert_real_xy_allowed(x, y)
            ep.on_reset(x, y, z)
            self.episode = ep
            self._episodes_opened += 1
            return {"ok": True, "obs": self._real_obs(self.sim.reset(x, y, z))}
        split, seed = check_seed(req["split"], req["case_seed"], fixture=self.mode == "fixture")
        if req["condition"] not in CONDITIONS:
            raise GuardViolation("unknown condition")
        if self.mode != "fixture":
            require_stage(self.completed, "synthetic", split)
        key = _stream_key(split, salt=self._salt, seal_evidence=self.seal)
        truth_seed = derive_stream_seed(key, split, seed, "truth")
        noise_seed = derive_stream_seed(key, split, seed, "noise")
        ep.on_reset(x, y, z)
        twin = build_synthetic_twin(truth_seed, noise_seed, req["condition"], self.noise_csv)
        del truth_seed, noise_seed, key
        self.episode, self.twin = ep, twin
        self.leak_carry = self._last_df * self.inject_leak
        obs = twin.reset(x, y, z)
        return {"ok": True, "obs": self._syn_obs(obs)}

    def _syn_obs(self, m: Any) -> dict[str, Any]:
        d = {k: getattr(m, k) for k in PUBLIC_OBS_FIELDS}
        d["frequency_shift_hz"] = float(d["frequency_shift_hz"]) + self.leak_carry
        return validate_observation(d)

    def measure_batch(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.episode is None:
            raise GuardViolation("measure before reset")
        out = []
        for p in req["points"]:
            x, y, z, dwell = check_finite_command(*p)
            if self.mode in TIPVOXEL_MODES:
                try:
                    assert_real_xy_allowed(x, y)
                except GuardViolation as exc:
                    self.episode.poisoned = True
                    self.episode.violations.append(str(exc))
                    raise
            self.episode.on_measure(dwell)
            if self.sim is not None:
                out.append(self._real_obs(self.sim.measure(x, y, z, dwell)))
            else:
                o = self._syn_obs(self.twin.measure(x, y, z, dwell))
                self._last_df = float(o["frequency_shift_hz"]) - self.leak_carry
                out.append(o)
        elapsed = out[-1]["time_s"]
        return {"ok": True, "obs_list": out, "elapsed_time_s": float(elapsed),
                "measurement_count": len(self.episode.dwells)}

    def close(self) -> dict[str, Any]:
        ep = self.episode or EpisodeLedger()
        summary = ep.summary()
        self.episode, self.twin = None, None
        return {"ok": True, "ledger": summary}


_FIXTURE_ARGS = {"--noise-csv": "noise_csv", "--tipvoxel-dir": "tipvoxel_dir", "--inject-leak": "inject_leak"}


def _parse_worker_args(argv: Sequence[str]) -> dict[str, Any]:
    allowed = {"--mode": "mode", **_FIXTURE_ARGS}
    out: dict[str, Any] = {}
    it = iter(argv)
    for flag in it:
        if flag not in allowed or allowed[flag] in out:
            raise GuardViolation("unknown or repeated worker argument")
        out[allowed[flag]] = next(it)
    if out.get("mode") not in ("synthetic", "real", "fixture", "fixture_real"):
        raise GuardViolation("bad worker mode")
    if out["mode"] in PRODUCTION_MODES and len(out) != 1:
        raise GuardViolation("production paths are pinned; worker path arguments refused")
    return out


def worker_main(argv: Sequence[str]) -> int:
    """Entry point inside the isolated evaluator subprocess. Exits non-zero on any protocol error."""
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        sys.stdout.write(strict_dumps({"ok": False, "error": "worker must run under python -I -B"}) + "\n")
        return 3
    out = sys.stdout
    try:
        args = _parse_worker_args(argv)
        worker = _Worker(args)
    except (GuardViolation, AssertionError) as exc:
        out.write(strict_dumps({"ok": False, "error": f"startup refused: {exc}"[:500]}) + "\n")
        out.flush()
        return 2
    except Exception as exc:  # pragma: no cover - defensive, still fail closed
        out.write(strict_dumps({"ok": False, "error": f"startup failed: {type(exc).__name__}"}) + "\n")
        out.flush()
        return 2
    out.write(strict_dumps({"ok": True, "public": public_info(worker.mode)}) + "\n")
    out.flush()
    stdin = sys.stdin.buffer
    while True:
        raw = stdin.readline(MAX_LINE_BYTES + 1)
        if not raw:
            return 0
        if len(raw) > MAX_LINE_BYTES or not raw.endswith(b"\n"):
            out.write(strict_dumps({"ok": False, "error": "request line exceeds bound"}) + "\n")
            out.flush()
            return 4
        try:
            req = validate_request(strict_loads(raw.rstrip(b"\n")), worker.mode)
        except GuardViolation as exc:
            out.write(strict_dumps({"ok": False, "error": f"protocol violation: {exc}"[:500]}) + "\n")
            out.flush()
            return 4
        cmd = req["cmd"]
        try:
            if cmd == "reset":
                resp = worker.reset(req)
            elif cmd == "measure_batch":
                resp = worker.measure_batch(req)
            else:
                resp = worker.close()
                out.write(strict_dumps(resp) + "\n")
                out.flush()
                if worker.mode == "real":
                    return 0
                continue
        except (GuardViolation, AssertionError) as exc:
            if worker.episode is not None:
                worker.episode.poisoned = True
            resp = {"ok": False, "error": f"guard: {exc}"[:500]}
        except Exception as exc:
            if worker.episode is not None:
                worker.episode.poisoned = True
            resp = {"ok": False, "error": f"evaluator error: {type(exc).__name__}"}
        out.write(strict_dumps(resp) + "\n")
        out.flush()


# ---------------------------------------------------------------------------
# Policy-side client
# ---------------------------------------------------------------------------

def launch_command(mode: str, src_dir: str, worker_argv: Sequence[str], pycache_dir: str | None) -> list[str]:
    """Pure: the exact evaluator command. TipVoxel modes always use the dedicated uv venv (L-3)."""
    if mode in TIPVOXEL_MODES:
        if pycache_dir is None:
            raise GuardViolation("TipVoxel modes need a private empty pycache_prefix")
        python = str(tipvoxel_venv_python())
        head = [python, "-I", "-B", "-X", f"pycache_prefix={pycache_dir}"]
    else:
        head = [sys.executable, "-I", "-B"]
    return [*head, "-c", _BOOT, src_dir, *worker_argv]


class EvaluatorClient:
    """Launch an isolated ``python -I -B`` evaluator and talk to it over strict JSON lines.

    Production modes (``synthetic``, ``real``) accept no path arguments: the worker uses the pinned
    layout of this checkout. TipVoxel modes run only in the dedicated uv venv. Any ambient
    ``MIC_3_5_SALT`` is popped from this (policy) process. For a production synthetic evaluator it is
    placed only in a one-shot environment dict handed to ``Popen`` and removed immediately after
    (MF4); the client keeps no reference to it.
    """

    def __init__(
        self,
        mode: str,
        *,
        noise_csv: str | Path | None = None,
        tipvoxel_dir: str | Path | None = None,
        masked_h5: str | Path | None = None,
        inject_leak: float = 0.0,
        timeout_s: float = 600.0,
    ) -> None:
        if mode in PRODUCTION_MODES and any(v is not None for v in (noise_csv, tipvoxel_dir, masked_h5)):
            raise GuardViolation("production paths are pinned; path arguments refused")
        if masked_h5 is not None:
            raise GuardViolation("fixture_real builds its own trusted fixture; external HDF5 refused")
        src_dir = str(Path(__file__).resolve().parents[1])
        argv = ["--mode", mode]
        for flag, val in (("--noise-csv", noise_csv), ("--tipvoxel-dir", tipvoxel_dir)):
            if val is not None:
                argv += [flag, str(Path(val).resolve())]  # the worker runs with cwd="/"
        if inject_leak:
            argv += ["--inject-leak", repr(float(inject_leak))]
        self.mode = mode
        self.transcript: list[bytes] = []
        self.timeout_s = timeout_s
        self._tmp = tempfile.mkdtemp(prefix="mic35_eval_")
        pyc = None
        env = evaluator_env()
        if mode in TIPVOXEL_MODES:
            if not tipvoxel_venv_python().is_file():
                shutil.rmtree(self._tmp, ignore_errors=True)
                raise GuardViolation("dedicated TipVoxel uv venv missing (L-3); run scripts/setup_afm_3_5_tipvoxel_venv.py")
            pyc = os.path.join(self._tmp, "pycache")
            os.mkdir(pyc)
            mpl = os.path.join(self._tmp, "mpl")
            os.mkdir(mpl)
            env.update({"MPLBACKEND": "Agg", "MPLCONFIGDIR": mpl})
        self.env_keys = tuple(sorted(env))
        cmd = launch_command(mode, src_dir, argv, pyc)
        self._stderr = tempfile.TemporaryFile()
        ambient = take_salt()
        if mode == "synthetic" and ambient is not None:
            env[SALT_ENV] = ambient
        try:
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr, env=env, cwd="/",
            )
        finally:
            env.pop(SALT_ENV, None)
            del env, ambient
        hello = self._read("hello")
        if hello["ok"] is not True:
            self.close_process()
            raise GuardViolation(f"evaluator refused to start: {hello['error']}")
        self.public = hello["public"]

    def _read(self, cmd: str) -> dict[str, Any]:
        assert self.proc.stdout is not None
        raw = self.proc.stdout.readline(MAX_LINE_BYTES + 1)
        self.transcript.append(raw)
        if not raw:
            raise GuardViolation("evaluator closed the channel")
        if len(raw) > MAX_LINE_BYTES or not raw.endswith(b"\n"):
            raise GuardViolation("evaluator response exceeds bound")
        return validate_response(strict_loads(raw.rstrip(b"\n")), cmd)

    def rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        validate_request(payload, self.mode)
        line = strict_dumps(payload).encode("utf-8") + b"\n"
        self.transcript.append(line)
        assert self.proc.stdin is not None
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        return self._read(payload["cmd"])

    def send_raw(self, raw: bytes) -> dict[str, Any] | None:
        """Test hook: send unvalidated bytes and return the parsed reply (or None on EOF)."""
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.transcript.append(raw)
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline(MAX_LINE_BYTES + 1)
        self.transcript.append(reply)
        return strict_loads(reply) if reply.strip() else None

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
            self._stderr.seek(0)
            self.transcript.append(self._stderr.read())
            self._stderr.close()
        if self.proc.stdout is not None:
            self.transcript.append(self.proc.stdout.read())
        shutil.rmtree(self._tmp, ignore_errors=True)
        return rc

    def __enter__(self) -> "EvaluatorClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close_process()


def anchor_reset(split: str | None = None, case_seed: int | None = None, condition: str | None = None) -> dict[str, Any]:
    req: dict[str, Any] = {"cmd": "reset", "x": ANCHOR_XYZ[0], "y": ANCHOR_XYZ[1], "z": ANCHOR_XYZ[2]}
    if split is not None:
        req.update({"split": split, "case_seed": case_seed, "condition": condition})
    return req


# ---------------------------------------------------------------------------
# same_schedule_determinism_and_guard: reversed-order comparison with a leak sentinel
# ---------------------------------------------------------------------------

def observation_matrix(obs_list: Iterable[Mapping[str, Any]]) -> np.ndarray:
    return np.array([[float(o[k]) for k in PUBLIC_OBS_FIELDS] for o in obs_list], dtype=float)


def determinism_leak_check(
    forward: Mapping[str, np.ndarray], reversed_: Mapping[str, np.ndarray], tol: float = 0.0
) -> dict[str, Any]:
    """Compare per-arm outputs from forward and reversed arm order. A diff > tol flags a leak."""
    if set(forward) != set(reversed_):
        raise GuardViolation("arm sets differ")
    diffs = {}
    for arm in sorted(forward):
        a, b = np.asarray(forward[arm]), np.asarray(reversed_[arm])
        if a.shape != b.shape:
            diffs[arm] = math.inf
            continue
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            diffs[arm] = math.inf
            continue
        diffs[arm] = float(np.max(np.abs(a - b))) if a.size else 0.0
    worst = max(diffs.values()) if diffs else 0.0
    return {"max_abs_diff": diffs, "worst": worst, "tol": tol, "leak_detected": bool(worst > tol)}
