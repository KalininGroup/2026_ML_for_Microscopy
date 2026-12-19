"""Freeze records: what unlocks protected labels, and how it is checked.

Two records exist in the protocol.

* ``reports/frozen/gpt01_content_models.json`` (decision D-013): the gpt0 / gpt1 models
  fitted on set-A DEV. A valid record unlocks the ``gpt2`` labels.
* ``configs/final_eval_frozen.json`` (decision D-012): the complete final evaluation.
  A valid record unlocks the LOCKED steps (70-99).

The existence of a file unlocks nothing. A record must declare the expected schema and
status, name the decision that authorised it, carry a seal (SHA-256 of its own content)
that still matches, and list hashes of the data it was made from. Applying a record
(``strict=True``) additionally requires that the code, configuration and protocol
document it lists are byte-identical to the files on disk.

This is a logical protection against accidental or premature use. It is not a
cryptographic one: whoever can write files can also write a consistent record. The
audit trail is the git commit of the record.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

GPT01_FREEZE_FILE = Path("reports/frozen/gpt01_content_models.json")
FINAL_FREEZE_FILE = Path("configs/final_eval_frozen.json")
GPT01_SCHEMA = "dmf.gpt01_freeze/1"
FINAL_SCHEMA = "dmf.final_eval_freeze/1"
FROZEN = "FROZEN"
ACCESS_LOG = Path("reports/label_access_log.jsonl")
_SEAL = "record_sha256"
_REQUIRED = ("schema", "status", "created", "authorisation", "config", "config_sha256",
             "code_sha256", "protocol_sha256", "data_sha256", "feature_names", "models", "roles")


class LockedDataError(RuntimeError):
    """Raised when code asks for labels the protocol does not yet allow."""


class FreezeError(LockedDataError):
    """Raised when a freeze record is missing, malformed, altered or out of date."""


# ------------------------------------------------------------------------------ hashing
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def hash_files(root: Path, paths) -> dict[str, str]:
    """SHA-256 of files given relative to ``root``, keyed by POSIX relative path."""
    return {Path(p).as_posix(): sha256_file(Path(root) / p) for p in sorted(map(str, paths))}


def data_hashes(data_dir: Path) -> dict[str, str]:
    """SHA-256 of every raw challenge file (traces and the AFM scan) in ``data_dir``."""
    files = sorted(p for p in Path(data_dir).iterdir() if p.suffix in (".pkl", ".ibw"))
    return {p.name: sha256_file(p) for p in files}


def _canonical(record: dict) -> bytes:
    body = {k: v for k, v in record.items() if k != _SEAL}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def seal(record: dict) -> dict:
    """Return the record with the SHA-256 of its own canonical content attached."""
    record = json.loads(json.dumps(record))  # plain JSON types only, as they will be read back
    return {**record, _SEAL: hashlib.sha256(_canonical(record)).hexdigest()}


def write_once(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically; fail if ``path`` already exists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    try:
        os.link(tmp, path)  # atomic, and raises FileExistsError instead of replacing
    except FileExistsError:
        raise FileExistsError(f"{path} already exists; it is never overwritten") from None
    finally:
        tmp.unlink()


def run_metadata(root: Path) -> dict:
    """When and from which commit something was run. Git fields are None outside a repository."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain")
    return {"time": datetime.now(ZoneInfo("Europe/Stockholm")).isoformat(timespec="seconds"),
            "git_commit": git("rev-parse", "HEAD"),
            "git_uncommitted": None if status is None else status.splitlines()}


# --------------------------------------------------------------------------- verification
def _check_models(record: dict) -> None:
    from . import transfer  # local import: transfer does not depend on this module

    names, models = record["feature_names"], record["models"]
    for key, m in models.items():
        if "pointer" in m:
            if m["pointer"] not in models or "pointer" in models[m["pointer"]]:
                raise FreezeError(f"model {key}: pointer to a missing or indirect model")
            continue
        if m.get("representation") not in transfer.REPRESENTATIONS:
            raise FreezeError(f"model {key}: unknown representation")
        if m.get("columns") != transfer.columns(m["representation"], names):
            raise FreezeError(f"model {key}: feature columns or their order differ from the feature list")
        arrays = [np.asarray(m.get(k, []), dtype=float) for k in ("mean", "scale", "coef")]
        if any(a.shape != (len(m["columns"]),) or not np.isfinite(a).all() for a in arrays) or (arrays[1] <= 0).any():
            raise FreezeError(f"model {key}: mean, scale or coefficients are missing, misshapen or not finite")

    def keys_of(node):
        if isinstance(node, str):
            return [node]
        return [k for v in (node.values() if isinstance(node, dict) else node) for k in keys_of(v)]

    missing = [k for k in keys_of(record["roles"]) if k not in models]
    if missing:
        raise FreezeError(f"roles name models that are not in the record: {missing}")


def verify(
    root: Path,
    kind: str,
    data_dir: Path,
    data_files=None,
    strict: bool = False,
) -> dict:
    """Load a freeze record and check it; return the record or raise ``FreezeError``.

    kind       : "gpt01" or "final".
    data_files : names of raw files whose hashes must match the record (None = all listed).
    strict     : also require the listed code, config and protocol files to be unchanged.
                 Used when the frozen models are *applied*; reading labels afterwards for
                 new, separately reported work needs only the non-strict check.
    """
    rel, schema = {"gpt01": (GPT01_FREEZE_FILE, GPT01_SCHEMA), "final": (FINAL_FREEZE_FILE, FINAL_SCHEMA)}[kind]
    path = Path(root) / rel
    if not path.exists():
        raise FreezeError(f"{rel} does not exist")
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise FreezeError(f"{rel} is not valid JSON: {exc}") from None
    if not isinstance(record, dict):
        raise FreezeError(f"{rel} is not a freeze record")
    missing = [k for k in _REQUIRED + (_SEAL,) if k not in record]
    if missing:
        raise FreezeError(f"{rel} lacks required fields: {missing}")
    if record["schema"] != schema or record["status"] != FROZEN:
        raise FreezeError(f"{rel}: schema/status is {record['schema']!r}/{record['status']!r}, "
                          f"expected {schema!r}/{FROZEN!r}")
    auth = record["authorisation"]
    if not (isinstance(auth, dict) and auth.get("decision") and auth.get("by")):
        raise FreezeError(f"{rel} does not name the decision that authorised it")
    if hashlib.sha256(_canonical(record)).hexdigest() != record[_SEAL]:
        raise FreezeError(f"{rel} has been altered since it was sealed")
    _check_models(record)

    recorded = record["data_sha256"]
    wanted = list(recorded) if data_files is None else list(data_files)
    for name in wanted:
        if name not in recorded:
            raise FreezeError(f"{rel} records no hash for data file {name}")
        if not (Path(data_dir) / name).is_file() or sha256_file(Path(data_dir) / name) != recorded[name]:
            raise FreezeError(f"data file {name} differs from the one the record was made from")

    if strict:
        if not record["code_sha256"]:
            raise FreezeError(f"{rel} lists no code files")
        listed = {**record["code_sha256"], **record["protocol_sha256"], **record["config_sha256"]}
        changed = [f for f, h in listed.items()
                   if not (Path(root) / f).is_file() or sha256_file(Path(root) / f) != h]
        for f in record["config_sha256"]:
            if f not in changed and json.loads((Path(root) / f).read_text()) != record["config"]:
                changed.append(f)
        if changed:
            raise FreezeError(f"files changed since {rel} was sealed: {sorted(changed)}")
    return record


def log_access(root: Path, entry: dict) -> None:
    """Append one line to the protected-label access log (who read what, when, from which commit)."""
    path = Path(root) / ACCESS_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps({**run_metadata(root), **entry}) + "\n")
