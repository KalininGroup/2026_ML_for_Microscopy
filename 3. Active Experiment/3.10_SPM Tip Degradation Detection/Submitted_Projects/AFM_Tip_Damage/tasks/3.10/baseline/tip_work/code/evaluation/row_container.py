"""Authenticated AFM row containers and their prediction-gated organizer reader."""

from contextlib import contextmanager
import hashlib
import hmac
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import harness

MAGIC = b"AFMROW01"
HEADER = struct.Struct(">8sBII16s")
# Public, intentionally recoverable. Only hidden containers have a secret master key.
PRACTICE_KEY = hashlib.sha256(b"AFMROW01 public practice").digest()


class ContainerError(ValueError):
    """Invalid container, metadata binding, or key."""


def create_key(path):
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(os.urandom(32))


def read_key(path):
    if path is None:
        return None
    key = Path(path).read_bytes()
    if len(key) != 32:
        raise ContainerError("expected a 32-byte organizer key")
    return key


def _context(header, info):
    metadata = json.dumps(info, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return header + hashlib.sha256(metadata.encode()).digest()


def _first_key(master, context):
    return hmac.digest(PRACTICE_KEY if master is None else master, context, "sha256")


def _next_key(key, record):
    return hmac.digest(key, b"next" + record[-16:], "sha256")


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_info(entry, shape):
    angle = entry.get("scan_angle_deg", 0)
    if angle not in (0, 90):
        raise ContainerError("scan_angle_deg must be 0 or 90")
    return dict(harness.public_info(entry, shape), scan_angle_deg=angle)


def _write_frame(out, entry, trace, retrace, master):
    if (trace.ndim != 2 or retrace.shape != trace.shape or trace.size == 0
            or any(a.dtype.kind != "f" or a.dtype.itemsize != 4 for a in (trace, retrace))
            or not all(np.isfinite(a).all() for a in (trace, retrace))):
        raise ContainerError("expected two finite float32 channels of equal nonempty 2D shape")
    header = HEADER.pack(MAGIC, int(master is not None), *trace.shape, os.urandom(16))
    info = scan_info(entry, trace.shape)
    context = _context(header, info)
    key = _first_key(master, context)
    out.write(header)
    for y, rows in enumerate(zip(trace, retrace)):
        payload = np.asarray(rows, dtype="<f4").tobytes()
        record = AESGCM(key).encrypt(y.to_bytes(12, "big"), payload, context)
        out.write(record)
        key = _next_key(key, record)
    return info


def pack_split(manifest, destination, master=None):
    """Publish a new complete pack beside its staging directory after input hash checks."""
    manifest, destination = Path(manifest), Path(destination)
    entries = json.loads(manifest.read_text())
    if not entries or destination.exists():
        raise ValueError("pack needs a nonempty manifest and a new destination")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".afm-pack-", dir=destination.parent))
    public = []
    try:
        for entry in entries:
            name = entry["scan_id"]
            if not name or name in (".", "..") or Path(name).name != name:
                raise ValueError("invalid scan_id")
            if master is None and (entry.get("split") not in ("train", "val")
                                   or "degradation_class" not in entry):
                raise ValueError("practice packaging requires labelled train or val inputs")
            source = manifest.parent / entry["file"]
            if _file_hash(source) != entry["sha256"]:
                raise ContainerError(f"{name}: input SHA-256 differs from source manifest")
            target = stage / (name + ".afmr")
            with np.load(source, allow_pickle=False) as archive, target.open("xb") as out:
                info = _write_frame(out, entry, archive["height_trace"], archive["height_retrace"], master)
            public.append(dict(info, file=target.name, sha256=_file_hash(target)))
        (stage / "manifest.json").write_text(json.dumps(public, indent=2) + "\n")
        stage.rename(destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return len(public)


class GatedRows:
    def __init__(self, source, entry, master):
        self._source = source
        header = source.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ContainerError("truncated header")
        magic, hidden, ny, nx, _ = HEADER.unpack(header)
        if magic != MAGIC or hidden != int(master is not None):
            raise ContainerError("incompatible container or key mode")
        self.shape = ny, nx
        self._size = 8 * nx + 16
        if (not ny or not nx or self.shape != (entry["n_lines"], entry["n_columns"])
                or os.fstat(source.fileno()).st_size != HEADER.size + ny * self._size):
            raise ContainerError("unexpected scan dimensions or file length")
        self.info = scan_info(entry, self.shape)
        self._context = _context(header, self.info)
        self._key = _first_key(master, self._context)
        self._digest = hashlib.sha256(header)
        self._expected_hash = entry["sha256"]
        self._pending_key = None
        self._y = 0

    def next_line(self):
        if self._pending_key is not None:
            raise harness.ProtocolError("submit the current prediction before requesting a row")
        if self._y >= self.shape[0]:
            raise StopIteration
        record = self._source.read(self._size)
        try:
            payload = AESGCM(self._key).decrypt(self._y.to_bytes(12, "big"), record, self._context)
        except InvalidTag as error:
            raise ContainerError(f"authentication failed at row {self._y}") from error
        self._digest.update(record)
        if self._y + 1 == self.shape[0] and self._digest.hexdigest() != self._expected_hash:
            raise ContainerError("container SHA-256 differs from manifest")
        self._pending_key = _next_key(self._key, record)
        arrays = np.frombuffer(payload, dtype="<f4").reshape(2, self.shape[1])
        return self._y, arrays[0], arrays[1]

    def submit(self, y, result):
        if self._pending_key is None or y != self._y:
            raise harness.ProtocolError("prediction must identify the outstanding row")
        checked = harness._checked_step(result, y)
        self._key, self._pending_key = self._pending_key, None
        self._y += 1
        return checked


@contextmanager
def open_rows(path, entry, master=None):
    with Path(path).open("rb") as stream:
        yield GatedRows(stream, entry, master)
