"""Checksums and atomic writes for local artifacts."""

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def _json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def encode(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, ensure_ascii=False, default=_json_scalar
    )


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def checksum(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, suffix=path.suffix
    ) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    with atomic(path) as temporary:
        temporary.write_text(encode(value) + "\n", encoding="utf-8")
