"""Reuse earlier measurements unless something they depend on has changed.

Each cached row records
  cache_version  a fingerprint of the code (and settings) that computed it
  file_stamp     the size and modification time of the input file(s)

A row is reused only if both still match. So a measurement is redone when
  - the preprocessing or measuring code is edited,
  - a setting it depends on changes (for example the placenta subsampling step),
  - its input file is replaced or edited,
  - or the cache file is deleted or cannot be read.
Settings that only affect the model, such as the list of cues it uses, do not
invalidate the cache, because every cue is always measured.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd

from .config import CACHE_DIR

KEYS = ["cache_version", "file_stamp"]


def code_version(modules, settings=()):
    """Fingerprint of the source files of `modules` and of `settings`."""
    h = hashlib.sha256()
    for module in modules:
        h.update(Path(module.__file__).read_bytes())
    h.update(json.dumps(list(settings), default=str).encode())
    return h.hexdigest()[:16]


def file_stamp(*paths):
    """Size and modification time of each file; 'missing' if it is not there."""
    parts = []
    for path in paths:
        try:
            st = Path(path).stat()
            parts.append(f"{st.st_size}:{st.st_mtime_ns}")
        except (OSError, TypeError):
            parts.append("missing")
    return "|".join(parts)


def cache_path(name):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def load(path, version, stamps, needed=()):
    """Cached rows that are still valid. `stamps` maps file name -> current stamp.

    Returns an empty table if the cache is missing, unreadable, written by an
    older format, or lacks a needed column."""
    empty = pd.DataFrame(columns=["file", *KEYS])
    if not path.exists():
        return empty
    try:
        table = pd.read_csv(path, dtype={k: str for k in KEYS})
    except Exception:
        return empty
    if not {"file", *KEYS, *needed} <= set(table.columns):
        return empty
    current = table["file"].map(stamps)
    valid = (table["cache_version"] == version) & (table["file_stamp"] == current)
    return table[valid].reset_index(drop=True)
