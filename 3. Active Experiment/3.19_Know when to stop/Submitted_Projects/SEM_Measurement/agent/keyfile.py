"""API key: read ONLY when creating the client, from a file OUTSIDE the repo. It is never printed,
never copied into the project and never exported to the environment.

Order: ANTHROPIC_API_KEY (if present in the environment) → file at ANTHROPIC_KEY_FILE →
D:/Proyectos/anthropic_key.txt (default, parent folder of the repo).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KEY_FILE = ROOT.parent / "anthropic_key.txt"


def key_file() -> Path:
    return Path(os.environ.get("ANTHROPIC_KEY_FILE", DEFAULT_KEY_FILE))


def key_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY")) or key_file().is_file()


def make_client(**kw):
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        f = key_file().resolve()
        if ROOT in f.parents:
            raise RuntimeError("The key file must not be inside the repository.")
        if not f.is_file():
            raise RuntimeError(f"No key found: neither ANTHROPIC_API_KEY nor the file {f}.")
        key = f.read_text(encoding="utf-8-sig").strip()
    if not key:
        raise RuntimeError("The key file is empty.")
    return anthropic.Anthropic(api_key=key, **kw)
