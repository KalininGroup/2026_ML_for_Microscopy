"""Code version and timestamps for manifests and the score log."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone

from . import REPO_ROOT


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                             timeout=20, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_version() -> str:
    """Short commit hash, with ``+uncommitted`` when tracked or new files differ from it."""
    commit = _git("rev-parse", "--short", "HEAD") or "no-git"
    dirty = bool(_git("status", "--porcelain"))
    return f"{commit}+uncommitted" if dirty else commit


def now_utc() -> str:
    """Current time, ISO 8601 in UTC to the second."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
