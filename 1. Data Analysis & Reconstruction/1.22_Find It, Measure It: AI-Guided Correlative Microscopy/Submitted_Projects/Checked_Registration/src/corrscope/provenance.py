"""Provenance: a result we cannot regenerate from its metadata is not finished."""

from __future__ import annotations

import platform
import re
import subprocess
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import corrscope

REPO_ROOT = Path(corrscope.__file__).resolve().parents[2]
PACKAGES = {"numpy", "scipy", "scikit-image", "pyyaml", "typer", "matplotlib"}


def git_sha(repo: Path) -> str:
    """Resolved commit of a checkout, or ``"unknown"`` (also when the folder does not exist)."""
    if not Path(repo).is_dir():
        return "unknown"
    out = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD^{commit}"],
        cwd=repo, capture_output=True, text=True, check=False,
    )
    sha = out.stdout.strip()
    if out.returncode != 0 or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", sha) is None:
        return "unknown"
    return sha


def git_dirty(repo: Path) -> bool | None:
    """True when the checkout has changes; None when that cannot be determined."""
    out = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=repo, capture_output=True, text=True, check=False,
    )
    return bool(out.stdout.strip()) if out.returncode == 0 else None


def collect(
    config: dict[str, Any] | None = None,
    *,
    seed: int | None = None,
    upstream: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Versions, source state, upstream commits and the resolved run parameters, as JSON.

    ``upstream`` maps a name to a git checkout (none in this project); its commit is recorded
    because every score depends on the twin version.
    """
    versions = {
        dist.metadata["Name"].lower(): dist.version
        for dist in distributions()
        if dist.metadata["Name"] and dist.metadata["Name"].lower() in PACKAGES
    }
    return {
        "corrscope_version": corrscope.__version__,
        "package_versions": versions,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_sha": git_sha(REPO_ROOT),
        "git_dirty": git_dirty(REPO_ROOT),
        "upstream": {name: git_sha(Path(path)) for name, path in (upstream or {}).items()},
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config or {},
        "seed": seed,
    }
