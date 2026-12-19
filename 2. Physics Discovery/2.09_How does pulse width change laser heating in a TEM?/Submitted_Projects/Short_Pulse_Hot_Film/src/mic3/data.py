"""Shared dataset & starter-CSV resolution across laptop, Google Colab, labcl, and fresh clones."""

from __future__ import annotations

import os
from pathlib import Path

BUNDLED_STARTER_DIR = Path(__file__).resolve().parent / "starter_data"


def resolve_data_dir(default_subdir: str = "data") -> Path:
    """Resolve the challenge data directory without hardcoding machine paths.

    Checks ``$MIC3_DATA_DIR`` first, then ``./data`` relative to cwd or repo root,
    falling back to ``/content/data`` when running in Google Colab.
    """
    env_dir = os.environ.get("MIC3_DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    cwd_candidate = Path.cwd() / default_subdir
    if cwd_candidate.exists():
        return cwd_candidate.resolve()

    repo_candidate = Path(__file__).resolve().parents[2] / default_subdir
    if repo_candidate.exists():
        return repo_candidate.resolve()

    colab_candidate = Path("/content") / default_subdir
    if Path("/content").exists():
        colab_candidate.mkdir(parents=True, exist_ok=True)
        return colab_candidate

    cwd_candidate.mkdir(parents=True, exist_ok=True)
    return cwd_candidate.resolve()


def resolve_starter_file(filename: str, data_dir: Path | str | None = None) -> Path:
    """Resolve a starter-kit CSV, preferring <data_dir>/starter/ and falling back to bundled data.

    Ensures fresh git clones or empty ``--data-dir`` invocations never fail on missing starter CSVs.
    """
    if data_dir is not None:
        candidate = Path(data_dir) / "starter" / filename
        if candidate.exists():
            return candidate.resolve()

    default_dir = resolve_data_dir()
    candidate = default_dir / "starter" / filename
    if candidate.exists():
        return candidate.resolve()

    bundled = BUNDLED_STARTER_DIR / filename
    if bundled.exists():
        return bundled.resolve()

    raise FileNotFoundError(
        f"Starter file '{filename}' not found in '{candidate.parent}' or bundled '{BUNDLED_STARTER_DIR}'."
    )
