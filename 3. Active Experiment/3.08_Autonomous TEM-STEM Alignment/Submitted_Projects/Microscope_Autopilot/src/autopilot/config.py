"""Roles and settings. A role names a kind of work; the roster maps it to a model id.

The default model id for every role is "auto" (Nexus Auto picks). A role may pin a
specific model only after a bake-off recorded in docs/MODEL_ROSTER.md shows it wins.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BASE_URL = "https://api.fireworks.ai/inference/v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
ROLES_FILE = REPO_ROOT / "config" / "roles.toml"


def _load_env_file() -> None:
    """Load KEY=VALUE lines from the repo's .env into os.environ (existing vars win).

    Values are never logged or printed. Comments and blank lines are skipped.
    """
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError:
        pass  # unreadable .env: behave as if absent


_load_env_file()


@dataclass(frozen=True)
class Role:
    name: str
    kind: str                      # "labour" or "judgement"
    model: str = "auto"
    max_tokens: int = 2048
    temperature: float | None = None
    extra: dict = field(default_factory=dict)   # passed through as extra_body (effort etc.)
    notes: str = ""


def load_roles(path: str | Path | None = None) -> dict[str, Role]:
    path = Path(path) if path else ROLES_FILE
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    roles = {}
    for name, spec in raw.get("roles", {}).items():
        if spec.get("kind") not in ("labour", "judgement"):
            raise ValueError(f"role {name}: kind must be 'labour' or 'judgement'")
        roles[name] = Role(name=name, **spec)
    return roles


def load_prices(path: str | Path | None = None) -> dict[str, dict]:
    """Optional price table: {model_id: {"input": usd_per_1M, "output": usd_per_1M}}.

    Returns {} when the file is absent. Prices are never guessed in code.
    """
    path = Path(path) if path else ROLES_FILE.with_name("prices.toml")
    if not path.exists():
        return {}
    with path.open("rb") as fh:
        return tomllib.load(fh).get("prices", {})


def base_url() -> str:
    return os.environ.get("NEXUS_BASE_URL", DEFAULT_BASE_URL)


def api_key() -> str:
    key = os.environ.get("FIREWORKS_API_KEY")
    if not key:
        raise RuntimeError("FIREWORKS_API_KEY is not set. Put it in .env (never commit it).")
    return key
