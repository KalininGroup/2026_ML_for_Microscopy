"""One place to choose Claude models and track credit use.

Roles:
  fast    -> cheap, high-volume steps (tip-height judging)       default claude-haiku-5-5
  default -> the main structure agent                              default claude-sonnet-5-5
  hard    -> difficult molecules / final answers (--hard flag)     default claude-opus-5-5

Override any role in .env: HRAFM_MODEL_FAST, HRAFM_MODEL, HRAFM_MODEL_HARD.
Every API call is appended to results/usage.csv (time, role, model, input/output tokens).
`python scripts/usage.py` prints the totals.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

DEFAULTS = {
    "fast": "claude-haiku-5-5",
    "default": "claude-sonnet-5-5",
    "hard": "claude-opus-5-5",
}
ENV = {"fast": "HRAFM_MODEL_FAST", "default": "HRAFM_MODEL", "hard": "HRAFM_MODEL_HARD"}
USAGE_FILE = Path(os.getenv("HRAFM_USAGE_FILE", "results/usage.csv"))


def pick(role: str = "default") -> str:
    """Model id for a role, honouring .env overrides."""
    if role not in DEFAULTS:
        raise ValueError(f"unknown role {role!r}; use one of {list(DEFAULTS)}")
    return os.getenv(ENV[role]) or DEFAULTS[role]


def log_usage(resp, role: str, what: str = "") -> None:
    """Append one row per API response. Never raises: logging must not break a run."""
    try:
        u = getattr(resp, "usage", None)
        USAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        new = not USAGE_FILE.exists()
        with USAGE_FILE.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time", "role", "model", "what", "input_tokens", "output_tokens"])
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), role, getattr(resp, "model", ""),
                        what, getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0)])
    except Exception:
        pass
