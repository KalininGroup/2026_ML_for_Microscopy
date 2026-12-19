"""Flight recorder: an append-only JSONL ledger of every model call and instrument command.

One row per step. The same file backs the replay viewer, the cost tables and the
"which model did what" figures, so every field here is part of the public contract.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

FIELDS = (
    "ts",                 # unix seconds, set by the ledger
    "run_id",             # one id per flight or workshop session
    "board",              # e.g. "mock", "tem-focus-stig", "corrector-ronch", "sem"
    "seed",               # board seed, or None
    "step",               # integer step index inside the run
    "kind",               # "labour" | "judgement" | "no-model"
    "role",               # role name from config/roles.toml, or None for no-model steps
    "requested_model",    # what we asked for ("auto" unless a role pins a model)
    "served_model",       # what the API says answered (response.model)
    "prompt_tokens",
    "completion_tokens",
    "latency_ms",
    "cost_usd",           # None unless a price table is configured; never guessed
    "command",            # instrument command as a dict, or a short label for model steps
    "gate",               # "allowed" | "blocked: <reason>" | None
    "score_before",
    "score_after",
    "note",
)

KINDS = ("labour", "judgement", "no-model")


class Ledger:
    """Append-only JSONL writer. Safe to reopen: rows are appended, never rewritten."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._step = 0

    def record(self, **fields: Any) -> dict:
        unknown = set(fields) - set(FIELDS)
        if unknown:
            raise KeyError(f"unknown ledger fields: {sorted(unknown)}")
        kind = fields.get("kind")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        row = {name: None for name in FIELDS}
        row.update(fields)
        row["ts"] = round(time.time(), 3)
        if row["step"] is None:
            row["step"] = self._step
        self._step = int(row["step"]) + 1
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        return row


def read(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize(rows: Iterable[dict]) -> dict:
    """Totals per served model and per step kind. Cost stays None when no row has a cost."""
    by_model: dict[str, dict] = defaultdict(
        lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0, "cost_usd": None}
    )
    by_kind: dict[str, int] = defaultdict(int)
    blocked = 0
    n = 0
    for row in rows:
        n += 1
        by_kind[row.get("kind") or "?"] += 1
        if str(row.get("gate") or "").startswith("blocked"):
            blocked += 1
        if row.get("kind") == "no-model":
            continue
        m = by_model[row.get("served_model") or "unknown"]
        m["calls"] += 1
        m["prompt_tokens"] += row.get("prompt_tokens") or 0
        m["completion_tokens"] += row.get("completion_tokens") or 0
        m["latency_ms"] += row.get("latency_ms") or 0
        if row.get("cost_usd") is not None:
            m["cost_usd"] = (m["cost_usd"] or 0.0) + float(row["cost_usd"])
    costs = [m["cost_usd"] for m in by_model.values() if m["cost_usd"] is not None]
    return {
        "rows": n,
        "by_kind": dict(by_kind),
        "blocked_commands": blocked,
        "by_model": {k: dict(v) for k, v in by_model.items()},
        "total_cost_usd": round(sum(costs), 6) if costs else None,
    }
