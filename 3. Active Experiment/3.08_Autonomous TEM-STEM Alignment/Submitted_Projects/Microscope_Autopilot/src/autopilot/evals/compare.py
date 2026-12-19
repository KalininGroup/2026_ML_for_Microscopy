"""Routed-vs-pinned comparison of the skill foundry on one task (WP07).

Runs the same tournament three times with identical seeds, rounds and candidate
counts, differing only in the model routing:
  auto          every role on Nexus Auto
  pinned-small  every role pinned to the cheapest suitable chat model on the
                sourced price table (proxy for "smallest")
  pinned-large  every role pinned to the most expensive suitable chat model
                (proxy for "largest")

Prints a table for docs/RESULTS.md: condition, best mean score, model calls,
prompt/completion tokens, wall time, cost when priced, and the served-model mix
under auto. The pinned ids come from the live model list (docs/MODEL_ROSTER.md).

    .venv\\Scripts\\python.exe scripts\\run_compare.py --board tem-focus-stig --seeds 1-10
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import config
from .. import ledger as ledger_mod
from ..foundry.tournament import Tournament
from ..router import Router

# pinned ids from the live model list (WP01), chosen by the sourced price table
# (config/prices.toml): hy4-flash is the cheapest chat model ($0.07/$0.281 per 1M),
# kimi-k3 the most expensive ($3.00/$15.00). Embedding/reranker and the input-only
# rune model are not suitable for writing code.
PINNED_SMALL = "accounts/fireworks/models/hy4-flash"
PINNED_LARGE = "accounts/fireworks/models/kimi-k3"


def _pinned_roles(model: str) -> dict[str, config.Role]:
    return {name: replace(role, model=model, extra={}) for name, role in config.load_roles().items()}


def compare(
    board: str,
    seeds: list[int],
    *,
    out_root: str | Path = "runs/evals",
    n_strategies: int = 2,
    n_candidates: int = 2,
    rounds: int = 1,
    client: Any = None,
    conditions: dict[str, str | None] | None = None,
) -> list[dict]:
    """Run the tournament under each condition; return one result dict per condition."""
    conditions = conditions or {"auto": None, "pinned-small": PINNED_SMALL, "pinned-large": PINNED_LARGE}
    out_root = Path(out_root)
    rows: list[dict] = []
    for name, model in conditions.items():
        ledger = ledger_mod.Ledger(out_root / f"ledger-{board}-{name}.jsonl")
        roles = _pinned_roles(model) if model else None
        router = Router(ledger, roles=roles, client=client, run_id=f"cmp-{board}-{name}")
        t = Tournament(
            router, board, seeds, out_root=out_root / "foundry",
            n_strategies=n_strategies, n_candidates=n_candidates, rounds=rounds,
        )
        t0 = time.perf_counter()
        data = t.run()
        wall = round(time.perf_counter() - t0, 1)
        summary = ledger_mod.summarize(ledger_mod.read(ledger.path))
        calls = sum(m["calls"] for m in summary["by_model"].values())
        p_tokens = sum(m["prompt_tokens"] for m in summary["by_model"].values())
        c_tokens = sum(m["completion_tokens"] for m in summary["by_model"].values())
        rows.append({
            "condition": name,
            "pinned_model": model,
            "best_mean_score": (data["best"] or {}).get("mean_score"),
            "best_mean_acquisitions": (data["best"] or {}).get("mean_acquisitions"),
            "model_calls": calls,
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "wall_s": wall,
            "cost_usd": summary["total_cost_usd"],
            "served_mix": {m: v["calls"] for m, v in summary["by_model"].items()},
            "ledger": str(ledger.path),
            "leaderboard_json": str(t.out_dir / "leaderboard.json"),
        })
    return rows


def render(rows: list[dict]) -> str:
    """A markdown table for docs/RESULTS.md."""
    head = (
        "| condition | pinned model | best mean score | mean acquisitions | model calls | "
        "prompt tok | completion tok | wall s | cost USD | served mix | ledger |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    lines = []
    for r in rows:
        served = ", ".join(f"{m} x{n}" for m, n in sorted(r["served_mix"].items())) or "-"
        cost = f"{r['cost_usd']:.4f}" if r["cost_usd"] is not None else "not priced"
        lines.append(
            f"| {r['condition']} | {r['pinned_model'] or 'auto'} | {r['best_mean_score']} | "
            f"{r['best_mean_acquisitions']} | {r['model_calls']} | {r['prompt_tokens']} | "
            f"{r['completion_tokens']} | {r['wall_s']} | {cost} | {served} | `{r['ledger']}` |"
        )
    return head + "\n".join(lines)
