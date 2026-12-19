"""Block `journal`: cost-of-pass per task, computed from the event bus (runs/events.jsonl): LLM calls, tokens, $,
twin seconds, iterations, first success, frozen or not."""
from __future__ import annotations

from collections import defaultdict

from . import bus

PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}   # $/MTok, claude-opus-5-5


def usd(e: dict) -> float:
    return (e.get("input_tokens", 0) * PRICE["input"] + e.get("output_tokens", 0) * PRICE["output"]
            + e.get("cache_read_input_tokens", 0) * PRICE["cache_read"]
            + e.get("cache_creation_input_tokens", 0) * PRICE["cache_write"]) / 1e6


def last_run() -> str | None:
    starts = [e["run"] for e in bus.events() if e.get("kind") == "run_start"]
    return starts[-1] if starts else None


def report(run: str | None = None, all_runs: bool = False) -> dict:
    """Cost per task for one run (default: the latest run), or summed over all runs."""
    agg = defaultdict(lambda: defaultdict(float))
    for e in bus.events(None if all_runs else (run or last_run())):
        if "task" not in e:
            continue
        a = agg[e["task"]]
        if e["kind"] == "answer" and e["src"] == "llm":
            a["llm_calls"] += 1
            a["usd"] += usd(e)
            a["tokens"] += e.get("input_tokens", 0) + e.get("output_tokens", 0)
        elif e["kind"] == "report" and e["src"] == "evaluator":
            a["evals"] += 1
            a["twin_seconds"] += e.get("twin_seconds", 0)
        elif e["kind"] == "frozen":
            a["frozen"] = 1
            a["holdout_success"] = e.get("holdout_success", 0)
    return {t: {k: round(v, 3) for k, v in a.items()} for t, a in agg.items()}
