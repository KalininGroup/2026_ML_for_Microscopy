"""Append-only logs, one folder per variant: logs/<variant>/<file>. One line per event.
Never delete lines (failed tries stay). Separate folders mean the b1/b2/b3 branches never touch
the same file, so they merge into main without conflicts.

Files per variant: runs.jsonl, decisions.jsonl (agents), llm_calls.jsonl (agents),
test_results.jsonl, val_results.jsonl, time_log.csv (by hand)."""
import json
import platform
import subprocess
import time
from datetime import datetime, timezone

from .spec import ROOT

LOG_DIR = ROOT / "logs"
VARIANTS = ("b0", "b1", "b2", "b3")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def hardware():
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        gpu = "unknown"
    return f"{platform.node()} | {gpu}"


def path(variant, filename):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    return LOG_DIR / variant / filename


def append(variant, filename, record):
    p = path(variant, filename)
    p.parent.mkdir(parents=True, exist_ok=True)
    record.setdefault("timestamp", now())
    with open(p, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def read(variant, filename):
    p = path(variant, filename)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def new_run_id(variant):
    return f"{variant}-{time.strftime('%Y%m%d-%H%M%S')}"
