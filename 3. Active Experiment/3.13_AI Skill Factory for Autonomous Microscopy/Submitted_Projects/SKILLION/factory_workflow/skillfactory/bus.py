"""Event bus. Every message between two blocks is emitted here and appended as one JSON line to
runs/events.jsonl. That file is at once:
  - the journal (LLM calls, tokens, twin seconds: cost-of-pass),
  - the live feed of the dashboard (which tails it),
  - the replay of a run.

Child processes (the evaluator sandbox) write to the same file: O_APPEND writes of one short line are atomic.

    bus.emit("prompt", "llm", "request", chars=12000)      # an edge src -> dst
    bus.status("evaluator", "busy", "seed 3/5")             # a node's state
    with bus.context(task="tem_autofocus", it=2): ...       # fields added to every event
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid

from . import config

_lock = threading.Lock()
_ctx: dict = json.loads(os.environ.get("SF_CONTEXT", "{}"))
RUN_ID = os.environ.get("SF_RUN_ID") or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]


def path():
    return config.RUNS / "events.jsonl"


def emit(src: str, dst: str | None = None, kind: str = "", **data) -> dict:
    e = {"ts": round(time.time(), 3), "run": RUN_ID, "src": src, "dst": dst, "kind": kind, **_ctx, **data}
    line = (json.dumps(e, default=str) + "\n").encode()
    config.RUNS.mkdir(parents=True, exist_ok=True)
    with _lock:
        fd = os.open(path(), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    return e


def status(node: str, state: str, text: str = "", **data):
    """state: idle | busy | ok | fail."""
    return emit(node, None, "status", state=state, text=text, **data)


@contextlib.contextmanager
def context(**fields):
    old = dict(_ctx)
    _ctx.update(fields)
    try:
        yield
    finally:
        _ctx.clear()
        _ctx.update(old)


def child_env() -> dict:
    """Environment for a child process so that its events join this run."""
    env = dict(os.environ)
    env.update(SF_CONTEXT=json.dumps(_ctx), SF_RUN_ID=RUN_ID, SF_RUNS=str(config.RUNS))
    return env


def events(run: str | None = None):
    p = path()
    if not p.exists():
        return []
    out = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return [e for e in out if run is None or e.get("run") == run]
