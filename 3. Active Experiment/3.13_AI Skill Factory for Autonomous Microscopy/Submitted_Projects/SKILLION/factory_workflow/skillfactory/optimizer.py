"""Block `optimizer`: tunes SKILL["parameters"] on the twin with no LLM call (grid / Nelder-Mead, decision 0002).

v1: stub. It records the request and returns the skill unchanged; the search itself comes with the skills."""
from __future__ import annotations

from . import bus


def tune(path, code: str, ev: dict, cfg):
    bus.status("optimizer", "busy", "stub: no tuning in v1")
    bus.emit("optimizer", "orchestrator", "params", changed=False)
    bus.status("optimizer", "idle")
    return None                                              # (new_path, new_ev) once implemented
