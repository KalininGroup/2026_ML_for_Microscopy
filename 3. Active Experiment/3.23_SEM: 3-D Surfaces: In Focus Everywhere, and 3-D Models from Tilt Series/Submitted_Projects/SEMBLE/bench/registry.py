"""Solver discovery: ``solvers/<name>/solver.py`` exports ``SOLVER``. Only these can be run (no arbitrary code)."""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import threading
from pathlib import Path

from .env import REPO_ROOT, mlm3

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
# One load at a time: a module is in sys.modules while it executes, so a second request during a slow first load
# (the web app lists every solver at once after a restart) would get it without SOLVER yet.
_LOAD_LOCK = threading.RLock()


def solvers_dir() -> Path:
    return Path(os.environ.get("BENCH_SOLVERS_DIR", REPO_ROOT / "solvers"))


def names() -> list:
    d = solvers_dir()
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir() if NAME_RE.match(p.name) and (p / "solver.py").is_file())


def load(name: str):
    """The SOLVER object of solvers/<name>/solver.py."""
    if not NAME_RE.match(name or "") or name not in names():
        raise ValueError("unknown solver: %s (known: %s)" % (name, ", ".join(names()) or "none"))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    mlm3()                                      # solvers import mlm3.sem at the top
    mod_name = "bench_solver_%s" % name
    with _LOAD_LOCK:
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
        else:
            spec = importlib.util.spec_from_file_location(mod_name, solvers_dir() / name / "solver.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            try:
                spec.loader.exec_module(mod)
            except BaseException:
                del sys.modules[mod_name]
                raise
    solver = getattr(mod, "SOLVER", None)
    if solver is None:
        raise ValueError("solvers/%s/solver.py does not export SOLVER" % name)
    return solver


def supports(solver, task: str) -> bool:
    fam = task.split("-")[0]
    return fam in tuple(getattr(solver, "tasks", ())) or task in tuple(getattr(solver, "tasks", ()))


def merge_params(solver, overrides: dict | None) -> dict:
    """Defaults of the solver updated by overrides. Unknown names are an error; numbers keep the default's type."""
    defaults = dict(getattr(solver, "params", {}) or {})
    out = dict(defaults)
    for k, v in (overrides or {}).items():
        if k not in defaults:
            raise ValueError("unknown parameter %s (known: %s)" % (k, ", ".join(sorted(defaults)) or "none"))
        d = defaults[k]
        try:
            if isinstance(d, bool):
                v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            elif isinstance(d, int):
                v = int(v)
            elif isinstance(d, float):
                v = float(v)
        except (TypeError, ValueError):
            raise ValueError("parameter %s must be a %s" % (k, type(d).__name__))
        out[k] = v
    return out


def describe(name: str) -> dict:
    s = load(name)
    readme = solvers_dir() / name / "README.md"
    summary = ""
    if readme.is_file():
        paras = [p.strip() for p in readme.read_text(encoding="utf-8").split("\n\n")]
        summary = next((p for p in paras if p and not p.startswith("#")), "")
    return {"name": name, "label": getattr(s, "label", name), "tasks": list(getattr(s, "tasks", ())), "params": dict(getattr(s, "params", {}) or {}),
            "summary": summary}
