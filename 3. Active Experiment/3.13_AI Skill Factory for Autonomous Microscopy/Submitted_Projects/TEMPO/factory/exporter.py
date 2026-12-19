"""Standalone skill export + compliance check.

An exported skill must satisfy the official challenge contract: one .py per task defining ``SKILL = {...}`` and
``run(microscope, **params) -> dict``; only vendor AutoScript calls and numpy/scipy/scikit-image; no LLM, no network,
no twin-only ``twin.*`` calls, no file/environment/subprocess access, no import of this factory.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path

from . import __version__
from .config import ROOT, dump_json
from .specs import SPECS

ALLOWED_ROOTS = {"numpy", "scipy", "skimage", "math", "time", "itertools", "functools", "collections", "typing", "dataclasses",
                 "statistics", "autoscript_tem_microscope_client", "__future__"}
FORBIDDEN_NAMES = {"eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals"}
FORBIDDEN_TEXT = ("twin.", "ANTHROPIC", "api.anthropic", "os.environ", "mlm3", "factory.")
SKILL_KEYS = {"name", "task", "instrument", "description", "parameters"}

PROVENANCE = {   # release V5.1-public (see docs/PROVENANCE.md and results/provenance.csv)
    "tem_autofocus": "Control V4 adaptive 13-14 frame autofocus (team-engineered; unchanged in V5 and V5.1; no model-written code in this file)",
    "eucentric_height": "Control V4 'E2' height control (team-engineered; unchanged in V5 and V5.1; no model-written code in this file)",
    "center_c2_aperture": "Control V4 six-setting median aperture centering (team-engineered) with the walk target re-derived for public main "
                          "by a factory-side twin calibration (V5.1, deterministic, 2026-12-17); no model-written code in this file",
    "find_particles": "Vision V5 detector (team-engineered; replaces the V4 file that contained a model-written choose() kernel; no model-written code in this file)",
    "raster_count": "Control V4 registered two-image raster stitching (team-engineered; unchanged in V5 and V5.1; earlier model-written kernel recorded in experiments/refined_factory)",
}


def check_skill_file(path: Path, task: str | None = None) -> list[str]:
    """Return a list of contract violations (empty = compliant)."""
    src = Path(path).read_text()
    v: list[str] = []
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods = [n.module or ""]
        else:
            mods = []
        for m in mods:
            if m.split(".")[0] not in ALLOWED_ROOTS:
                v.append(f"import of {m!r} is not allowed")
        if isinstance(n, ast.Name) and n.id in FORBIDDEN_NAMES:
            v.append(f"use of builtin {n.id!r}")
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            for t in FORBIDDEN_TEXT:
                if t in n.value:
                    v.append(f"string literal containing {t!r}")
    skill = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "SKILL" for t in n.targets):
            try:
                skill = ast.literal_eval(n.value) if all(isinstance(k, ast.Constant) for k in getattr(n.value, "keys", [])) and isinstance(n.value, ast.Dict) else None
            except Exception:
                skill = None
            if skill is None and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "dict":
                skill = {k.arg: True for k in n.value.keywords}
    if skill is None:
        v.append("missing SKILL = {...} definition")
    else:
        missing = SKILL_KEYS - set(skill)
        if missing:
            v.append(f"SKILL missing keys {sorted(missing)}")
    runs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if not runs:
        v.append("missing def run(microscope, **params)")
    else:
        a = runs[0].args
        if len(a.args) < 1 or a.kwarg is None:
            v.append("run must be declared as run(microscope, **params)")
    if task and task in SPECS and skill and isinstance(skill, dict) and skill.get("task") not in (True, task):
        v.append(f"SKILL['task'] is {skill.get('task')!r}, expected {task!r}")
    return v


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export_skills(out_dir: Path, base: Path | None = None, run_dir: Path | None = None) -> dict:
    """Write the selected skill per task to ``out_dir`` and a MANIFEST.json; raises if any file violates the contract."""
    base = Path(base or ROOT / "skills")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = {}
    if run_dir and (Path(run_dir) / "state.json").exists():
        selected = json.loads((Path(run_dir) / "state.json").read_text()).get("selected", {})
    manifest, problems = {}, {}
    for task in SPECS:
        sel = selected.get(task, {})
        if sel.get("source") == "candidate" and sel.get("candidate_id"):
            src = Path(run_dir) / "artifacts" / sel["candidate_id"] / "skill.py"
            origin, auth = f"candidate:{sel['candidate_id']}", "model-written kernel inside human-written adapter (this run)"
            reason = sel.get("reason")
        else:
            src, origin, auth, reason = base / f"{task}.py", "baseline:" + str(base.name), PROVENANCE[task], sel.get("reason", "baseline kept")
        dest = out_dir / f"{task}.py"
        shutil.copyfile(src, dest)
        viol = check_skill_file(dest, task)
        if viol:
            problems[task] = viol
        manifest[task] = dict(file=dest.name, sha256=sha256_file(dest), origin=origin, authorship=auth, selection_reason=reason, violations=viol)
    dump_json(dict(factory_version=__version__, skills=manifest, standalone_check="static AST contract check (see factory/exporter.py)",
                   note="Skills contain no model calls. They were NOT executed by the exporter; simulator validation is separate."), out_dir / "MANIFEST.json")
    if problems:
        raise ValueError("exported skills violate the contract: " + json.dumps(problems))
    return manifest
