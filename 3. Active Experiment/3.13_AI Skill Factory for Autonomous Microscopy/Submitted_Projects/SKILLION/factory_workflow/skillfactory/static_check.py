"""Block `static_check`: the challenge rules, checked before any twin time (free): only AutoScript + numpy/scipy/
scikit-image + standard library, no LLM, no network, no twin.* console calls, a SKILL dict and a run() function."""
from __future__ import annotations

import ast

from . import bus

ALLOWED_TOP = {"numpy", "scipy", "skimage", "math", "time", "collections", "itertools", "functools", "dataclasses",
               "typing", "logging", "warnings", "json", "statistics", "heapq", "bisect", "enum", "numbers", "__future__",
               "autoscript_tem_microscope_client"}
FORBIDDEN_CALLS = {"eval", "exec", "__import__", "compile", "get_value", "set_value", "open"}
FORBIDDEN_ATTRS = {"configuration", "system", "popen"}

# Team protocol 0 (16 Dec, decision 0018): every skill runs its prerequisites itself, in the dependency order centre C2
# -> eucentric height -> autofocus, before its own work. The required kit calls come from tasks.prereq_kit (single
# source); a draft that ignores them is rejected before any twin time or further API spend.


def _call_name(n: ast.Call):
    f = n.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def call_sequence(tree: ast.Module, entry: str = "run") -> list[str]:
    """Names called from `entry`, in source order, module-level functions inlined at their first call."""
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    seq, seen = [], set()

    def visit(fn):
        if fn in seen or fn not in funcs:
            return
        seen.add(fn)
        calls = sorted((c for c in ast.walk(funcs[fn]) if isinstance(c, ast.Call)),
                       key=lambda c: (c.lineno, c.col_offset))
        for c in calls:
            name = _call_name(c)
            if name:
                seq.append(name)
                if not name.startswith(("kit_", "_kit", "_validated_")):   # kit primitives are opaque
                    visit(name)

    visit(entry)
    return seq


def prereq_violations(tree: ast.Module, task: str | None) -> list[str]:
    from .tasks import AVAILABLE_KIT, IMPLIES, TASKS, prereq_kit
    need = prereq_kit(task) if task in TASKS else []
    if not need:
        return []
    seq = []
    for k in call_sequence(tree):                          # a kit call that runs other prerequisites itself
        seq += [x for x in IMPLIES.get(k, []) if x not in seq] + [k]
    rule = " -> ".join("%s(m)" % k for k in need)
    errs = ["team protocol 0: %s must call %s from run() before its own work (prerequisites in the order centre "
            "C2 -> eucentric height -> autofocus); %s is never called%s"
            % (task, rule, k, "" if k in AVAILABLE_KIT else " (it is not in the kit yet: this task waits until its "
               "prerequisite skill is validated)") for k in need if k not in seq]
    if not errs:
        first = [seq.index(k) for k in need]
        if first != sorted(first):
            errs.append("team protocol 0: %s calls its prerequisites out of order; required order: %s" % (task, rule))
    return errs


def violations(src: str, task: str | None = None) -> list[str]:
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return ["syntax error line %s: %s" % (e.lineno, e.msg)]
    errs, has_skill, has_run = [], False, False
    top = set(tree.body)                                   # module level only (the kit wraps validated skills)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            errs += ["line %d: import %s not allowed" % (n.lineno, a.name) for a in n.names
                     if a.name.split(".")[0] not in ALLOWED_TOP]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED_TOP:
                errs.append("line %d: from %s import not allowed" % (n.lineno, n.module))
        elif isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in FORBIDDEN_CALLS:
                errs.append("line %d: call %s() not allowed" % (n.lineno, name))
        elif isinstance(n, ast.Attribute) and n.attr in FORBIDDEN_ATTRS:
            errs.append("line %d: attribute .%s not allowed" % (n.lineno, n.attr))
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and "twin." in n.value:
            errs.append("line %d: string mentions twin.*" % n.lineno)
        elif isinstance(n, ast.Assign) and n in top and any(isinstance(t, ast.Name) and t.id == "SKILL" for t in n.targets):
            has_skill = True
            if task and isinstance(n.value, ast.Dict):
                for k, v in zip(n.value.keys, n.value.values):
                    if isinstance(k, ast.Constant) and k.value == "task" and isinstance(v, ast.Constant) \
                            and v.value != task:
                        errs.append("SKILL['task'] is %r, expected %r" % (v.value, task))
        elif isinstance(n, ast.FunctionDef) and n.name == "run" and n in top:
            has_run = True
    if not has_skill:
        errs.append("no SKILL = {...} at module level")
    if not has_run:
        errs.append("no run(microscope, **params) function")
    else:
        errs += prereq_violations(tree, task)
    return errs


def check(src: str, task: str) -> list[str]:
    bus.status("static_check", "busy")
    errs = violations(src, task)
    if errs:
        bus.emit("static_check", "orchestrator", "reject", errors=errs[:5])
        bus.status("static_check", "fail", errs[0])
    else:
        bus.emit("static_check", "bundler", "ok")
        bus.status("static_check", "ok")
    return errs
