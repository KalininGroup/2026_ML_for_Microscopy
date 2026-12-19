"""Trusted acquisition adapters.

An adapter is a human-written microscope procedure (AutoScript calls, acquisition order, safety guards,
unit conversion) with ONE marker line ``# __KERNEL__`` where the model-written numerical function
``choose(xs, ys)`` is inserted. The model never writes acquisition code, file access or imports.
"""
from __future__ import annotations

import ast
from pathlib import Path

MARKER = "# __KERNEL__"
ADAPTER_DIR = Path(__file__).with_name("adapters")


def adapter_source(task: str) -> str:
    return (ADAPTER_DIR / f"{task}.py").read_text()


def compose(task: str, kernel_clean: str, adapter: str | None = None) -> str:
    """Insert a *validated* kernel into the adapter and verify the result still compiles."""
    src = adapter if adapter is not None else adapter_source(task)
    if src.count(MARKER) != 1:
        raise ValueError(f"adapter for {task} must contain exactly one {MARKER}")
    out = src.replace(MARKER, kernel_clean.strip(), 1)
    compile(out, f"<{task} skill>", "exec")
    return out


def extract_kernel(skill_src: str) -> str | None:
    """Return the top-level ``def choose`` source of a skill file (None if the skill has no kernel slot)."""
    tree = ast.parse(skill_src)
    lines = skill_src.splitlines()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "choose":
            return "\n".join(lines[n.lineno - 1:n.end_lineno])
    return None


def make_adapter_from_skill(skill_src: str) -> str:
    """Turn a skill that contains ``def choose`` into a marker adapter (used once to build factory/adapters/)."""
    tree = ast.parse(skill_src)
    lines = skill_src.splitlines()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "choose":
            return "\n".join(lines[:n.lineno - 1] + [MARKER] + lines[n.end_lineno:]) + "\n"
    raise ValueError("no top-level choose()")
