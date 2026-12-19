"""Static check for untrusted candidate skill code. Runs BEFORE any candidate is executed.

Parses with `ast` and rejects:
  - syntax errors
  - imports outside ALLOWED_IMPORTS (challenge 2 allows only numpy, scipy, scikit-image, torch, jax;
    `math` is also allowed because the kit's own baseline uses it)
  - calls/references to open, eval, exec, compile, __import__, input, breakpoint, globals, locals,
    vars, getattr, setattr, delattr, dir (file/process/dynamic access or ways around it)
  - attribute access to blocked microscope methods (score, reveal, challenge, end_challenge)
  - any dunder attribute access (`x.__class__` etc.)
"""

from __future__ import annotations

import ast

ALLOWED_IMPORTS = ("numpy", "scipy", "skimage", "torch", "jax", "math")
BANNED_CALLS = (
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "dir",
)
BLOCKED_TEM_METHODS = ("score", "reveal", "challenge", "end_challenge")


def _root(module: str) -> str:
    return module.split(".", 1)[0]


def check(code: str) -> tuple[bool, list[str]]:
    """Return (ok, errors). ok is False if any rule is broken."""
    errors: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as err:
        return False, [f"syntax error: {err}"]

    called_name_ids = {
        id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _root(alias.name) not in ALLOWED_IMPORTS:
                    errors.append(f"import not allowed: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if _root(mod) not in ALLOWED_IMPORTS:
                errors.append(f"import not allowed: {mod or '.'}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALLS:
                errors.append(f"call not allowed: {fn.id}()")
            elif isinstance(fn, ast.Attribute) and fn.attr in BLOCKED_TEM_METHODS:
                errors.append(f"blocked microscope method: {fn.attr}()")
        elif isinstance(node, ast.Name) and node.id in BANNED_CALLS and id(node) not in called_name_ids:
            errors.append(f"reference not allowed: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_TEM_METHODS:
                errors.append(f"blocked microscope method: {node.attr}")
            elif node.attr.startswith("__") and node.attr.endswith("__"):
                errors.append(f"dunder attribute access not allowed: {node.attr}")
    # de-duplicate while keeping order
    errors = list(dict.fromkeys(errors))
    return (not errors), errors
