"""Check mechanically, before running it, that a skill keeps the rules.

Inside a skill only manual AutoScript operations and numpy / scipy / scikit-image are allowed.
Ground truth (twin.*), LLMs, the network, files and vendor automatic functions (auto_functions) are banned.
"""
import ast

ALLOWED = {"numpy", "scipy", "skimage", "math", "time", "itertools", "functools", "collections", "warnings",
           "dataclasses", "__future__", "autoscript_tem_microscope_client"}
BANNED_NAMES = {"service", "configuration", "get_value", "set_value", "auto_functions", "run_beam_tilt_auto_focus",
                "run_aperture_centering", "autoscript", "eval", "exec", "compile", "open", "__import__", "globals",
                "getattr", "setattr", "vars", "input", "breakpoint", "TemMicroscopeClient", "fromfile", "load",
                "loadtxt", "save", "savetxt", "imread", "imsave", "__dict__", "__class__"}
BANNED_TEXT = ("twin.", "tem_twin", "mlm3", "eucentricz", "c2aperture", "defocus_nm\"]")


def check(source):
    """Return the list of violations (empty means it passes)."""
    bad = []
    tree = ast.parse(source)
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            bad += [f"line {n.lineno}: import {a.name}" for a in n.names if a.name.split(".")[0] not in ALLOWED]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] not in ALLOWED:
                bad.append(f"line {n.lineno}: from {n.module} import")
            bad += [f"line {n.lineno}: import {a.name}" for a in n.names if a.name in BANNED_NAMES]
        elif isinstance(n, ast.Attribute) and n.attr in BANNED_NAMES:
            bad.append(f"line {n.lineno}: .{n.attr}")
        elif isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            bad.append(f"line {n.lineno}: {n.id}")
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            bad += [f"line {n.lineno}: '{t}' in a string" for t in BANNED_TEXT if t in n.value.lower()]
    names = {t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if "SKILL" not in names:
        bad.append("no SKILL")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        bad.append("no run function")
    return bad


if __name__ == "__main__":                 # the writer checks its own file: python -m factory.guard skill.py
    import sys
    with open(sys.argv[1], encoding="utf-8") as f:
        problems = check(f.read())
    print("\n".join(problems) if problems else "ok: no rule violations")
