"""Reads every commit of twin_referee/laws.py and prints what changed in each law after it was first written.

Three things are checked, because each could be used to make a result come out:
  band   the allowed range of the result; this must never move
  scope  the settings over which the law is allowed to be tested
  panel  the standard experiments that the audit always runs

    python scripts/check_limits.py          exit status 1 if a band ever moved
"""
import ast
import subprocess
import sys


def laws(commit):
    src = subprocess.run(["git", "show", f"{commit}:twin_referee/laws.py"], capture_output=True, text=True).stdout
    out = {}
    for node in ast.walk(ast.parse(src)) if src else ():
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "Law" and len(node.args) >= 8:
            name = ast.literal_eval(node.args[0])
            band = eval(ast.unparse(node.args[3]), {"__builtins__": {}})  # arithmetic such as (1 / 1.2, 1.2)
            out[name] = dict(band=tuple(round(float(x), 6) for x in band), scope=ast.unparse(node.args[6]), panel=ast.unparse(node.args[7]))
    return out


previous, moved = {}, False
for line in subprocess.run(["git", "log", "--reverse", "--format=%h %ci %s"], capture_output=True, text=True).stdout.splitlines():
    commit, subject = line.split()[0], line.split(" ", 4)[-1]
    now = laws(commit)
    if not now:
        continue
    if not previous:
        print(f"{line[:60]}\n    {len(now)} laws first written\n")
    for law, cur in now.items():
        was = previous.get(law)
        if was is None:
            if previous:
                print(f"{commit}  {law} added")
            continue
        for part in ("band", "scope", "panel"):
            if was[part] != cur[part]:
                moved |= part == "band"
                print(f"{commit}  {law}: {part} {'MOVED' if part == 'band' else 'changed'}  ({subject[:70]})\n    was {was[part]}\n    now {cur[part]}")
    previous = now

print(f"\n{len(previous)} laws now.", "A band moved; see above." if moved else "No band has moved since the laws were first written. Changes to scopes and standard experiments, if any, are listed above.")
sys.exit(1 if moved else 0)
