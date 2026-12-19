"""Headless execution check of the explorer notebook (no nbconvert needed).

Executes every code cell in order in one namespace, reports PASS/FAIL per cell.
Widget-interaction cells are executed only for their definitions; display calls
are harmless headless.
"""
import json, sys, traceback, io, contextlib
from pathlib import Path

NB = Path(sys.argv[1])
nb = json.loads(NB.read_text(encoding="utf-8"))
ns = {"__name__": "__main__"}
import matplotlib
matplotlib.use("Agg")

n_ok = n_fail = 0
idx = 0
for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    idx += 1
    src = "".join(cell["source"])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(src, f"<cell {idx}>", "exec"), ns)
        print(f"cell {idx:2d}: OK")
        n_ok += 1
    except Exception as exc:
        print(f"cell {idx:2d}: FAIL {type(exc).__name__}: {exc}")
        tb = traceback.format_exc().strip().splitlines()
        for line in tb[-4:]:
            print("          " + line)
        n_fail += 1

print(f"\n{n_ok} passed, {n_fail} failed, {idx} code cells total")
sys.exit(1 if n_fail else 0)
