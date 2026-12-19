#!/usr/bin/env python3
"""Check an extracted copy of the pinned solver against SOLVER_PIN.json.
usage: python3 verify_solver.py /path/to/extracted/tasks/3.10-frane/solutions/frane   (Python 3.10+, standard library only)"""
import hashlib, json, sys
from pathlib import Path

pin = json.loads((Path(__file__).resolve().parent / "SOLVER_PIN.json").read_text())
if len(sys.argv) != 2:
    raise SystemExit("usage: verify_solver.py FOLDER (the extracted tasks/3.10-frane/solutions/frane)")
root = Path(sys.argv[1])
bad = []
for name, digest in pin["files"].items():
    p = root / name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        bad.append(name)
extra = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and str(p.relative_to(root)) not in pin["files"]
               and "__pycache__" not in p.parts)
if bad or extra:
    print("FAIL changed or missing:", bad[:10], "unlisted:", extra[:10], file=sys.stderr)
    raise SystemExit(1)
print("PASS solver matches %s %s (%d files)" % (pin["commit"][:7], pin["path"], len(pin["files"])))
