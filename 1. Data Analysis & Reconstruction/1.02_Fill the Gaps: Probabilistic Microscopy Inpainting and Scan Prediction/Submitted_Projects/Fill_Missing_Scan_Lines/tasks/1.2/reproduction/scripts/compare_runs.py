#!/usr/bin/env python3
"""Compare two output directories of scripts/reproduce.py (independent replays of the same split).

  .venv/bin/python scripts/compare_runs.py runs/final/heldout_a runs/final/heldout_b
Prints, per table, the largest absolute difference of every numeric column and whether the two
runs are identical; exit code 1 if any table differs by more than --tol (default 0: bit-identical CSV values).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--tol", type=float, default=0.0)
x = ap.parse_args()
bad = False
ma, mb = (json.loads((Path(d) / "manifest.json").read_text()) for d in (x.a, x.b))
for k in sorted(set(ma) | set(mb)):
    if ma.get(k) != mb.get(k):
        print(f"manifest differs: {k}")
        bad = bad or k != "versions"
names_a = {p.name for p in Path(x.a).glob("*.csv")}
names_b = {p.name for p in Path(x.b).glob("*.csv")}
if not names_a or names_a != names_b:
    raise SystemExit("Missing or different sets of result tables")
for fa in sorted(Path(x.a).glob("*.csv")):
    fb = Path(x.b) / fa.name
    if not fb.exists():
        print(f"{fa.name}: missing in {x.b}"); bad = True; continue
    A, B = pd.read_csv(fa), pd.read_csv(fb)
    if A.shape != B.shape or list(A.columns) != list(B.columns):
        print(f"{fa.name}: shape {A.shape} vs {B.shape}"); bad = True; continue
    keys = [c for c in A.columns if A[c].dtype == object]
    A, B = A.sort_values(keys + [c for c in ("fraction", "t") if c in A]).reset_index(drop=True), B.sort_values(keys + [c for c in ("fraction", "t") if c in B]).reset_index(drop=True)
    same_keys = all(A[c].equals(B[c]) for c in keys)
    num = [c for c in A.columns if c not in keys]
    d = {}
    for c in num:
        left, right = A[c].to_numpy(dtype=float), B[c].to_numpy(dtype=float)
        finite = np.isfinite(left) & np.isfinite(right)
        if not np.array_equal(left[~finite], right[~finite], equal_nan=True):
            d[c] = float("inf")
        else:
            d[c] = float(np.max(np.abs(left[finite] - right[finite]), initial=0))
    worst = max(d, key=d.get)
    ok = same_keys and d[worst] <= x.tol
    bad = bad or not ok
    print(f"{fa.name}: {len(A)} rows, keys identical: {same_keys}, largest difference {d[worst]:.3g} in '{worst}'"
          f"{'' if 'PSNR' not in d else f', PSNR max diff {d[chr(80)+chr(83)+chr(78)+chr(82)]:.3g} dB'} -> {'IDENTICAL' if d[worst] == 0 and same_keys else ('within tolerance' if ok else 'DIFFERENT')}")
sys.exit(1 if bad else 0)
