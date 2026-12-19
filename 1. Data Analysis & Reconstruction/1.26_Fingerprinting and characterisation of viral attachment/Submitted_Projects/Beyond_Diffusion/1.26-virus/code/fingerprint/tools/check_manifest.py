"""Verify that every manifest column exists in the augmented tables, and
report availability and complete-case counts for each representation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import io, manifests
from vfp.preprocess import Preprocessor, PreprocessOptions

fs = io.load_fingerprints(augmented=True, derived=True)
have = set(fs.F1.columns) | set(fs.F2.columns) | set(fs.F3.columns) | set(fs.QC.columns)

print(f"n tracks = {len(fs.index)}")
for level in ("primary", "extended"):
    for combo in manifests.COMBINATIONS:
        specs = manifests.combo_specs(combo, level)
        miss = sorted({s.column for s in specs if s.column not in have})
        tag = f"{level:9s} {combo:9s} p={len(specs):3d}"
        if miss:
            print(f"{tag}  MISSING {len(miss)}: {miss}")
        else:
            cols = [s.column for s in specs]
            X = pd.concat([fs.column(c) for c in cols], axis=1, keys=cols)
            X = X.replace([np.inf, -np.inf], np.nan)
            cc = int(X.notna().all(axis=1).sum())
            print(f"{tag}  complete-case={cc} ({100*cc/len(fs.index):.2f}%)")

print("\nper-column availability (union of all manifests):")
allcols = sorted({s.column for lvl in ("primary", "extended")
                  for s in manifests.combo_specs("F1+F2+F3", lvl) if s.column in have})
for c in allcols:
    v = fs.column(c)
    if v.dtype.kind in "fc":
        v = v.replace([np.inf, -np.inf], np.nan)
    print(f"  {c:55s} {100*v.notna().mean():6.2f}%")

print("\nsmoke test: preprocess primary F1+F2+F3")
pp = Preprocessor(manifests.combo_specs("F1+F2+F3", "primary"),
                  PreprocessOptions(block_weighting=True))
Z = pp.fit_transform(fs)
print("  matrix", Z.shape, " any NaN:", bool(Z.isna().any().any()))
print("  columns:", list(Z.columns))
print(pp.report().to_string(index=False))
