"""Independent spot-check of the feature catalogue produced in stage 1."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vfp import io, manifests
from vfp.config import OUT

C = pd.read_csv(OUT / "review" / "feature_catalogue.csv")
print(f"rows={len(C)}  unique columns={C.column.nunique()}  cols={len(C.columns)}")
print(C.groupby(["block", "selection_status"]).size().unstack(fill_value=0))

fs = io.load_fingerprints(augmented=True, derived=True)
tables = {"F1": fs.F1, "F2": fs.F2, "F3": fs.F3}
derived = {"D_effective_50ms", "D_effective_100ms", "D_effective_200ms",
           "step_cv_robust", "D_ratio_200_over_100ms"}

# 1. every catalogued column must exist in its stated block
bad = []
for r in C.itertuples():
    t = tables.get(r.block)
    if t is None or r.column not in t.columns:
        bad.append((r.column, r.block))
print(f"\ncolumns not found in their stated block: {len(bad)}  {bad[:10]}")

# 2. every augmented column must be catalogued
for b, t in tables.items():
    miss = sorted(set(t.columns) - set(C.column) - derived)
    print(f"{b}: {len(t.columns)} columns, {len(miss)} not catalogued {miss[:5]}")

# 3. mandated manifest columns carry the expected status
exp = {}
for b in ["F1", "F2", "F3"]:
    for s in manifests.primary(b):
        exp[s.column] = f"primary_{b}"
cmap = C.set_index("column")["selection_status"].to_dict()
wrong = {c: (cmap.get(c), v) for c, v in exp.items() if cmap.get(c) != v}
print(f"\nprimary descriptors with unexpected status: {wrong if wrong else 'none'}")
ext_only = {s.column for b in ["F1", "F2", "F3"] for s in manifests.extended(b)} - set(exp)
wrong_e = {c: cmap.get(c) for c in ext_only if cmap.get(c) != "extended_candidate"}
print(f"extended candidates with unexpected status: {wrong_e if wrong_e else 'none'}")

# 4. availability column agrees with the data
err = []
for r in C.itertuples():
    t = tables.get(r.block)
    if t is None or r.column not in t.columns:
        continue
    v = t[r.column]
    if np.issubdtype(v.dtype, np.number):
        v = v.replace([np.inf, -np.inf], np.nan)
    obs = 100 * v.notna().mean()
    try:
        rep = float(r.availability_pct)
    except (TypeError, ValueError):
        continue
    if abs(obs - rep) > 0.05:
        err.append((r.column, rep, round(obs, 2)))
print(f"\navailability mismatches (> 0.05 pp): {len(err)}  {err[:10]}")

# 5. the claimed structurally empty descriptor
for c in ["fitted_msd_200ms_um2", "msd_50ms_um2"]:
    if c in fs.F1.columns:
        print(f"{c}: {100*fs.F1[c].notna().mean():.2f}% available")
