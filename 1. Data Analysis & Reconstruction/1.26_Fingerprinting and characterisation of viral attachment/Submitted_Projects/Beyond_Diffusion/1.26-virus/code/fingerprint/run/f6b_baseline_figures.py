"""Regenerate the DC-MSS baseline figures.

These five figure sets failed in Stage 6 of BOTH the full-dataset and the S24
runs, with ``ValueError: invalid literal for int()``. The cause was in
``vfpfull.figs.cluster_order``, which sorted cluster categories with ``int()``:
that works for the numeric cluster labels of every fitted model, but the
DC-MSS baseline "partitions" are named categories (``confined``,
``confined->confined``, ``C``). The ordering function now falls back to an
alphabetical order for non-numeric categories.

Only the figures were affected. Every baseline NUMERICAL output
(``baseline/*.csv``) was written before the failing block and is unchanged;
nothing is recomputed here that would alter a saved number.

    python run/f6b_baseline_figures.py            (uses VFP_OUT)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vfpfull import bio, figs
from vfpfull.ckpt import Progress
from vfpfull.config import OUT, P, ensure_out

ensure_out()
LOG = OUT / "logs" / "stage6b_baseline_figures.txt"
LOG.write_text("", encoding="utf-8")

F = OUT / "features"
META = pd.read_parquet(F / "trajectory_metadata.parquet")
SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
design = bio.well_design(META)

REPS = {
    "dominant_state": META.dominant_state.astype(str),
    "single_vs_multi": META.is_multistate.map({0: "single", 1: "multi"}).astype(str),
    "occupied_state_set": META.occupied_state_set.astype(str),
    "first_final_state": SUP.first_final_state.astype(str),
    "state_sequence": SUP.state_sequence.astype(str),
}

pr = Progress("Stage 6b - DC-MSS baseline figures", len(REPS), LOG)
pr.note(f"population: {len(META):,} trajectories, {META.well_id.nunique()} wells")

ok = 0
for name, lab in REPS.items():
    lab = lab.rename("cluster")
    W = bio.well_vectors(lab, META)
    ttl = f"DC-MSS baseline: {name} (n={len(lab):,}, {lab.nunique()} categories)"
    try:
        figs.prevalence_by_well(
            W, design, ttl, P("figures", "biological", f"baseline_{name}_by_well.png"))
        C = pd.crosstab(META.cell_condition, lab, normalize="index")
        figs.prevalence_by_condition(
            C, ttl, P("figures", "biological", f"baseline_{name}_by_condition.png"))
        figs.d1_vs_d2(
            W, design, ttl, P("figures", "repeatability", f"baseline_{name}_d1_d2.png"))
        ok += 1
        pr.step(name, extra=f"{lab.nunique()} categories, 3 figures")
    except Exception as exc:
        pr.step(name, failed=True, extra=f"{type(exc).__name__}: {exc}")

pr.note(f"\n{ok}/{len(REPS)} baseline representations now have their full "
        f"figure set; the baseline CSV outputs were already complete and were "
        f"not rewritten")
pr.finish(str(OUT / "figures"))
