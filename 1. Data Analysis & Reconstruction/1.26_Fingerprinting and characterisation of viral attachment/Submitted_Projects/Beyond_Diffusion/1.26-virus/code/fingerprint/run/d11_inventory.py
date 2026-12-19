"""Preparatory Task 2/2 - homogeneous-acquisition dataset inventory.

Defines the PROPOSED primary population as every retained Calu-3 trajectory
acquired at the nominal 23.9 ms setting (S24), and inventories it. Matching
inventories are produced for S20 and S33 as potential held-out extension and
robustness populations.

This script is read-only with respect to data. No original or cleaned file is
modified, no trajectory is deleted, no clustering model is fitted or refitted.
The output is a new directory of inventory tables.

The acquisition SETTING is keyed on the recorded nominal frame interval, which
is exact metadata. The field-of-view extent attached to each setting is
INFERRED from the spread of detections and is not independently verified.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx.config import CLEANED
from dayfx import wide as W
from vfpfull.prep import Preprocessor
from vfpfull.ckpt import Progress

OUT = CLEANED / "homogeneous_acquisition_inventory_v1"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "logs").mkdir(parents=True, exist_ok=True)
LOG = OUT / "logs" / "task11_inventory.txt"
LOG.write_text("", encoding="utf-8")


def T(name: str) -> Path:
    return OUT / "tables" / name


COMBOS = ["F1", "F2", "F3", "F1+F2", "F1+F3", "F2+F3", "F1+F2+F3"]
#: (tag, setting, cell_line restriction or None, role)
POPS = [
    ("S24_Calu3", "S24", "Calu-3", "PROPOSED PRIMARY POPULATION"),
    ("S20_all", "S20", None,
     "potential held-out extension population (contains the whole LLC session)"),
    ("S20_Calu3", "S20", "Calu-3",
     "Calu-3 part of S20, the setting-matched extension within one cell line"),
    ("S33_all", "S33", None, "potential robustness population"),
]
MIN_MOVIES, MIN_WELLS, MIN_TRAJ = 3, 1, 50

pr = Progress("Preparatory task 2/2 - homogeneous-acquisition inventory",
              2 + len(POPS), LOG)

META = W.metadata_all()
FEA = W.features_all()
N_TOTAL = len(META)
pr.note(f"cleaned retained dataset: {N_TOTAL:,} trajectories, "
        f"{META.movie_id.nunique()} movies, {META.well_id.nunique()} wells")
pr.note("\nsetting composition of the whole cleaned dataset "
        "(trajectories):\n"
        + pd.crosstab(META.cell_line, META.setting).to_string())
pr.note("\nsame, movies:\n"
        + META.drop_duplicates("movie_id").pivot_table(
            index="cell_line", columns="setting", values="movie_id",
            aggfunc="count", fill_value=0).to_string())
for k in ("S20", "S24", "S33", "S50", "unknown"):
    if k in set(META.setting):
        pr.note(f"  {W.SETTING_LABEL[k]}")
pr.step("dataset-wide setting composition")


def inventory(tag: str, setting: str, cell_line: str | None, note: str) -> dict:
    sel = META.setting == setting
    if cell_line is not None:
        sel &= META.cell_line == cell_line
    S = META[sel]
    X = FEA.loc[S.index]
    n = len(S)
    pr.note(f"\n{'=' * 72}\n{tag}: setting {setting}"
            f"{' , cell line ' + cell_line if cell_line else ' , all cell lines'}"
            f"  -  {note}\n{'=' * 72}")
    pr.note(W.SETTING_LABEL.get(setting, setting))
    pr.note(f"eligible trajectories: {n:,}  ({100 * n / N_TOTAL:.2f} % of the "
            f"{N_TOTAL:,} retained cleaned trajectories)")
    pr.note(f"movies: {S.movie_id.nunique()}   wells: {S.well_id.nunique()}   "
            f"sessions: {S.experiment.nunique()}")

    # ---- breakdowns
    def dump(df, name, caption):
        df.to_csv(T(f"{tag}_{name}.csv"))
        pr.note(f"\n{caption}:\n{df.to_string()}")

    by_well = S.groupby("well_id").agg(
        cell_line=("cell_line", "first"), virus=("virus", "first"),
        variant=("variant", "first"), virus_state=("virus_state", "first"),
        day=("day", "first"), inoculum_uL=("inoculum_uL", "first"),
        n_movies=("movie_id", "nunique"), n_trajectories=("movie_id", "size"),
        n_multistate=("is_multistate", "sum"))
    by_well["n_single_state"] = by_well.n_trajectories - by_well.n_multistate
    by_well["frac_multistate"] = by_well.n_multistate / by_well.n_trajectories
    dump(by_well, "inventory_by_well", "per well")

    for col, name in [("variant", "by_virus"), ("day", "by_day"),
                      ("acq_window", "by_acq_window"),
                      ("cell_condition", "by_condition")]:
        t = S.groupby(col).agg(n_movies=("movie_id", "nunique"),
                               n_wells=("well_id", "nunique"),
                               n_trajectories=("movie_id", "size"),
                               n_multistate=("is_multistate", "sum"))
        t["n_single_state"] = t.n_trajectories - t.n_multistate
        t["frac_multistate"] = (t.n_multistate / t.n_trajectories).round(4)
        dump(t, f"inventory_{name}", f"per {col}")

    cross = S.pivot_table(index="cell_condition", columns=["day", "acq_window"],
                          values="movie_id", aggfunc="count", fill_value=0)
    dump(cross, "inventory_condition_x_day_x_window",
         "trajectories by condition x day x acquisition window")

    ms = pd.DataFrame({
        "n_trajectories": [n],
        "n_single_state": [int((~S.is_multistate.astype(bool)).sum())],
        "n_multistate": [int(S.is_multistate.astype(bool).sum())]})
    ms["frac_multistate"] = (ms.n_multistate / ms.n_trajectories).round(4)
    dump(ms.set_index(pd.Index([tag])), "multistate_counts",
         "single-state versus multi-state")

    # ---- feature completeness, per fingerprint representation
    rows = []
    for combo in COMBOS:
        pp = Preprocessor(combo)
        req = [c for c in pp.required() if c in X.columns]
        idx = pp.eligible_index(X)
        sub = X[req].replace([np.inf, -np.inf], np.nan)
        per_col = sub.isna().sum()
        worst = per_col.idxmax() if len(per_col) and per_col.max() > 0 else ""
        Sm = S.loc[idx]
        rows.append({
            "representation": combo,
            "columns_after_redundancy_reduction": len(req),
            "dropped_as_redundant": "+".join(pp.removed),
            "n_eligible": int(len(idx)),
            "frac_eligible": round(len(idx) / n, 6) if n else np.nan,
            "n_incomplete": int(n - len(idx)),
            "worst_column": worst,
            "worst_column_n_missing": int(per_col.max()) if len(per_col) else 0,
            "n_movies_eligible": int(Sm.movie_id.nunique()),
            "n_wells_eligible": int(Sm.well_id.nunique()),
            "n_multistate_eligible": int(Sm.is_multistate.astype(bool).sum())})
    CO = pd.DataFrame(rows).set_index("representation")
    dump(CO, "feature_completeness", "feature completeness per representation")

    percol = (X.replace([np.inf, -np.inf], np.nan).isna().sum()
              .rename("n_missing").to_frame())
    percol["frac_missing"] = (percol.n_missing / n).round(6)
    dump(percol, "feature_completeness_per_column",
         "missing values per primary descriptor")

    # ---- which biological comparisons remain adequately supported
    comp = []
    conds = sorted(S.cell_condition.astype(str).unique())
    for c in conds:                                   # D1 vs D2 repeatability
        C = S[S.cell_condition.astype(str) == c]
        a, b = C[C.day == "D1"], C[C.day == "D2"]
        comp.append({
            "comparison_type": "repeatability_D1_vs_D2", "group_A": f"{c} D1",
            "group_B": f"{c} D2", "n_wells_A": a.well_id.nunique(),
            "n_wells_B": b.well_id.nunique(),
            "n_movies_A": a.movie_id.nunique(), "n_movies_B": b.movie_id.nunique(),
            "n_traj_A": len(a), "n_traj_B": len(b)})
    for i in range(len(conds)):                       # between-condition
        for j in range(i + 1, len(conds)):
            a = S[S.cell_condition.astype(str) == conds[i]]
            b = S[S.cell_condition.astype(str) == conds[j]]
            comp.append({
                "comparison_type": "between_condition", "group_A": conds[i],
                "group_B": conds[j], "n_wells_A": a.well_id.nunique(),
                "n_wells_B": b.well_id.nunique(),
                "n_movies_A": a.movie_id.nunique(),
                "n_movies_B": b.movie_id.nunique(),
                "n_traj_A": len(a), "n_traj_B": len(b)})
    for c in conds:                                   # within-condition, t0 vs 30min
        C = S[S.cell_condition.astype(str) == c]
        a, b = C[C.acq_window == "t0"], C[C.acq_window == "30min"]
        comp.append({
            "comparison_type": "acq_window_t0_vs_30min", "group_A": f"{c} t0",
            "group_B": f"{c} 30min", "n_wells_A": a.well_id.nunique(),
            "n_wells_B": b.well_id.nunique(),
            "n_movies_A": a.movie_id.nunique(), "n_movies_B": b.movie_id.nunique(),
            "n_traj_A": len(a), "n_traj_B": len(b)})
    CP = pd.DataFrame(comp)
    CP["supported"] = ((CP.n_movies_A >= MIN_MOVIES) & (CP.n_movies_B >= MIN_MOVIES)
                       & (CP.n_traj_A >= MIN_TRAJ) & (CP.n_traj_B >= MIN_TRAJ))
    CP["replicated_at_well_level"] = (CP.n_wells_A >= 2) & (CP.n_wells_B >= 2)
    CP.to_csv(T(f"{tag}_supported_comparisons.csv"), index=False)
    pr.note("\nbiological comparisons available in this population "
            "(supported = at least %d movies and %d trajectories on each side; "
            "an unsupported comparison is reported as unavailable, never as "
            "zero difference):\n%s"
            % (MIN_MOVIES, MIN_TRAJ, CP.to_string(index=False)))
    pr.note(f"\nsupported: {int(CP.supported.sum())}/{len(CP)}   "
            f"of those, replicated at the well level on both sides: "
            f"{int((CP.supported & CP.replicated_at_well_level).sum())}")

    pr.step(f"{tag} inventory", extra=f"{n:,} trajectories")
    return {"tag": tag, "setting": setting, "cell_line": cell_line or "all",
            "role": note, "n_trajectories": n,
            "frac_of_cleaned_dataset": round(n / N_TOTAL, 6),
            "n_movies": int(S.movie_id.nunique()),
            "n_wells": int(S.well_id.nunique()),
            "n_sessions": int(S.experiment.nunique()),
            "n_conditions": int(S.cell_condition.nunique()),
            "n_single_state": int((~S.is_multistate.astype(bool)).sum()),
            "n_multistate": int(S.is_multistate.astype(bool).sum()),
            "min_frac_eligible_over_representations": float(CO.frac_eligible.min()),
            "n_supported_comparisons": int(CP.supported.sum()),
            "n_comparisons_listed": int(len(CP))}


tops = [inventory(tag, st, cl, note) for tag, st, cl, note in POPS]
TOP = pd.DataFrame(tops)
TOP.to_csv(T("population_overview.csv"), index=False)
pr.note("\n" + "=" * 72 + "\nPOPULATION OVERVIEW\n" + "=" * 72 + "\n"
        + TOP.to_string(index=False))

# cross-population coverage check: which conditions each population reaches
cov = META.pivot_table(index="cell_condition", columns="setting",
                       values="movie_id", aggfunc="nunique", fill_value=0)
cov.to_csv(T("condition_by_setting_movies.csv"))
pr.note("\nmovies per condition and setting (whole cleaned dataset):\n"
        + cov.to_string())
pr.note("\nNOTE ON SCOPE: this inventory does not reconnect fragmented "
        "trajectories and no trajectory-reconstruction method is proposed. "
        "Fragmentation differences between acquisition settings remain a "
        "property of the data as exported by TrackMate.")
pr.step("overview")
pr.finish(str(OUT / "tables"))
