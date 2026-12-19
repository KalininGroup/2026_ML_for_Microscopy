"""Shared loaders for the final targeted validation.

Everything here reads saved results.  Nothing is refitted.

The eligible population is the full cleaned trajectory table (77,184), taken
from the FULL feature directory; no model-specific denominator is used.
"""
from __future__ import annotations

import os

for _v in ("OMP", "OPENBLAS", "MKL", "NUMEXPR"):
    os.environ.setdefault(f"{_v}_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catalog.config import CONDITION_LABEL, FAMILIES, POPULATIONS  # noqa: E402
from catalog import fingerprints as FP  # noqa: E402

CLEANED = Path(r"C:\PROJECT_ROOT\cleaned_data")
CAT_DIR = CLEANED / "automatic_motion_phenotype_discovery_v1"
OUT = CLEANED / "final_targeted_validation_v1"
for _d in ("tables", "figures", "reports", "logs"):
    (OUT / _d).mkdir(parents=True, exist_ok=True)

#: populations used in the final analyses
POP_ORDER = ["P1_Calu3_D1_S24", "P2_Calu3_D1_S24_t0", "P4a_Calu3_D2_S24",
             "P5_LLC_D1_S20_t0"]
POP_SHORT = {"P1_Calu3_D1_S24": "Calu-3 D1 S24",
             "P2_Calu3_D1_S24_t0": "Calu-3 D1 S24 t0",
             "P3_Calu3_D2_all_settings": "Calu-3 D2 all settings (confounded)",
             "P4a_Calu3_D2_S24": "Calu-3 D2 S24",
             "P4b_Calu3_D2_S20": "Calu-3 D2 S20",
             "P5_LLC_D1_S20_t0": "LLC-MK2 D1 S20 t0",
             "P5b_LLC_D1_S20": "LLC-MK2 D1 S20 all windows",
             "P6_crosscell_S20_NL63act": "NL63-active, Calu-3 vs LLC at S20"}

TEMPORAL_COLS = ["n_distinct_states", "n_state_runs", "n_transitions",
                 "is_multistate", "switching_rate_per_s", "n_toward_immobile",
                 "n_away_immobile", "n_immediate_reversals",
                 "first_state", "final_state", "first_final_state",
                 "time_to_first_immobile_s", "starts_immobile"]

#: duration strata (observation duration, NOT attachment lifetime)
DUR_BINS = [0.0, 0.5, 1.0, 2.0, 5.0, np.inf]
DUR_LABELS = ["<0.5 s", "0.5-1 s", "1-2 s", "2-5 s", ">=5 s"]


def load_eligible() -> pd.DataFrame:
    """Per-trajectory table for the whole cleaned population."""
    base = FAMILIES["FULL"] / "features"
    meta = FP.load_meta("FULL")
    tmp = pd.read_parquet(base / "temporal_supplementary.parquet")
    f3 = pd.read_parquet(base / "F3_primary.parquet")
    f1 = pd.read_parquet(base / "F1_primary.parquet")
    f2 = pd.read_parquet(base / "F2_primary.parquet")
    new = [c for c in tmp.columns if c in TEMPORAL_COLS and c not in meta.columns]
    df = meta.join(tmp[new])
    for part in (f1, f2, f3):
        add = [c for c in part.columns if c not in df.columns]
        df = df.join(part[add])
    # switching rate lives in F3 (duplicates in tmp are ignored above)
    df["dur_bin"] = pd.cut(df.duration_s, DUR_BINS, labels=DUR_LABELS,
                           right=False)
    df["toward_immobile_any"] = (df.n_toward_immobile.fillna(0) >= 1)
    df["away_immobile_any"] = (df.n_away_immobile.fillna(0) >= 1)
    df["multistate"] = df.is_multistate.astype(bool)
    return df


def pop_mask(df: pd.DataFrame, pop_key: str) -> pd.Series:
    return FP.population_mask(df, pop_key)


def group_label(df: pd.DataFrame) -> pd.Series:
    return df.condition.map(CONDITION_LABEL).fillna(df.condition)


def well_table(df: pd.DataFrame, value_cols: list, group="group",
               min_n: int = 1) -> pd.DataFrame:
    """Per-well pooled summary of per-trajectory columns (mean of booleans)."""
    g = df.groupby(["well_id", group], observed=True)
    out = g[value_cols].mean()
    out["n_traj"] = g.size()
    out["n_movies"] = g.movie_id.nunique()
    out = out[out.n_traj >= min_n].reset_index()
    return out


def equal_well(wt: pd.DataFrame, value_cols: list, group="group") -> pd.DataFrame:
    """Equal-well mean per condition, with the between-well spread."""
    g = wt.groupby(group, observed=True)
    res = g[value_cols].mean().add_suffix("__eqwell")
    sd = g[value_cols].std(ddof=1).add_suffix("__well_sd")
    mn = g[value_cols].min().add_suffix("__well_min")
    mx = g[value_cols].max().add_suffix("__well_max")
    n = g.size().rename("n_wells")
    nt = g.n_traj.sum().rename("n_traj")
    return pd.concat([res, sd, mn, mx, n, nt], axis=1).reset_index()


def pair_contrast(wt: pd.DataFrame, a: str, b: str, col: str,
                  group="group") -> dict:
    """Signed (a minus b) equal-well contrast with the replicate context.

    Reported descriptively.  `diff_over_pooled_well_sd` is NaN when neither
    condition has two wells; it is never replaced by zero or by an arbitrary
    denominator.
    """
    A = wt.loc[wt[group] == a, col].dropna().to_numpy(float)
    B = wt.loc[wt[group] == b, col].dropna().to_numpy(float)
    if A.size == 0 or B.size == 0:
        return {"a": a, "b": b, "available": False}
    diff = A.mean() - B.mean()
    dfs, ss = 0, 0.0
    for v in (A, B):
        if v.size >= 2:
            ss += v.var(ddof=1) * (v.size - 1)
            dfs += v.size - 1
    psd = float(np.sqrt(ss / dfs)) if dfs > 0 else np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = diff / psd if psd and psd > 0 else np.nan
    sep = bool(A.min() > B.max() or A.max() < B.min())
    return {"a": a, "b": b, "available": True, "mean_a": A.mean(),
            "mean_b": B.mean(), "diff": diff, "n_wells_a": int(A.size),
            "n_wells_b": int(B.size), "pooled_within_well_sd": psd,
            "diff_over_pooled_well_sd": ratio,
            "complete_well_separation": sep,
            "single_well_one_side": bool(A.size < 2 or B.size < 2),
            "wells_a": ";".join(f"{x:.4f}" for x in A),
            "wells_b": ";".join(f"{x:.4f}" for x in B)}
