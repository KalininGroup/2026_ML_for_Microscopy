"""Motion profiles of clusters, measured on the primary evaluation population.

A cluster's *identity* is its motion, not its biology.  Every grouping and
every representative choice in this package uses these profiles alongside
membership overlap, so that two clusters are never merged merely because
their biological prevalence patterns happen to look alike.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import (BEHAVIOUR, FAMILIES, HIGH_GAP_FRACTION, LOW_MSD_R2,
                     NOISE, NOISE_LABELS, PHYSICAL, PROFILE_COLS, SHORT_DURATION_S,
                     STATE_OCC, TECHNICAL, TEMPORAL)

CATEGORICAL = ["dominant_state", "occupied_state_set", "first_state",
               "final_state", "first_final_state"]


def load_features(family: str) -> pd.DataFrame:
    """All descriptor sources joined on track_id (read-only)."""
    base: Path = FAMILIES[family] / "features"
    parts = []
    for f in ("F1_primary.parquet", "F2_primary.parquet", "F3_primary.parquet",
              "temporal_supplementary.parquet"):
        p = base / f
        if p.exists():
            parts.append(pd.read_parquet(p))
    meta = pd.read_parquet(base / "trajectory_metadata.parquet")
    # dict.fromkeys de-duplicates: `dominant_state` is both a metadata column
    # and a CATEGORICAL one, and a repeated name produces a duplicated column
    # that later breaks every per-column assignment
    keep = [c for c in dict.fromkeys(
        TECHNICAL + CATEGORICAL + ["movie_id", "well_id", "condition",
                                   "is_multistate", "dominant_state"])
        if c in meta.columns]
    parts.append(meta[keep])
    out = parts[0]
    for p in parts[1:]:
        new = [c for c in p.columns if c not in out.columns]
        out = out.join(p[new], how="outer")
    return out


def cluster_profiles(labels: pd.Series, feats: pd.DataFrame,
                     pop_ids: pd.Index) -> pd.DataFrame:
    """Median / quartile profile of every cluster on the population."""
    idx = labels.index.intersection(pop_ids).intersection(feats.index)
    if len(idx) == 0:
        return pd.DataFrame()
    lab = labels.reindex(idx).astype(str)
    F = feats.reindex(idx)
    num = [c for c in PROFILE_COLS + TECHNICAL + BEHAVIOUR if c in F.columns]
    g = F[num].groupby(lab, observed=True)
    out = g.median()
    out.columns = [f"{c}__median" for c in out.columns]
    q25 = g.quantile(.25)
    q25.columns = [f"{c}__q25" for c in q25.columns]
    q75 = g.quantile(.75)
    q75.columns = [f"{c}__q75" for c in q75.columns]
    avail = g.apply(lambda d: d.notna().mean())
    avail.columns = [f"{c}__frac_available" for c in avail.columns]
    out = pd.concat([out, q25, q75, avail], axis=1)
    out["n_profiled"] = g.size()

    for c in CATEGORICAL:
        if c in F.columns:
            m = F.groupby(lab, observed=True)[c].agg(
                lambda s: s.value_counts().idxmax() if s.notna().any() else "")
            sh = F.groupby(lab, observed=True)[c].agg(
                lambda s: float(s.value_counts(normalize=True).iloc[0])
                if s.notna().any() else np.nan)
            out[f"{c}__mode"] = m
            out[f"{c}__mode_share"] = sh
    if "is_multistate" in F.columns:
        out["frac_multistate"] = F.groupby(lab, observed=True).is_multistate.mean()

    # technical quality: a phenotype built mostly from short, gappy or badly
    # fitted trajectories is flagged, not deleted
    dur = out.get("duration_s__median")
    gap = out.get("gap_fraction__median")
    r2 = out.get("msd_logfit_r2__median")
    flags = pd.Series(False, index=out.index)
    if dur is not None:
        flags |= dur < SHORT_DURATION_S
    if gap is not None:
        flags |= gap > HIGH_GAP_FRACTION
    if r2 is not None:
        flags |= r2 < LOW_MSD_R2
    out["technical_quality_flag"] = flags
    out["technical_quality_reason"] = [
        ";".join(r for r, ok in (
            ("short_trajectories", dur is not None and dur.loc[i] < SHORT_DURATION_S),
            ("high_gap_fraction", gap is not None and gap.loc[i] > HIGH_GAP_FRACTION),
            ("poor_msd_fit", r2 is not None and r2.loc[i] < LOW_MSD_R2)) if ok)
        for i in out.index]

    # temporal interaction: a multi-state phenotype whose character is the
    # TRANSITION structure rather than the mean mobility
    sw = out.get("switching_rate_per_s__median")
    nt = out.get("n_transitions__median")
    out["temporal_interaction_phenotype"] = (
        (sw.fillna(0) > 0) & (nt.fillna(0) >= 1) if sw is not None and nt is not None
        else False)

    out = out.reset_index().rename(columns={"index": "cluster"})
    out.columns = ["cluster" if c in ("index", labels.name) else c
                   for c in out.columns]
    out["is_noise_category"] = out.cluster.astype(str).isin(NOISE_LABELS)
    return out


def profile_vector_columns(df: pd.DataFrame) -> list:
    """The motion columns used for profile similarity between clusters."""
    return [f"{c}__median" for c in PHYSICAL + STATE_OCC + TEMPORAL
            if f"{c}__median" in df.columns]


def descriptive_label(row: pd.Series) -> str:
    """A descriptive motion label from measured characteristics only.

    No molecular mechanism is implied; the label describes what the
    trajectories do, not why.
    """
    def g(name, default=np.nan):
        return row.get(f"{name}__median", default)

    occ = {"immobile": g("time_frac_immobile", 0) or 0,
           "confined": g("time_frac_confined", 0) or 0,
           "free": g("time_frac_free", 0) or 0,
           "directed": g("time_frac_directed", 0) or 0}
    dom = max(occ, key=occ.get)
    share = occ[dom]

    d = g("D_effective_100ms")
    a = g("alpha_nonnegative")
    dur = g("duration_s")
    nt = g("n_transitions", 0) or 0
    sw = g("switching_rate_per_s", 0) or 0

    bits = []
    if share >= 0.85:
        bits.append(f"persistently {dom}")
    elif share >= 0.5:
        bits.append(f"predominantly {dom}")
    else:
        bits.append("mixed-state")

    if np.isfinite(dur):
        bits.append("long-observed" if dur >= 5 else
                    "short-observed" if dur < 1.5 else "medium-observation")
    if np.isfinite(d):
        bits.append("very low mobility" if d < 0.05 else
                    "low mobility" if d < 0.3 else
                    "moderate mobility" if d < 1.0 else "high mobility")
    if np.isfinite(a):
        bits.append("strongly subdiffusive" if a < 0.4 else
                    "subdiffusive" if a < 0.8 else
                    "near-Brownian" if a < 1.2 else "superdiffusive")
    if nt >= 2 or sw > 0.8:
        bits.append("frequently switching")
    elif nt >= 1:
        bits.append("single transition")
    return ", ".join(bits)

