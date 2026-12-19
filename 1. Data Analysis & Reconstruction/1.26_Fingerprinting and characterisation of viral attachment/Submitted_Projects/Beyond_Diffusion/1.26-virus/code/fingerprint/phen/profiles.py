"""Physical, temporal and technical cluster profiles (request B8).

Links every candidate phenotype back to what its trajectories actually look
like, and flags the case the request singles out: a phenotype preferentially
associated with one condition but built mainly from short, fragmented or
poorly detected trajectories.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import NOISE, STATES

PHYSICAL = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
            "asymmetry_wagner", "displacement_autocorr_normalized",
            "trajectory_complexity_index"]
STATE_OCC = [f"time_frac_{s}" for s in STATES]
TEMPORAL = ["switching_rate_per_s", "longest_run_fraction",
            "half_mobility_change_normalized", "occupancy_entropy",
            "global_D_dcmss_gap_aware_time_weighted_mean",
            "global_mss_slope_median"]
TECHNICAL = ["duration_s", "n_spots", "gap_fraction", "n_gap_events",
             "max_consec_missing", "msd_logfit_r2", "n_valid_pairs",
             "bad_window_fraction"]
SUPPLEMENTARY = ["n_distinct_states", "n_state_runs", "n_transitions",
                 "first_state_duration_s", "last_state_duration_s",
                 "rate_toward_immobile_per_s", "rate_away_immobile_per_s",
                 "rate_immediate_reversals_per_s"]
CATEGORICAL = ["first_state", "final_state", "dominant_state",
               "occupied_state_set", "first_final_state"]

#: a cluster whose members are mostly this short / this gappy is flagged
SHORT_DURATION_S = 1.0
HIGH_GAP_FRACTION = 0.25


def load_feature_sources(out_dir: Path) -> dict:
    F = Path(out_dir) / "features"
    X = pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
                   pd.read_parquet(F / "F2_primary.parquet"),
                   pd.read_parquet(F / "F3_primary.parquet")], axis=1)
    SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
    QC = pd.read_parquet(F / "feature_QC.parquet")
    META = pd.read_parquet(F / "trajectory_metadata.parquet")
    cols = {}
    for src in (X, SUP, QC, META):
        for c in src.columns:
            cols.setdefault(c, src)
    return {"X": X, "SUP": SUP, "QC": QC, "META": META, "where": cols}


def _column(src: dict, name: str) -> pd.Series | None:
    frame = src["where"].get(name)
    return None if frame is None else frame[name]


def cluster_profile(model_id: str, analysis: str, labels: pd.Series,
                    src: dict) -> pd.DataFrame:
    """Median, IQR and availability of every profile variable per cluster."""
    lab = labels.astype(object)
    lab = lab.where(lab != -1, NOISE).astype(str)
    rows = {}
    numeric = PHYSICAL + STATE_OCC + TEMPORAL + TECHNICAL + SUPPLEMENTARY
    pieces = []
    for name in numeric:
        v = _column(src, name)
        if v is None:
            continue
        s = pd.to_numeric(v.reindex(lab.index), errors="coerce")
        g = s.groupby(lab.to_numpy())
        pieces.append(pd.DataFrame({
            f"{name}__median": g.median(), f"{name}__q25": g.quantile(.25),
            f"{name}__q75": g.quantile(.75), f"{name}__mean": g.mean(),
            f"{name}__frac_available": g.apply(lambda x: float(x.notna().mean()))}))
    P = pd.concat(pieces, axis=1) if pieces else pd.DataFrame(index=sorted(lab.unique()))

    # categorical modes and their share
    for name in CATEGORICAL:
        v = _column(src, name)
        if v is None:
            continue
        s = v.reindex(lab.index).astype(str)
        g = s.groupby(lab.to_numpy())
        P[f"{name}__mode"] = g.apply(lambda x: x.value_counts().index[0]
                                     if len(x) else "")
        P[f"{name}__mode_share"] = g.apply(
            lambda x: float(x.value_counts(normalize=True).iloc[0]) if len(x) else np.nan)

    ms = _column(src, "is_multistate")
    if ms is not None:
        P["frac_multistate"] = ms.reindex(lab.index).astype(float) \
            .groupby(lab.to_numpy()).mean()

    P.index.name = "cluster"
    P = P.reset_index()
    P.insert(0, "analysis", analysis)
    P.insert(0, "model_id", model_id)
    P["n_trajectories"] = lab.value_counts().reindex(P.cluster).to_numpy()
    P["is_noise_category"] = P.cluster == NOISE

    # the technical-quality flag the request asks for explicitly
    dur = P.get("duration_s__median")
    gap = P.get("gap_fraction__median")
    nsp = P.get("n_spots__median")
    glob_dur = pd.to_numeric(_column(src, "duration_s"), errors="coerce").median()
    P["short_trajectory_cluster"] = (
        dur < SHORT_DURATION_S if dur is not None else False)
    P["high_gap_cluster"] = (gap > HIGH_GAP_FRACTION if gap is not None else False)
    P["shorter_than_population_median"] = (
        dur < glob_dur if dur is not None else False)
    P["technical_quality_flag"] = (
        P.short_trajectory_cluster | P.high_gap_cluster)
    P["technical_quality_note"] = np.where(
        P.technical_quality_flag,
        "cluster members are predominantly short and/or gappy - any biological "
        "enrichment of this phenotype must be read together with its technical "
        "profile", "")

    # category 7: a temporal-interaction phenotype
    sw = P.get("switching_rate_per_s__median")
    lr = P.get("longest_run_fraction__median")
    hm = P.get("half_mobility_change_normalized__median")
    nt = P.get("n_transitions__median")
    P["temporal_interaction_phenotype"] = False
    if sw is not None and lr is not None:
        P["temporal_interaction_phenotype"] = (
            (pd.to_numeric(sw, errors="coerce") > 0)
            & ((pd.to_numeric(lr, errors="coerce") < 0.9)
               | (pd.to_numeric(hm, errors="coerce").abs() > 0.1)
               | (pd.to_numeric(nt, errors="coerce").fillna(0) >= 2)))
    return P


def representative_members(labels: pd.Series, scores: pd.DataFrame,
                           cluster, n: int = 12, seed: int = 42) -> pd.DataFrame:
    """Typical members of a cluster, not visually attractive ones.

    Members are ranked by distance to the cluster centroid in the model's own
    PCA space and sampled across the whole distance distribution, so the
    selection spans typical and peripheral members rather than only the most
    central ones.
    """
    lab = labels.astype(object)
    lab = lab.where(lab != -1, NOISE).astype(str)
    idx = lab.index[lab == str(cluster)]
    idx = idx.intersection(scores.index)
    if len(idx) == 0:
        return pd.DataFrame()
    S = scores.loc[idx].to_numpy(float)
    d = np.linalg.norm(S - S.mean(axis=0), axis=1)
    order = np.argsort(d)
    take = np.unique(np.linspace(0, len(order) - 1, min(n, len(order))).astype(int))
    sel = idx[order[take]]
    return pd.DataFrame({"track_id": sel,
                         "distance_to_centroid": d[order[take]],
                         "distance_percentile": 100 * take / max(len(order) - 1, 1),
                         "cluster": str(cluster)}).set_index("track_id")


def trajectory_coordinates(track_ids, spots_dir: Path,
                           meta: pd.DataFrame) -> pd.DataFrame:
    """Coordinates and final DC-MSS state for a handful of trajectories.

    Reads only the movies that actually contain the requested tracks; it is an
    on-demand helper for manual inspection, never part of a batch run.
    """
    want = pd.Index(track_ids)
    sub = meta.reindex(want).dropna(subset=["movie_id"])
    out = []
    for movie, g in sub.groupby("movie_id"):
        p = Path(spots_dir) / f"{movie}.parquet"
        if not p.exists():
            continue
        d = pd.read_parquet(p)
        out.append(d[d.track_id.isin(g.index)])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
