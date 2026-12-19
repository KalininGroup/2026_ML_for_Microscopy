"""Loaders for the day-effect investigation.

Three trajectory populations are kept explicitly distinct throughout:

  original   every track in the organisers' export for these wells
  qc_passed  original AND qc_pass == True (the organisers' own QC)
  retained   qc_passed AND retained == True in our cleaning pipeline

Spot tables are read either from the organisers' export (original positions,
every track) or from our cleaned export (retained tracks only).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .config import (CLEANED, FULL_OUT, HACK, SPOTS_CLEAN, WELL_FOLDER, WELLS,
                     DAY_OF)


@lru_cache(maxsize=1)
def movies() -> pd.DataFrame:
    """Movie metadata for the four wells, with day and encoding repaired."""
    M = pd.read_csv(HACK / "metadata" / "movies.csv")
    M = M[M.well_id.isin(WELLS)].copy()
    # the CSV holds the micro sign mangled by the original export; it carries
    # no information we rely on, but it should not appear in figures
    for c in ("source_movie_name", "source_well_folder"):
        M[c] = M[c].astype(str).str.replace("�", "u", regex=False)
    M["day"] = M.well_id.map(DAY_OF)
    M["frame_interval_ms"] = M.frame_interval_s * 1000
    M["movie_duration_s"] = M.last_frame_with_track * M.frame_interval_s
    return M.sort_values(["well_id", "acq_window", "movie_number"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def wells_meta() -> pd.DataFrame:
    W = pd.read_csv(HACK / "metadata" / "wells.csv")
    return W[W.well_id.isin(WELLS)].copy()


@lru_cache(maxsize=1)
def tracks_original() -> pd.DataFrame:
    """Every original track of the four wells (no QC filter applied)."""
    T = pd.read_parquet(HACK / "tables" / "tracks_all.parquet")
    T = T[T.well_id.isin(WELLS)].copy()
    T["day"] = T.well_id.map(DAY_OF)
    return T.set_index("track_id")


@lru_cache(maxsize=1)
def segments_original() -> pd.DataFrame:
    """DC-MSS segments ('All' analysis) for the four wells, all tracks."""
    S = pd.read_parquet(HACK / "tables" / "segments_all.parquet")
    S = S[S.well_id.isin(WELLS) & (S.analysis == "All")].copy()
    S["day"] = S.well_id.map(DAY_OF)
    return S


@lru_cache(maxsize=1)
def trajectory_qc() -> pd.DataFrame:
    """Our cleaning-pipeline QC table, restricted to the four wells."""
    Q = pd.read_parquet(CLEANED / "qc" / "trajectory_qc.parquet")
    Q = Q[Q.well_id.isin(WELLS)].copy()
    Q["day"] = Q.well_id.map(DAY_OF)
    return Q.set_index("track_id")


def populations() -> pd.DataFrame:
    """One row per original track, flagged by population membership."""
    Q = trajectory_qc()
    out = Q[["movie_id", "well_id", "day", "acq_window", "frame_interval_s",
             "qc_pass", "retained", "n_spots", "duration_s", "n_gaps"]].copy()
    out["qc_passed"] = out.qc_pass.fillna(False).astype(bool)
    out["retained"] = out.retained.fillna(False).astype(bool)
    out["original"] = True
    return out


def spots_original(movie_id: str, well_id: str | None = None) -> pd.DataFrame:
    if well_id is None:
        well_id = "_".join(movie_id.split("_")[:3])
    p = HACK / "wells" / WELL_FOLDER[well_id] / "spots" / f"{movie_id}.parquet"
    return pd.read_parquet(p)


def spots_clean(movie_id: str) -> pd.DataFrame:
    return pd.read_parquet(SPOTS_CLEAN / f"{movie_id}.parquet")


# ------------------------------------------------------- extracted features
@lru_cache(maxsize=1)
def features() -> tuple:
    """Primary fingerprint features + metadata already extracted on the full
    dataset. Returns (X, META, QC, SUP) restricted to the four wells."""
    F = FULL_OUT / "features"
    META = pd.read_parquet(F / "trajectory_metadata.parquet")
    keep = META.index[META.well_id.isin(WELLS)]
    X = pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
                   pd.read_parquet(F / "F2_primary.parquet"),
                   pd.read_parquet(F / "F3_primary.parquet")], axis=1)
    SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
    QC = pd.read_parquet(F / "feature_QC.parquet")
    M = META.loc[keep].copy()
    M["day"] = M.well_id.map(DAY_OF)
    return X.loc[keep], M, QC.loc[keep], SUP.loc[keep]


def cluster_labels(model_id: str) -> pd.Series:
    """Read a saved partition. Nothing is refitted."""
    p = FULL_OUT / "clustering" / "labels" / f"{model_id}.parquet"
    return pd.read_parquet(p)["cluster"]
