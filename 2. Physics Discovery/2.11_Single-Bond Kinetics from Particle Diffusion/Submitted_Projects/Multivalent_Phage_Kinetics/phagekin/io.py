"""Metadata and trajectory I/O.

Rules enforced here (Stage 1 requirements):
  * every movie is sorted by (track_id, frame);
  * displacements are computed strictly within a track (never across track IDs);
  * the actual Delta t between consecutive observations is kept (gaps are not
    collapsed onto the nominal frame interval);
  * coordinates are never clipped to the nominal field.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA, SPLITS


def load_conditions() -> pd.DataFrame:
    return pd.read_csv(DATA / "conditions.csv")


def load_movies(split: str) -> pd.DataFrame:
    """movies.csv for a split, merged with condition metadata where condition_id is known."""
    assert split in SPLITS, split
    m = pd.read_csv(DATA / split / "movies.csv")
    m["split"] = split
    if "condition_id" in m:
        c = load_conditions().rename(columns={"dt_s": "cond_dt_s"})
        m = m.merge(c, on="condition_id", how="left")
    return m


def load_all_movies() -> pd.DataFrame:
    return pd.concat([load_movies(s) for s in SPLITS], ignore_index=True)


def load_kinetics_truth() -> pd.DataFrame:
    return pd.read_csv(DATA / "examples_kinetics" / "kinetics.csv")


def load_tracks(split: str, movie_id: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / split / "tracks" / f"{movie_id}.parquet")
    df = df.sort_values(["track_id", "frame"], kind="mergesort").reset_index(drop=True)
    # promote coordinates to float64 before differencing
    df["x_um"] = df["x_um"].astype(np.float64)
    df["y_um"] = df["y_um"].astype(np.float64)
    return df


def add_steps(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-row step quantities relative to the *previous* observation of the same track.

    Columns: dx, dy, dt, dframe, dr2. The first row of each track gets NaN.
    Assumes df is a single movie sorted by (track_id, frame).
    """
    same = df["track_id"].to_numpy()[1:] == df["track_id"].to_numpy()[:-1]
    out = df.copy()
    for col, src in (("dx", "x_um"), ("dy", "y_um"), ("dt", "t_s"), ("dframe", "frame")):
        v = df[src].to_numpy(dtype=np.float64)
        d = np.full(len(df), np.nan)
        d[1:] = np.where(same, v[1:] - v[:-1], np.nan)
        out[col] = d
    out["dr2"] = out["dx"] ** 2 + out["dy"] ** 2
    return out


def iter_tracks(df: pd.DataFrame):
    """Yield (track_id, slice-array view) for a sorted single-movie frame, without groupby overhead."""
    tid = df["track_id"].to_numpy()
    breaks = np.flatnonzero(tid[1:] != tid[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(tid)]
    for s, e in zip(starts, ends):
        yield tid[s], s, e
