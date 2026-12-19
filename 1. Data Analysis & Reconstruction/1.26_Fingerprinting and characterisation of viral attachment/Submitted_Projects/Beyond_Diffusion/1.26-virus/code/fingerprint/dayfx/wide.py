"""Dataset-wide loaders and distance machinery.

`dayfx.io` is deliberately restricted to the four Wuhan Calu-3 wells of the
original day-effect investigation. This module covers every well, for the
inoculum-sensitivity analysis and the homogeneous-acquisition inventory.

Nothing here writes to, or modifies, the original export or the cleaned
datasets. Clustering partitions are only ever READ.

TERMINOLOGY
  The acquisition SETTING is keyed on the recorded nominal frame interval,
  which is exact metadata. The physical extent of the field of view attached
  to each setting is INFERRED from the spread of detections (Task 8) and has
  not been independently verified against microscope records.

  A recorded inoculum VOLUME is not a viral concentration. Two wells that
  received different volumes of the same preparation are expected to differ in
  delivered dose, but the delivered dose was not measured, and a volume
  difference is never reported here as a measured concentration difference.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLEANED, FULL_OUT, HACK, OUT

# ------------------------------------------------------------------- settings
SETTING_OF_RATE = {19.9: "S20", 20.0: "S20", 23.8: "S24", 23.9: "S24",
                   33.1: "S33", 49.8: "S50"}
#: inferred, not independently verified (see module docstring)
INFERRED_EXTENT_UM = {"S20": 128.920, "S24": 141.696, "S33": 196.468,
                      "S50": 128.920}
SETTING_LABEL = {
    "S20": "S20: ~20.0 ms frame interval, 2993 frames, inferred extent ~128.9 um",
    "S24": "S24: ~23.9 ms frame interval, 2508 frames, inferred extent ~141.7 um",
    "S33": "S33: 33.1 ms frame interval, 1809 frames, inferred extent ~196.5 um",
    "S50": "S50: 49.8 ms frame interval, 50 ms exposure, inferred extent ~128.9 um",
    "unknown": "unknown (frame interval invalid in the export)"}

STATES = ["immobile", "confined", "free", "directed"]

F1_COLS = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
           "asymmetry_wagner", "displacement_autocorr_normalized",
           "trajectory_complexity_index"]
F2_COLS = ["time_frac_immobile", "time_frac_confined", "time_frac_free",
           "time_frac_directed", "occupancy_entropy",
           "global_D_dcmss_gap_aware_time_weighted_mean",
           "global_mss_slope_median"]
F3_NUM = ["switching_rate_per_s", "longest_run_fraction",
          "half_mobility_change_normalized"]
F3_CAT = ["first_state", "final_state"]


@lru_cache(maxsize=1)
def acquisition() -> pd.DataFrame:
    """Per-movie acquisition table recovered in Task 8, with the setting key."""
    A = pd.read_csv(OUT / "tables" / "t8_movie_acquisition_all.csv")
    A["setting"] = A.frame_interval_nominal_ms.map(SETTING_OF_RATE).fillna("unknown")
    A["inferred_extent_um"] = A.setting.map(INFERRED_EXTENT_UM)
    return A


@lru_cache(maxsize=1)
def wells_all() -> pd.DataFrame:
    W = pd.read_csv(HACK / "metadata" / "wells.csv")
    for c in ("source_well_folder", "folder"):
        if c in W.columns:
            W[c] = W[c].astype(str).str.replace("�", "u", regex=False)
    return W


@lru_cache(maxsize=1)
def movies_all() -> pd.DataFrame:
    """Movie metadata for every well, joined to acquisition and well fields."""
    M = pd.read_csv(HACK / "metadata" / "movies.csv")
    for c in ("source_movie_name", "source_well_folder"):
        M[c] = M[c].astype(str).str.replace("�", "u", regex=False)
    A = acquisition()[["movie_id", "setting", "roi_um", "roi_area_um2",
                       "observed_extent_um", "extent_reaches_roi",
                       "frame_interval_nominal_ms", "inferred_extent_um"]]
    M = M.merge(A, on="movie_id", how="left")
    W = wells_all()[["well_id", "replicate", "inoculum_uL", "virus",
                     "virus_state", "variant", "folder"]]
    M = M.merge(W, on="well_id", how="left", suffixes=("", "_well"))
    M["day"] = M.replicate.astype(str)
    M["condition"] = (M.cell_line.astype(str) + " | " + M.virus.astype(str)
                      + " | " + M.variant_well.astype(str) + " | "
                      + M.virus_state_well.astype(str))
    M["n_frames"] = M.last_frame_with_track
    return M


@lru_cache(maxsize=1)
def qc_all() -> pd.DataFrame:
    """Our cleaning-pipeline QC table: one row per ORIGINAL trajectory."""
    Q = pd.read_parquet(CLEANED / "qc" / "trajectory_qc.parquet")
    Q["qc_passed"] = Q.qc_pass.fillna(False).astype(bool)
    Q["retained_b"] = Q.retained.fillna(False).astype(bool)
    return Q


@lru_cache(maxsize=1)
def metadata_all() -> pd.DataFrame:
    """Per-trajectory metadata of the 77,184 RETAINED trajectories."""
    M = pd.read_parquet(FULL_OUT / "features" / "trajectory_metadata.parquet")
    A = acquisition().set_index("movie_id")[["setting", "roi_area_um2", "roi_um"]]
    M = M.join(A, on="movie_id")
    M["setting"] = M.setting.fillna("unknown")
    M["day"] = M.replicate.astype(str)
    return M


@lru_cache(maxsize=1)
def features_all() -> pd.DataFrame:
    """Primary F1+F2+F3 descriptors for all retained trajectories."""
    F = FULL_OUT / "features"
    return pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
                      pd.read_parquet(F / "F2_primary.parquet"),
                      pd.read_parquet(F / "F3_primary.parquet")], axis=1)


@lru_cache(maxsize=1)
def segments_original_all() -> pd.DataFrame:
    """Original DC-MSS segments ('All' analysis) for every well, every track."""
    S = pd.read_parquet(HACK / "tables" / "segments_all.parquet",
                        columns=["track_id", "movie_id", "well_id", "analysis",
                                 "class_dcmss", "duration_s", "n_points"])
    return S[S.analysis == "All"].drop(columns=["analysis"])


@lru_cache(maxsize=1)
def segments_clean_all() -> pd.DataFrame:
    """Cleaned segments of retained trajectories, with the final class."""
    return pd.read_parquet(CLEANED / "datasets" / "all" / "segments.parquet",
                           columns=["track_id", "movie_id", "well_id",
                                    "class_dcmss", "class_final", "duration_s",
                                    "n_points"])


def spots_original_path(movie_id: str, well_id: str) -> Path:
    folder = wells_all().set_index("well_id").folder[well_id]
    return HACK / "wells" / folder / "spots" / f"{movie_id}.parquet"


# ====================================================================== maths
def js_matrix(Pm) -> np.ndarray:
    """Pairwise Jensen-Shannon DISTANCE (sqrt of the divergence, log base 2)."""
    Pm = np.asarray(Pm, float)
    A, B = Pm[:, None, :], Pm[None, :, :]
    Mid = 0.5 * (A + B)
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = np.where(A > 0, A * (np.log2(A) - np.log2(Mid)), 0.0)
        tb = np.where(B > 0, B * (np.log2(B) - np.log2(Mid)), 0.0)
    jsd = 0.5 * ta.sum(-1) + 0.5 * tb.sum(-1)
    return np.sqrt(np.clip(jsd, 0.0, None))


def js_pair(p, q) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        return np.nan
    if p.sum() <= 0 or q.sum() <= 0:
        return np.nan
    return float(js_matrix(np.vstack([p / p.sum(), q / q.sum()]))[0, 1])


def profiles(df: pd.DataFrame, key: str, lab_col: str, cats: list):
    """Row-normalised category profile per level of `key`, plus counts."""
    lab = pd.Categorical(df[lab_col].astype(str), categories=[str(c) for c in cats])
    tab = pd.crosstab(pd.Categorical(df[key]), lab, dropna=False)
    tab = tab.reindex(columns=[str(c) for c in cats], fill_value=0)
    n = tab.sum(axis=1).to_numpy()
    keep = n > 0
    return (list(np.array(tab.index)[keep]),
            tab.to_numpy(float)[keep] / n[keep, None], n[keep])


def weighted_occupancy(seg: pd.DataFrame, state_col: str, by: str,
                       weight: str = "duration_s") -> pd.DataFrame:
    """Time-weighted state occupancy per level of `by`; rows sum to 1."""
    w = pd.to_numeric(seg[weight], errors="coerce").fillna(0.0)
    tab = (seg.assign(_w=w)
              .pivot_table(index=by, columns=state_col, values="_w",
                           aggfunc="sum", fill_value=0.0))
    tab = tab.reindex(columns=STATES, fill_value=0.0)
    tot = tab.sum(axis=1).replace(0, np.nan)
    return tab.div(tot, axis=0)


def cliffs_delta(a, b) -> float:
    """Rank-based effect size in [-1, 1]; 0 means complete overlap."""
    a = np.asarray(pd.to_numeric(pd.Series(a), errors="coerce"), float)
    b = np.asarray(pd.to_numeric(pd.Series(b), errors="coerce"), float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return np.nan
    r = pd.Series(np.concatenate([a, b])).rank().to_numpy()
    U = r[:a.size].sum() - a.size * (a.size + 1) / 2.0
    return float(2.0 * U / (a.size * b.size) - 1.0)


def pooled_sd(values: pd.Series, group: pd.Series) -> float:
    """Pooled within-group SD of a movie-level statistic."""
    d = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"),
                      "g": group}).dropna(subset=["v"])
    if d.empty:
        return np.nan
    st = d.groupby("g").v.agg(["std", "count"])
    num = np.nansum((st["std"] ** 2) * (st["count"] - 1))
    den = np.nansum(st["count"] - 1)
    return float(np.sqrt(num / den)) if den > 0 else np.nan
