"""Technical validation + application of the cleaning thresholds.

Produces the one comprehensive trajectory-level QC table that contains EVERY
original trajectory (retained and excluded), all Boolean criterion flags, every
recomputed gap metric, all exclusion reasons and the primary exclusion reason.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CRITERION_ORDER, CRITERION_LABELS

STATES = ["immobile", "confined", "free", "directed"]
VALID_CLASSES = set(STATES) | {"unclassified"}
FRAC_COLS = ["frac_immobile", "frac_confined", "frac_free", "frac_directed",
             "frac_unclassified"]

# Technical checks whose failure makes a trajectory unusable ("essential").
ESSENTIAL_CHECKS = [
    "tech_track_id_unique",
    "tech_frame_interval_valid",
    "tech_frames_valid",
    "tech_duration_nonneg",
    "tech_duration_consistent",
    "tech_min_two_spots",
    "tech_spots_present",
    "tech_n_spots_match",
    "tech_no_duplicate_frames",
    "tech_xy_finite",
    "tech_time_finite",
    "tech_time_ordered",
    "tech_expected_frames_valid",
    "tech_frac_in_range",
    "tech_frac_sums_to_one",
    "tech_segments_present",
    "tech_segment_classes_valid",
    "tech_segment_coverage",
    "tech_segment_npoints_consistent",
    "tech_segment_frames_match_spots",
]

# Checks that are reported but never cause exclusion.
ADVISORY_CHECKS = [
    "adv_n_gaps_matches_metadata",
    "adv_start_end_frame_match_spots",
    "adv_time_matches_frame_times",
    "adv_spot_order_sorted_in_file",
    "adv_n_segments_matches_metadata",
    "adv_frac_unclassified_matches_segments",
    "adv_frac_had_nan",
]


def _seg_track_rollup(segs_all: pd.DataFrame, seg_qc: pd.DataFrame) -> pd.DataFrame:
    """Per-track rollup of the 'All' segmentation + its recomputed QC.

    Fully vectorised (no groupby.apply): the segment table has ~370k rows.
    """
    a = segs_all[segs_all["analysis"] == "All"].copy()
    # Segments share their boundary point, so each segment contributes n_points-1
    # point intervals; this matches the organisers' point-occupancy convention.
    a["w"] = (a["n_points"] - 1).clip(lower=0)
    a["npoints_bad"] = a["n_points"] != (a["end_idx"] - a["start_idx"] + 1)
    a["invalid_class"] = ~a["class_final"].isin(VALID_CLASSES)
    a["is_unclassified"] = a["class_final"] == "unclassified"
    a["w_unclassified"] = a["w"].where(a["is_unclassified"], 0)

    out = a.groupby("track_id", sort=False).agg(
        n_segments_all_obs=("seg_idx", "size"),
        seg_start_idx_min=("start_idx", "min"),
        seg_end_idx_max=("end_idx", "max"),
        n_segments_npoints_bad=("npoints_bad", "sum"),
        n_segments_invalid_class=("invalid_class", "sum"),
        n_segments_unclassified=("is_unclassified", "sum"),
        _w_tot=("w", "sum"),
        _w_unc=("w_unclassified", "sum"),
    )
    out["frac_unclassified_from_segments"] = (
        out["_w_unc"] / out["_w_tot"].replace(0, np.nan))
    out = out.drop(columns=["_w_tot", "_w_unc"])

    aq = seg_qc[seg_qc["analysis"] == "All"].copy()
    aq["index_invalid"] = ~aq["seg_index_valid"].fillna(False).astype(bool)
    aq["frame_mismatch"] = (
        (aq["seg_first_frame_obs"] != aq["seg_start_frame_meta"])
        | (aq["seg_last_frame_obs"] != aq["seg_end_frame_meta"]))
    aq["has_gaps"] = aq["seg_missing_frames"] > 0
    qout = aq.groupby("track_id", sort=False).agg(
        n_segments_index_invalid=("index_invalid", "sum"),
        n_segments_frame_mismatch=("frame_mismatch", "sum"),
        n_segments_with_gaps=("has_gaps", "sum"),
        max_segment_gap_fraction=("seg_gap_fraction", "max"),
    )
    return out.join(qout, how="outer").reset_index()


def build_trajectory_qc(cfg, tracks: pd.DataFrame, spot_qc: pd.DataFrame,
                        segs_all: pd.DataFrame, seg_qc: pd.DataFrame) -> pd.DataFrame:
    """Assemble the comprehensive trajectory-level QC table."""
    df = tracks.copy()

    # ---------------------------------------------------------- spot-derived
    df = df.merge(spot_qc.drop(columns=["movie_id"]), on="track_id", how="left")
    has_spots = df["n_spots_obs"].notna()
    df["has_spot_data"] = has_spots

    roll = _seg_track_rollup(segs_all, seg_qc)
    df = df.merge(roll, on="track_id", how="left")

    # -------------------------------------------- metadata-derived gap metrics
    df["expected_frames_meta"] = df["end_frame"] - df["start_frame"] + 1
    df["missing_frames_meta"] = df["expected_frames_meta"] - df["n_spots"]
    df["gap_fraction_meta"] = (df["missing_frames_meta"]
                               / df["expected_frames_meta"].replace(0, np.nan))

    # Independently verified values (from the actual spot frame sequence) are the
    # ones used for filtering; fall back to metadata only when spots are missing.
    df["expected_frames"] = df["expected_frames_obs"].fillna(df["expected_frames_meta"])
    df["missing_frames"] = df["missing_frames_obs"].fillna(df["missing_frames_meta"])
    df["gap_fraction"] = df["gap_fraction_obs"].fillna(df["gap_fraction_meta"])

    # --------------------------------------------------- motion-state fractions
    df["frac_had_nan"] = df[FRAC_COLS].isna().any(axis=1)
    frac_sum = df[FRAC_COLS].sum(axis=1, skipna=True)
    df["frac_sum"] = frac_sum
    if cfg.treat_nan_frac_as_zero:
        unc = df["frac_unclassified"].fillna(0.0)
    else:
        unc = df["frac_unclassified"]
    df["frac_unclassified_used"] = unc

    # Dominant motion state = argmax over all five occupancy fractions (NaN -> 0).
    # Used ONLY for QC stratification, never as a cleaning criterion.
    dom = df[FRAC_COLS].fillna(0.0)
    df["dominant_state"] = np.where(
        dom.to_numpy().max(axis=1) > 0,
        dom.idxmax(axis=1).str.replace("frac_", "", regex=False),
        "none")

    # ------------------------------------------------------ technical checks
    dur_calc = (df["end_frame"] - df["start_frame"]) * df["frame_interval_s"]
    nz = lambda s: s.fillna(0)  # noqa: E731

    df["tech_track_id_unique"] = ~df["track_id"].duplicated(keep=False)
    df["tech_frame_interval_valid"] = (df["frame_interval_s"] > 0) & np.isfinite(df["frame_interval_s"])
    df["tech_frames_valid"] = (df["start_frame"] >= 0) & (df["end_frame"] >= df["start_frame"])
    df["tech_duration_nonneg"] = (df["duration_s"] >= 0) & np.isfinite(df["duration_s"])
    df["tech_duration_consistent"] = (df["duration_s"] - dur_calc).abs() <= cfg.duration_tol_s
    df["tech_min_two_spots"] = df["n_spots"] >= 2
    df["tech_spots_present"] = has_spots
    df["tech_n_spots_match"] = has_spots & (nz(df["n_spots_obs"]) == df["n_spots"])
    df["tech_no_duplicate_frames"] = has_spots & (nz(df["n_dup_frames_obs"]) == 0)
    df["tech_xy_finite"] = has_spots & (nz(df["n_bad_xy_spots"]) == 0)
    df["tech_time_finite"] = has_spots & (nz(df["n_bad_time_spots"]) == 0)
    df["tech_time_ordered"] = has_spots & (nz(df["n_time_decrease"]) == 0) & (nz(df["n_nonmonotonic_obs"]) == 0)
    df["tech_expected_frames_valid"] = (df["expected_frames"] > 0) & (df["missing_frames"] >= 0)
    in_range = df[FRAC_COLS].apply(lambda s: s.isna() | ((s >= -1e-9) & (s <= 1 + 1e-9)))
    df["tech_frac_in_range"] = in_range.all(axis=1)
    df["tech_frac_sums_to_one"] = (frac_sum - 1.0).abs() <= cfg.frac_sum_tol
    df["tech_segments_present"] = nz(df["n_segments_all_obs"]) >= 1
    df["tech_segment_classes_valid"] = nz(df["n_segments_invalid_class"]) == 0
    df["tech_segment_coverage"] = (
        (df["seg_start_idx_min"] == 1) & (df["seg_end_idx_max"] == df["n_spots"]))
    df["tech_segment_npoints_consistent"] = nz(df["n_segments_npoints_bad"]) == 0
    df["tech_segment_frames_match_spots"] = (
        (nz(df["n_segments_index_invalid"]) == 0) & (nz(df["n_segments_frame_mismatch"]) == 0))

    # ------------------------------------------------------- advisory checks
    df["adv_n_gaps_matches_metadata"] = df["n_gaps"] == df["missing_frames"]
    df["adv_start_end_frame_match_spots"] = has_spots & (
        (nz(df["first_frame_obs"]) == df["start_frame"])
        & (nz(df["last_frame_obs"]) == df["end_frame"]))
    df["adv_time_matches_frame_times"] = has_spots & (
        df["max_time_frame_dev_s"].fillna(np.inf) <= cfg.time_frame_tol_s)
    df["adv_spot_order_sorted_in_file"] = has_spots & (nz(df["n_unsorted_in_file"]) == 0)
    df["adv_n_segments_matches_metadata"] = nz(df["n_segments_all_obs"]) == df["n_segments_all"]
    df["adv_frac_unclassified_matches_segments"] = (
        (df["frac_unclassified_from_segments"].fillna(0.0)
         - df["frac_unclassified_used"].fillna(0.0)).abs() <= 0.02)
    df["adv_frac_had_nan"] = ~df["frac_had_nan"]

    # Several checks involve nullable (Int64 / boolean) dtypes whose comparisons
    # yield pd.NA.  A check that cannot be evaluated counts as failed.
    for c in ESSENTIAL_CHECKS + ADVISORY_CHECKS:
        df[c] = df[c].fillna(False).astype(bool)

    df["pass_technical_validation"] = df[ESSENTIAL_CHECKS].all(axis=1)
    df["n_failed_technical_checks"] = (~df[ESSENTIAL_CHECKS]).sum(axis=1)
    df["failed_technical_checks"] = (~df[ESSENTIAL_CHECKS]).apply(
        lambda r: ";".join([c for c, v in zip(ESSENTIAL_CHECKS, r) if v]), axis=1)
    df["advisory_flags_raised"] = (~df[ADVISORY_CHECKS]).apply(
        lambda r: ";".join([c for c, v in zip(ADVISORY_CHECKS, r) if v]), axis=1)

    # --------------------------------------------------- local-gap evaluability
    # Distinguish "genuinely too short for a window" (allowed to pass) from
    # "could not be computed because of missing / invalid data" (not accepted).
    too_short = has_spots & (df["expected_frames"] < df["window_W"])
    computed = df["local_gap_evaluable"].fillna(False).astype(bool)
    spots_usable = (df["tech_spots_present"] & df["tech_n_spots_match"]
                    & df["tech_no_duplicate_frames"] & df["tech_xy_finite"])
    df["local_gap_evaluable"] = computed
    df["local_gap_status"] = np.select(
        [computed, too_short & spots_usable, ~has_spots],
        ["evaluated", "too_short", "no_spot_data"],
        default="invalid_spot_data")

    # --------------------------------------------------------- cleaning criteria
    df["pass_qc"] = df["qc_pass"].astype(bool)
    df["pass_min_spots"] = df["n_spots"] >= cfg.MIN_SPOTS
    df["pass_min_duration"] = df["duration_s"] >= cfg.MIN_DURATION_S
    df["pass_global_gap"] = df["gap_fraction"] <= cfg.MAX_GAP_FRAC
    df["pass_unclassified"] = df["frac_unclassified_used"] <= cfg.MAX_UNCLASSIFIED_FRAC
    df["pass_local_gap"] = np.select(
        [df["local_gap_status"] == "evaluated",
         df["local_gap_status"] == "too_short"],
        [df["bad_window_fraction"] <= cfg.MAX_BAD_WINDOW_FRAC, True],
        default=False)

    for c in CRITERION_ORDER:
        df[c] = df[c].fillna(False).astype(bool)

    df["retained"] = df[CRITERION_ORDER].all(axis=1)
    df["n_failed_criteria"] = (~df[CRITERION_ORDER]).sum(axis=1)
    df["exclusion_reasons"] = (~df[CRITERION_ORDER]).apply(
        lambda r: ";".join([CRITERION_LABELS[c] for c, v in zip(CRITERION_ORDER, r) if v]),
        axis=1)
    failed_first = (~df[CRITERION_ORDER]).to_numpy().argmax(axis=1)
    df["primary_exclusion_reason"] = np.where(
        df["retained"], "retained",
        [CRITERION_LABELS[CRITERION_ORDER[i]] for i in failed_first])
    df["primary_exclusion_criterion"] = np.where(
        df["retained"], "retained", [CRITERION_ORDER[i] for i in failed_first])
    return df
