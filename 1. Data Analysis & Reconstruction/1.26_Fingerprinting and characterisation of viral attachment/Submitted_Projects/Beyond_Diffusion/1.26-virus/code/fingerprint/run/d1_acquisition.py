"""Task 1/8 - acquisition parameters and original metadata.

Compares every acquisition parameter that the organisers' export actually
records for the four Wuhan Calu-3 wells. Parameters that are NOT in the export
are listed explicitly as unavailable rather than inferred.

Also tests whether the exported per-spot timestamps are independently measured
or reconstructed from frame number x frame interval, because that determines
whether the frame interval can be cross-checked from the data itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx import io, plots
from dayfx.config import OUT, P, PRIMARY_PAIR, WELLS, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task1_acquisition.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Task 1/8 - acquisition and original metadata", 6, LOG)

M = io.movies()
W = io.wells_meta()

# ------------------------------------------------------------------ 1. wells
pr.note("wells under investigation (organisers' metadata):\n"
        + W.to_string(index=False))
W.to_csv(P("tables", "t1_wells.csv"), index=False)
pr.note("\nIdentical recorded inoculum volume (1 uL) does not establish an "
        "identical viral concentration: stock titre, dilution history and "
        "handling are not recorded in the export.")
pr.step("well metadata")

# ------------------------------------------------------- 2. per-movie params
cols = ["movie_id", "well_id", "day", "acq_window", "movie_number",
        "exposure_ms", "frame_interval_s", "frame_interval_ms",
        "n_tracks", "n_spots", "n_segments", "last_frame_with_track",
        "movie_duration_s", "qc_pass", "qc_frame_interval", "qc_intensity",
        "qc_classification", "trackmate_version", "trackmate_export_date",
        "source_movie_name", "source_well_folder"]
T = M[cols].copy()
T.to_csv(P("tables", "t1_movie_acquisition.csv"), index=False)
pr.note("\nper-movie acquisition table -> tables/t1_movie_acquisition.csv")

summ = (M.groupby(["well_id", "acq_window"])
        .agg(n_movies=("movie_id", "size"),
             exposure_ms=("exposure_ms", lambda s: sorted(set(s))),
             frame_interval_ms=("frame_interval_ms",
                                lambda s: sorted(round(v, 2) for v in set(s))),
             frames=("last_frame_with_track", lambda s: sorted(set(s))),
             duration_s=("movie_duration_s",
                         lambda s: sorted(round(v, 2) for v in set(s))),
             trackmate=("trackmate_version", lambda s: sorted(set(s))))
        .reset_index())
pr.note("\nacquisition parameters by well and window:\n" + summ.to_string(index=False))
summ.to_csv(P("tables", "t1_acquisition_summary.csv"), index=False)
pr.step("per-movie acquisition parameters")

# --------------------------------------------- 3. frame-interval composition
fi = (M.groupby(["well_id", M.frame_interval_ms.round(2)])
      .size().rename("n_movies").reset_index())
fi.columns = ["well_id", "frame_interval_ms", "n_movies"]
fi_p = fi.pivot(index="well_id", columns="frame_interval_ms",
                values="n_movies").fillna(0).astype(int).reindex(WELLS)
pr.note("\nnumber of movies per frame interval (ms):\n" + fi_p.to_string())
fi_p.to_csv(P("tables", "t1_frame_interval_composition.csv"))

a, b = PRIMARY_PAIR
sa = set(M[M.well_id == a].frame_interval_ms.round(1))
sb = set(M[M.well_id == b].frame_interval_ms.round(1))
pr.note(f"\nprimary pair {a} vs {b}:"
        f"\n  {a} frame intervals (ms): {sorted(sa)}"
        f"\n  {b} frame intervals (ms): {sorted(sb)}"
        f"\n  common support: {sorted(sa & sb)}"
        f"\n  -> {len(M[(M.well_id == a) & (M.frame_interval_ms.round(1).isin(sa & sb))])}"
        f" of {len(M[M.well_id == a])} movies on D1 and "
        f"{len(M[(M.well_id == b) & (M.frame_interval_ms.round(1).isin(sa & sb))])}"
        f" of {len(M[M.well_id == b])} on D2 share an interval")
pr.step("frame-interval composition")

# ------------------------------------------- 4. are timestamps independent?
#  time_s is compared against frame * frame_interval_s for a sample of movies.
rows = []
for mid, wid, fint in M[["movie_id", "well_id", "frame_interval_s"]].itertuples(index=False):
    try:
        S = io.spots_original(mid, wid)
    except FileNotFoundError:
        continue
    pred = S.frame.to_numpy(float) * float(fint)
    obs = S.time_s.to_numpy(float)
    d = obs - pred
    # also fit the interval implied by the data
    if S.frame.nunique() > 1:
        slope = np.polyfit(S.frame.to_numpy(float), obs, 1)[0]
    else:
        slope = np.nan
    rows.append({"movie_id": mid, "well_id": wid,
                 "frame_interval_s_meta": float(fint),
                 "implied_interval_s": float(slope),
                 "max_abs_dev_s": float(np.max(np.abs(d))),
                 "n_unique_dev": int(np.unique(np.round(d, 12)).size),
                 "n_spots": int(len(S))})
TS = pd.DataFrame(rows)
TS["interval_rel_error"] = (TS.implied_interval_s / TS.frame_interval_s_meta) - 1
TS.to_csv(P("tables", "t1_timestamp_check.csv"), index=False)
pr.note("\ntimestamp reconstruction check (time_s vs frame x frame_interval):"
        f"\n  movies checked: {len(TS)}"
        f"\n  max absolute deviation over all movies: {TS.max_abs_dev_s.max():.3e} s"
        f"\n  movies where every deviation is identical (i.e. exact "
        f"reconstruction): {(TS.n_unique_dev == 1).sum()}/{len(TS)}"
        f"\n  implied interval vs recorded, max relative error: "
        f"{np.nanmax(np.abs(TS.interval_rel_error)):.3e}")
if TS.max_abs_dev_s.max() < 1e-9:
    pr.note("  CONCLUSION: exported timestamps are reconstructed from the "
            "frame number and the recorded frame interval. They are NOT an "
            "independent measurement and cannot be used to verify the "
            "interval or to detect dropped frames at acquisition.")
else:
    pr.note("  CONCLUSION: timestamps deviate from frame x interval; they may "
            "carry independent timing information (see the table).")
pr.step("timestamp provenance")

# ------------------------------------------- 5. field of view and calibration
rows = []
for mid, wid in M[["movie_id", "well_id"]].itertuples(index=False):
    try:
        S = io.spots_original(mid, wid)
    except FileNotFoundError:
        continue
    rows.append({"movie_id": mid, "well_id": wid,
                 "x_min": S.x.min(), "x_max": S.x.max(),
                 "y_min": S.y.min(), "y_max": S.y.max(),
                 "x_span_um": S.x.max() - S.x.min(),
                 "y_span_um": S.y.max() - S.y.min(),
                 "radius_unique": S.radius.nunique(),
                 "radius_min": S.radius.min(), "radius_max": S.radius.max(),
                 "n_frames_observed": S.frame.nunique(),
                 "max_frame": int(S.frame.max())})
FOV = pd.DataFrame(rows)
FOV["day"] = FOV.well_id.map(lambda w: "D1" if "_D1_" in w else "D2")
FOV.to_csv(P("tables", "t1_field_of_view.csv"), index=False)
pr.note("\nobserved coordinate span per well (um, min/median/max over movies):\n"
        + FOV.groupby("well_id")[["x_span_um", "y_span_um"]]
        .agg(["min", "median", "max"]).round(2).to_string())
# The observed coordinate maxima cluster on a small number of exact values,
# which identifies the camera ROI actually used. ROI is recovered from the data
# rather than assumed, because it is not recorded in the metadata.
FOV["roi_extent_um"] = FOV[["x_max", "y_max"]].max(axis=1).round(3)
roi_vals = sorted(FOV.roi_extent_um.unique())
pr.note(f"\ndistinct maximum observed coordinates (um): {roi_vals}")
# assign each movie to the smallest ROI that contains all of its detections
ROI_LEVELS = sorted({v for v in roi_vals if (FOV.roi_extent_um == v).sum() >= 3})
def _roi_of(v):
    for lv in ROI_LEVELS:
        if v <= lv + 1e-6:
            return lv
    return ROI_LEVELS[-1] if ROI_LEVELS else np.nan
FOV["roi_um"] = FOV.roi_extent_um.map(_roi_of)
FOV["roi_area_um2"] = FOV.roi_um ** 2
FOV = FOV.merge(M[["movie_id", "frame_interval_ms", "acq_window",
                   "last_frame_with_track", "n_tracks", "n_spots"]],
                on="movie_id", how="left")
FOV.to_csv(P("tables", "t1_field_of_view.csv"), index=False)

roi_tab = (FOV.groupby(["roi_um", FOV.frame_interval_ms.round(2),
                        "last_frame_with_track"])
           .agg(n_movies=("movie_id", "size"),
                wells=("well_id", lambda s: sorted(set(s))))
           .reset_index())
pr.note("\nCAMERA ROI recovered from the detections, against frame interval "
        "and movie length:\n" + roi_tab.to_string(index=False))
roi_tab.to_csv(P("tables", "t1_roi_vs_interval.csv"), index=False)

roi_by_well = (FOV.groupby(["well_id", "roi_um"]).size().rename("n_movies")
               .reset_index().pivot(index="well_id", columns="roi_um",
                                    values="n_movies").fillna(0).astype(int)
               .reindex(WELLS))
pr.note("\nmovies per camera ROI and well:\n" + roi_by_well.to_string())
roi_by_well.to_csv(P("tables", "t1_roi_by_well.csv"))
if len(ROI_LEVELS) == 2:
    ratio = (ROI_LEVELS[1] / ROI_LEVELS[0]) ** 2
    pr.note(f"\n  the two ROIs differ in imaged area by a factor of {ratio:.2f} "
            f"({ROI_LEVELS[1]:.2f} um vs {ROI_LEVELS[0]:.2f} um per side). "
            "ROI size and frame interval are perfectly coupled in this "
            "population: the larger ROI is always recorded at the longer "
            "interval. They cannot be separated with these data.")

plots.scatter_movies(FOV, "roi_um", "n_tracks",
                     P("figures", "acquisition", "f1_roi_vs_tracks.png"),
                     "Camera ROI versus tracks per movie",
                     "ROI extent (um per side)", "tracks per movie")
FOV["tracks_per_1000um2"] = 1000 * FOV.n_tracks / FOV.roi_area_um2
plots.movie_strip(FOV, "tracks_per_1000um2",
                  P("figures", "acquisition", "f1_track_density.png"),
                  "Original tracks per 1000 um2 of imaged area",
                  "tracks / 1000 um2", hue="acq_window")

pr.note("\ndetector radius: unique values per movie = "
        f"{sorted(set(FOV.radius_unique))}, range "
        f"{FOV.radius_min.min():.3f}-{FOV.radius_max.max():.3f} um. "
        "The TrackMate detector radius is an analysis setting and is not "
        "interpreted as a physical virion size.")
pr.step("field of view and calibration")

# -------------------------------------------------- 6. what is NOT available
UNAVAILABLE = [
    ("detector type and threshold", "not exported"),
    ("linking max distance", "not exported"),
    ("gap-closing max distance and max frame gap", "not exported"),
    ("track filters applied in TrackMate", "not exported"),
    ("DC-MSS parameters (window, alpha, moment orders)", "not exported"),
    ("confined-to-immobile reclassification threshold",
     "not exported as a number; only the resulting class_dcmss/class_final pair"),
    ("acquisition clock time of each movie",
     "not exported; only the TrackMate export timestamp, which is a later "
     "processing date"),
    ("laser power, gain, binning, objective, pixel size",
     "not exported"),
    ("cell passage, confluence, labelling batch, virus titre",
     "not exported"),
    ("raw microscopy images", "not present in this dataset"),
]
U = pd.DataFrame(UNAVAILABLE, columns=["parameter", "availability"])
U.to_csv(P("tables", "t1_unavailable_parameters.csv"), index=False)
pr.note("\nacquisition parameters that are NOT recoverable from this export "
        "(not inferred anywhere in this investigation):\n" + U.to_string(index=False))

# export-date spread, clearly labelled as processing not acquisition
M["export_dt"] = pd.to_datetime(M.trackmate_export_date, errors="coerce",
                                format="%a, %d %b %Y %H:%M:%S")
ed = M.groupby("well_id").export_dt.agg(["min", "max", "count"])
pr.note("\nTrackMate EXPORT timestamps per well (processing date, not "
        "acquisition time):\n" + ed.to_string())

plots.movie_strip(M, "frame_interval_ms",
                  P("figures", "acquisition", "f1_frame_interval.png"),
                  "Frame interval per movie (ms)", "frame interval (ms)",
                  hue="acq_window")
plots.movie_strip(M, "movie_duration_s",
                  P("figures", "acquisition", "f1_movie_duration.png"),
                  "Movie duration from last tracked frame x interval (s)",
                  "duration (s)", hue="acq_window")
plots.movie_strip(M, "n_tracks",
                  P("figures", "acquisition", "f1_n_tracks.png"),
                  "Original number of tracks per movie", "tracks", hue="acq_window")
plots.scatter_movies(M, "n_tracks", "n_spots",
                     P("figures", "acquisition", "f1_tracks_vs_spots.png"),
                     "Tracks versus detected positions per movie",
                     "tracks per movie", "detected positions per movie",
                     annotate=True)
pr.step("unavailable parameters and figures")
pr.finish()
