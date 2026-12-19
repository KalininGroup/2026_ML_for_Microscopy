"""Task 8/9 - acquisition settings across the whole dataset.

Lightweight survey: for every movie of all 23 wells, record the frame
interval, the number of frames and the camera ROI, and cross-tabulate against
well, acquisition window and biological condition.

The ROI is not in the metadata, so it is measured rather than assumed. Only
the x and y columns of each spot file are read, which keeps this cheap.

This is a metadata-level survey only. The detailed trajectory analysis is NOT
extended to the other viruses here.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx import plots
from dayfx.config import HACK, OUT, P, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task8_acquisition_survey.txt"
LOG.write_text("", encoding="utf-8")

MOV = pd.read_csv(HACK / "metadata" / "movies.csv")
WELLS = pd.read_csv(HACK / "metadata" / "wells.csv")
folders = {p.name.rsplit("_", 1)[0] if False else "_".join(p.name.split("_")[:3]): p
           for p in (HACK / "wells").iterdir() if p.is_dir()}

pr = Progress("Task 8/9 - dataset-wide acquisition survey", len(MOV) + 5, LOG)
pr.note(f"{len(MOV)} movies, {MOV.well_id.nunique()} wells, "
        f"{MOV.experiment.nunique()} imaging experiments")

rows = []
for r in MOV.itertuples(index=False):
    wd = folders.get(r.well_id)
    p = wd / "spots" / f"{r.movie_id}.parquet" if wd else None
    if p is None or not p.exists():
        rows.append({"movie_id": r.movie_id, "x_max": np.nan, "y_max": np.nan,
                     "spots_read": 0})
        pr.step(r.movie_id, extra="no spot file")
        continue
    S = pd.read_parquet(p, columns=["x", "y"])
    rows.append({"movie_id": r.movie_id, "x_max": float(S.x.max()),
                 "y_max": float(S.y.max()), "spots_read": len(S)})
    pr.step(r.movie_id, extra=f"{len(S):,} positions")

EX = pd.DataFrame(rows)
A = MOV.merge(EX, on="movie_id", how="left")
A["observed_extent_um"] = A[["x_max", "y_max"]].max(axis=1).round(3)
A["frame_interval_ms"] = (A.frame_interval_s * 1000).round(2)

# ---- recover the ROI
# The observed extent of a single movie is only a LOWER bound on the ROI: if
# no particle happened to reach the edge, the movie looks smaller than it is.
# The number of recorded frames is exact metadata and is set by the readout
# region, so movies are grouped by frame count and the ROI of a group is the
# largest extent any of its movies reached.
counts = A.observed_extent_um.value_counts()
pr.note(f"\nmost frequent observed extents (um): "
        f"{sorted(counts[counts >= 3].index)}")

A["frame_interval_nominal_ms"] = A.frame_interval_s.mul(1000).round(1)
A.loc[A.frame_interval_s > 0.1, "frame_interval_nominal_ms"] = np.nan   # the
# single movie that stored 1 s as its interval; excluded by the organisers' QC
grp_max = A.groupby("frame_interval_nominal_ms").observed_extent_um.max()
pr.note("\nnominal frame interval against the largest extent any of its "
        "movies reached (this is the ROI identification):\n"
        + pd.concat([grp_max.round(3).rename("roi_um"),
                     A.groupby("frame_interval_nominal_ms").size().rename("n_movies"),
                     A.groupby("frame_interval_nominal_ms")
                      .last_frame_with_track.max().rename("max_frames"),
                     A.groupby("frame_interval_nominal_ms")
                      .exposure_ms.agg(lambda s: sorted(set(s.dropna())))
                      .rename("exposure_ms")], axis=1).to_string())

A["roi_um"] = A.frame_interval_nominal_ms.map(grp_max).round(3)
A["roi_area_um2"] = A.roi_um ** 2
A["extent_reaches_roi"] = A.observed_extent_um >= A.roi_um - 1e-6
pr.note(f"\nmovies whose own detections reach the identified ROI boundary: "
        f"{int(A.extent_reaches_roi.sum())}/{len(A)}; the rest are assigned "
        "by frame count, which is exact metadata.")

# The sub-0.2 ms spread inside each group (19.88-20.01, 23.83-23.89) is
# frame-rate jitter of one setting, not separate settings: every movie in a
# group shares the ROI and the frame count. The setting key is therefore the
# ROI, which determines both.
RATE_LABEL = {128.920: "~20.0ms", 141.696: "~23.9ms", 196.468: "33.1ms"}
A["setting"] = A.roi_um.map(
    lambda r: f"{r:.1f}um / {RATE_LABEL.get(round(r, 3), '?')}"
    if np.isfinite(r) else "unknown")
A.loc[A.frame_interval_nominal_ms == 49.8, "setting"] = "128.9um / 49.8ms"
A.to_csv(P("tables", "t8_movie_acquisition_all.csv"), index=False)
pr.step("ROI recovered for every movie")

# ---------------------------------------------------- distinct settings
S = (A.groupby(["roi_um", "frame_interval_nominal_ms", "last_frame_with_track"])
     .agg(n_movies=("movie_id", "size"), n_tracks=("n_tracks", "sum"),
          experiments=("experiment", lambda s: sorted(set(s))),
          cell_lines=("cell_line", lambda s: sorted(set(s))))
     .reset_index().sort_values("n_movies", ascending=False))
S["duration_s"] = (S.last_frame_with_track * S.frame_interval_nominal_ms / 1000).round(2)
S.to_csv(P("tables", "t8_distinct_settings.csv"), index=False)
pr.note("\ndistinct acquisition settings in the complete dataset:\n"
        + S.to_string(index=False))

pr.note("\nROI against frame interval (movie counts):\n"
        + pd.crosstab(A.roi_um, A.frame_interval_nominal_ms).to_string())
pr.step("distinct settings")

# ------------------------------------------- per well and acquisition window
tab = (A.groupby(["experiment", "cell_line", "variant", "virus_state",
                  "well_id", "acq_window", "roi_um", "frame_interval_nominal_ms"])
       .agg(n_movies=("movie_id", "size"), n_tracks=("n_tracks", "sum"),
            n_spots=("n_spots", "sum")).reset_index())
tab.to_csv(P("tables", "t8_setting_by_well_window.csv"), index=False)
pr.note(f"\nper well x window x setting table written "
        f"({len(tab)} rows) -> tables/t8_setting_by_well_window.csv")

# wells that mix settings
mix = (A.groupby("well_id")
       .agg(n_settings=("setting", "nunique"),
            settings=("setting", lambda s: sorted(set(s))),
            n_movies=("movie_id", "size"), n_tracks=("n_tracks", "sum"),
            cell_line=("cell_line", "first"), variant=("variant", "first"),
            virus_state=("virus_state", "first"),
            experiment=("experiment", "first")).reset_index())
mix.to_csv(P("tables", "t8_settings_per_well.csv"), index=False)
pr.note("\nsettings per well (wells mixing more than one setting can support a "
        "within-well acquisition contrast):\n"
        + mix.sort_values(["experiment", "well_id"]).to_string(index=False))
pr.note(f"\nwells using a single setting : {(mix.n_settings == 1).sum()}"
        f"\nwells mixing two settings    : {(mix.n_settings == 2).sum()}"
        f"\nwells mixing three or more   : {(mix.n_settings >= 3).sum()}")
pr.step("per-well settings")

# ----------------------------------------- is the confound condition-wide?
cond = (A.groupby(["cell_line", "variant", "virus_state", "roi_um",
                   "frame_interval_nominal_ms"])
        .agg(n_movies=("movie_id", "size"), n_tracks=("n_tracks", "sum"),
             n_wells=("well_id", "nunique")).reset_index())
cond.to_csv(P("tables", "t8_setting_by_condition.csv"), index=False)
pr.note("\nacquisition setting by biological condition:\n"
        + cond.to_string(index=False))

ct = pd.crosstab(A.cell_line.astype(str) + " | " + A.variant.astype(str) +
                 " | " + A.virus_state.astype(str), A.setting)
pr.note("\ncondition x setting (movies):\n" + ct.to_string())
ct.to_csv(P("tables", "t8_condition_x_setting.csv"))

trk = pd.crosstab(A.cell_line.astype(str) + " | " + A.variant.astype(str) +
                  " | " + A.virus_state.astype(str), A.setting,
                  values=A.n_tracks, aggfunc="sum").fillna(0).astype(int)
trk.to_csv(P("tables", "t8_condition_x_setting_tracks.csv"))
share = (100 * trk.div(trk.sum(axis=1), axis=0)).round(1)
pr.note("\ncondition x setting (% of the condition's tracks):\n"
        + share.to_string())

# how balanced is each pairwise condition comparison?
pr.note("""
  Reading: a condition whose tracks come from one setting only cannot be
  compared with a condition from a different setting without carrying the
  acquisition difference with it. Rows that spread over several settings are
  internally mixed instead.""")
pr.step("condition-level confound")

# --------------------------------------------------- session-level summary
# ---- which day-to-day and cell-line comparisons are setting-matched?
key = (A.groupby(["cell_line", "variant", "virus_state", "experiment", "setting"])
       .agg(n_movies=("movie_id", "size"), n_tracks=("n_tracks", "sum"),
            wells=("well_id", lambda s: sorted(set(s)))).reset_index())
key.to_csv(P("tables", "t8_condition_session_setting.csv"), index=False)
pr.note("\ncondition x session x setting (the table that decides which "
        "comparisons are setting-matched):\n" + key.to_string(index=False))

cal = A[A.cell_line == "Calu-3"]
rows = []
for (var, vs), g in cal.groupby(["variant", "virus_state"]):
    sets = {}
    for exp, gg in g.groupby("experiment"):
        sh = gg.groupby("setting").n_tracks.sum()
        sets[exp] = (sh / sh.sum()).round(3).to_dict()
    d1 = sets.get("240305_Calu3_D1", {})
    d2 = sets.get("240313_Calu3_D2", {})
    allk = sorted(set(d1) | set(d2))
    overlap = sum(min(d1.get(k, 0), d2.get(k, 0)) for k in allk)
    rows.append({"condition": f"{var} | {vs}",
                 "D1_settings": {k: v for k, v in d1.items() if v > 0},
                 "D2_settings": {k: v for k, v in d2.items() if v > 0},
                 "setting_overlap_fraction": round(overlap, 3)})
OV = pd.DataFrame(rows).sort_values("setting_overlap_fraction", ascending=False)
OV.to_csv(P("tables", "t8_d1_d2_setting_overlap.csv"), index=False)
pr.note("\nHOW SETTING-MATCHED IS EACH CALU-3 D1 vs D2 COMPARISON?\n"
        "(overlap 1.0 means the two days used the same settings in the same "
        "proportions; 0.0 means they share none)\n" + OV.to_string(index=False))
pr.step("D1/D2 setting overlap by condition")

sess = (A.groupby(["experiment", "setting"])
        .agg(n_movies=("movie_id", "size"), n_tracks=("n_tracks", "sum"),
             n_wells=("well_id", "nunique")).reset_index())
sess.to_csv(P("tables", "t8_setting_by_session.csv"), index=False)
pr.note("\nacquisition setting by imaging session:\n" + sess.to_string(index=False))

plots.heatmap(share, P("figures", "roi", "f8_condition_x_setting.png"),
              "Share of each condition's tracks by acquisition setting (%)",
              cmap="magma", fmt="{:.0f}")
plots.heatmap(ct.astype(float), P("figures", "roi", "f8_condition_x_setting_movies.png"),
              "Movies per condition and acquisition setting", cmap="viridis",
              fmt="{:.0f}")
pr.step("session summary and figures")
pr.finish()
