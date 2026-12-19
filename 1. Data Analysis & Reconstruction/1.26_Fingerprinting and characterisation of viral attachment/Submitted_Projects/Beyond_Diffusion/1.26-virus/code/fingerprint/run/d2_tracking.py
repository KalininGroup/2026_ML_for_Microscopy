"""Task 2/8 - tracking, gaps, observation history and cleaning retention.

Compares the original, QC-passed and retained trajectory populations movie by
movie, and asks whether the trajectory-count difference between the two days
is a particle-density difference, a track-fragmentation difference, or an
imaged-area difference.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx import io, plots, stats
from dayfx.config import OUT, P, PRIMARY_PAIR, WELLS, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task2_tracking.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Task 2/8 - tracking, gaps and observation history", 7, LOG)

M = io.movies()
Q = io.trajectory_qc().reset_index()
FOV = pd.read_csv(OUT / "tables" / "t1_field_of_view.csv")
ROI = FOV.set_index("movie_id")[["roi_um", "roi_area_um2"]]

Q["qc_passed"] = Q.qc_pass.fillna(False).astype(bool)
Q["retained_b"] = Q.retained.fillna(False).astype(bool)

# ------------------------------------------------- 1. population sizes
pop = (Q.groupby(["well_id", "day", "movie_id"])
       .agg(n_original=("track_id", "size"),
            n_qc=("qc_passed", "sum"),
            n_retained=("retained_b", "sum")).reset_index())
pop = pop.join(ROI, on="movie_id")
pop["retained_pct_original"] = 100 * pop.n_retained / pop.n_original
pop["tracks_per_1000um2"] = 1000 * pop.n_original / pop.roi_area_um2
pop["retained_per_1000um2"] = 1000 * pop.n_retained / pop.roi_area_um2
pop = pop.merge(M[["movie_id", "acq_window", "frame_interval_ms"]], on="movie_id")
pop.to_csv(P("tables", "t2_population_by_movie.csv"), index=False)

byw = (pop.groupby(["day", "well_id"])
       .agg(n_movies=("movie_id", "size"), n_original=("n_original", "sum"),
            n_qc=("n_qc", "sum"), n_retained=("n_retained", "sum"),
            imaged_area_um2=("roi_area_um2", "sum")).reset_index())
byw["retained_pct"] = 100 * byw.n_retained / byw.n_original
byw["original_per_1000um2"] = 1000 * byw.n_original / byw.imaged_area_um2
byw["retained_per_1000um2"] = 1000 * byw.n_retained / byw.imaged_area_um2
pr.note("trajectory populations per well (summed over movies):\n"
        + byw.round(3).to_string(index=False))
byw.to_csv(P("tables", "t2_population_by_well.csv"), index=False)
pr.note("\n  The raw track counts are NOT area-normalised; the two days used "
        "different camera ROIs (Task 1), so the per-area columns are the "
        "comparable ones.")
pr.step("population sizes")

# ----------------------------------- 2. simultaneous detections per frame
rows = []
for mid, wid in M[["movie_id", "well_id"]].itertuples(index=False):
    S = io.spots_original(mid, wid)
    per_frame = S.groupby("frame").size()
    area = float(ROI.loc[mid, "roi_area_um2"])
    rows.append({
        "movie_id": mid, "well_id": wid,
        "n_frames_with_detection": int(per_frame.size),
        "spots_per_frame_mean": float(per_frame.mean()),
        "spots_per_frame_median": float(per_frame.median()),
        "spots_per_frame_p95": float(per_frame.quantile(.95)),
        "spots_per_frame_max": int(per_frame.max()),
        "density_per_1000um2_mean": 1000 * float(per_frame.mean()) / area,
        "density_per_1000um2_median": 1000 * float(per_frame.median()) / area,
        "spots_per_track_mean": float(len(S) / S.track_id.nunique()),
        "spots_per_track_median": float(S.groupby("track_id").size().median()),
        "n_spots": int(len(S)), "n_tracks": int(S.track_id.nunique()),
    })
DEN = pd.DataFrame(rows).merge(
    M[["movie_id", "day", "acq_window", "frame_interval_ms"]], on="movie_id")
DEN.to_csv(P("tables", "t2_detection_density.csv"), index=False)
pr.note("\nsimultaneously detected particles per frame (movie medians, "
        "equal weight per movie):\n"
        + DEN.groupby(["day", "well_id"])[
            ["spots_per_frame_median", "density_per_1000um2_median",
             "spots_per_track_median"]].median().round(2).to_string())
pr.step("detection density per frame")

# ------------------------------------------- 3. gaps and observation history
gcols = ["n_spots_obs", "duration_s", "gap_fraction", "n_gap_events",
         "max_consec_missing", "longest_run_frames", "longest_run_s",
         "median_local_gap_density", "p90_local_gap_density",
         "max_local_gap_density", "first_frame_obs", "last_frame_obs"]
present = [c for c in gcols if c in Q.columns]
GQ = Q[Q.qc_passed].copy()

per_movie = GQ.groupby(["day", "well_id", "movie_id"])[present].median().reset_index()
per_movie.to_csv(P("tables", "t2_gap_metrics_by_movie.csv"), index=False)

tab = []
for c in present:
    a = GQ.loc[GQ.day == "D1", c]
    b = GQ.loc[GQ.day == "D2", c]
    tab.append({"metric": c, "unit": "trajectory", **stats.compare(a, b)})
GT = pd.DataFrame(tab)
GT.to_csv(P("tables", "t2_gap_metrics_day_comparison.csv"), index=False)
pr.note("\nobservation-history metrics, all QC-passed trajectories of the four "
        "wells (trajectory-level distributions; trajectories are NOT "
        "independent replicates, movie-level summaries follow):\n"
        + GT[["metric", "D1_n", "D1_q50", "D2_n", "D2_q50", "ratio_median",
              "cliffs_delta"]].round(3).to_string(index=False))

wb = []
for c in present:
    wb.append({"metric": c,
               **stats.within_between(per_movie[c], per_movie.movie_id,
                                      per_movie.well_id, per_movie.day)})
WB = pd.DataFrame(wb)
WB.to_csv(P("tables", "t2_within_vs_between_day.csv"), index=False)
pr.note("\nmovie-level spread: within-well pooled SD versus the between-day "
        "difference of well-equal-weighted means:\n"
        + WB[["metric", "within_well_pooled_sd", "between_day_difference",
              "between_over_within"]].round(4).to_string(index=False))
pr.step("gaps and observation history")

# ----------------------------------------------- 4. fragmentation vs density
# If particles were simply more concentrated, tracks per frame-detection would
# stay constant. If tracking fragmented more, tracks per detection would rise.
DEN["tracks_per_1000_detections"] = 1000 * DEN.n_tracks / DEN.n_spots
frag = DEN.groupby(["day", "well_id"])[
    ["spots_per_track_median", "tracks_per_1000_detections",
     "density_per_1000um2_median"]].median().round(3)
pr.note("\nfragmentation versus concentration:\n" + frag.to_string())
pr.note("\n  spots_per_track_median falling while density stays similar would "
        "indicate fragmentation; density changing with similar track length "
        "would indicate a concentration difference.")
plots.scatter_movies(DEN, "density_per_1000um2_median", "spots_per_track_median",
                     P("figures", "tracking", "f2_density_vs_tracklength.png"),
                     "Particle density versus track length, per movie",
                     "simultaneous detections per 1000 um2 (median frame)",
                     "detected positions per track (median)", annotate=True)
pr.step("fragmentation versus concentration")

# --------------------------------------------------- 5. exclusion reasons
crit = [c for c in Q.columns if c.startswith("pass_") and c != "pass_qc"]
ex_rows = []
for (day, well), g in Q.groupby(["day", "well_id"]):
    gq = g[g.qc_passed]
    row = {"day": day, "well_id": well, "n_qc_passed": len(gq),
           "n_retained": int(gq.retained_b.sum()),
           "retained_pct": 100 * gq.retained_b.mean() if len(gq) else np.nan,
           "qc_failed": int((~g.qc_passed).sum())}
    for c in crit:
        if c in gq.columns:
            row[f"fail_{c}"] = float(100 * (~gq[c].fillna(True).astype(bool)).mean())
    ex_rows.append(row)
EX = pd.DataFrame(ex_rows)
EX.to_csv(P("tables", "t2_exclusion_by_well.csv"), index=False)
pr.note("\npercentage of QC-passed trajectories failing each cleaning "
        "criterion (criteria overlap, so they do not sum):\n"
        + EX.round(2).to_string(index=False))

if "primary_exclusion_criterion" in Q.columns:
    prim = (Q[Q.qc_passed & ~Q.retained_b]
            .groupby(["well_id", "primary_exclusion_criterion"]).size()
            .rename("n").reset_index()
            .pivot(index="well_id", columns="primary_exclusion_criterion",
                   values="n").fillna(0).astype(int).reindex(WELLS))
    prim_pct = (100 * prim.div(prim.sum(axis=1), axis=0)).round(1)
    pr.note("\nprimary exclusion reason among excluded trajectories (%):\n"
            + prim_pct.to_string())
    prim.to_csv(P("tables", "t2_primary_exclusion_counts.csv"))
    plots.stacked_states(prim_pct / 100,
                         P("figures", "tracking", "f2_exclusion_reasons.png"),
                         "Primary exclusion reason per well (share of excluded)")
pr.step("exclusion reasons")

# --------------------------------------------------------- 6. start frames
GQ["start_frac"] = GQ.first_frame_obs / GQ.last_frame_obs.max()
plots.ecdf_by_day(GQ, "first_frame_obs",
                  P("figures", "tracking", "f2_start_frame_ecdf.png"),
                  "First detected frame per trajectory (QC-passed)",
                  "first frame")
land = (Q[Q.qc_passed].groupby(["day", "well_id"])
        .in_land_analysis.mean().mul(100).round(2))
pr.note("\nlanding fraction (in_land_analysis, % of QC-passed):\n"
        + land.to_string())
pr.step("start frames and landing")

# ---------------------------------------------------------- 7. key figures
for col, ttl, logy in [
        ("n_original", "Original trajectories per movie", False),
        ("tracks_per_1000um2", "Original trajectories per 1000 um2", False),
        ("retained_pct_original", "Cleaning retention per movie (%)", False)]:
    plots.movie_strip(pop, col, P("figures", "tracking", f"f2_{col}.png"),
                      ttl, col, logy=logy, hue="acq_window")
plots.movie_strip(DEN, "density_per_1000um2_median",
                  P("figures", "tracking", "f2_density.png"),
                  "Simultaneous detections per 1000 um2 (median frame)",
                  "particles / 1000 um2", hue="acq_window")
plots.movie_strip(DEN, "spots_per_track_median",
                  P("figures", "tracking", "f2_spots_per_track.png"),
                  "Detected positions per track (movie median)",
                  "positions per track", hue="acq_window")
for c in ["gap_fraction", "duration_s", "n_spots_obs", "n_gap_events"]:
    if c in GQ.columns:
        plots.ecdf_by_day(GQ, c, P("figures", "tracking", f"f2_ecdf_{c}.png"),
                          f"{c} per trajectory (QC-passed)", c)

a, b = PRIMARY_PAIR
sub = pop[pop.well_id.isin([a, b])]
pr.note(f"\nprimary pair {a} vs {b}, per-movie medians:\n"
        + sub.groupby("well_id")[
            ["n_original", "n_retained", "tracks_per_1000um2",
             "retained_per_1000um2", "retained_pct_original"]]
        .median().round(2).to_string())
pr.step("figures")
pr.finish()
