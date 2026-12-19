"""Task 3/8 - particle appearance, detection quality and intensity groups.

Covers the per-movie appearance comparison and the follow-up question of
whether some movies on BOTH days are substantially dimmer, and if so whether
that is an additive background offset, a weaker particle signal, or genuinely
poorer image quality.

The intensity groups are defined only from the detection features, pooled over
both days, before any clustering or repeatability result is consulted.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from dayfx import io, plots, stats
from dayfx.config import OUT, P, SEED, WELLS, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task3_detection.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Task 3/8 - detection quality and intensity groups", 7, LOG)

M = io.movies()
Q = io.trajectory_qc()
Q["retained_b"] = Q.retained.fillna(False).astype(bool)

INT_COLS = ["quality", "radius", "mean_intensity_ch1", "median_intensity_ch1",
            "min_intensity_ch1", "max_intensity_ch1", "total_intensity_ch1",
            "std_intensity_ch1", "contrast_ch1", "snr_ch1"]

# ------------------------------------------------ 1. per-movie and per-track
mrows, trows = [], []
for mid, wid, day in M[["movie_id", "well_id", "day"]].itertuples(index=False):
    S = io.spots_original(mid, wid)
    avail = {f"avail_{c}": float(S[c].notna().mean()) for c in INT_COLS if c in S}
    r = {"movie_id": mid, "well_id": wid, "day": day, "n_spots": len(S), **avail}
    for c in INT_COLS:
        if c in S and S[c].notna().any():
            v = pd.to_numeric(S[c], errors="coerce")
            r[f"{c}_med"] = float(v.median())
            r[f"{c}_p05"] = float(v.quantile(.05))
            r[f"{c}_p95"] = float(v.quantile(.95))
            r[f"{c}_iqr"] = float(v.quantile(.75) - v.quantile(.25))
    # background and signal decomposition:
    #   background proxy  = the dim end of the per-spot minimum intensity
    #   signal amplitude  = per-spot (max - min), independent of an additive offset
    if {"min_intensity_ch1", "max_intensity_ch1"} <= set(S.columns):
        amp = pd.to_numeric(S.max_intensity_ch1, errors="coerce") - \
              pd.to_numeric(S.min_intensity_ch1, errors="coerce")
        r["background_proxy"] = float(pd.to_numeric(S.min_intensity_ch1,
                                                    errors="coerce").median())
        r["signal_amplitude_med"] = float(amp.median())
        r["amp_over_background"] = r["signal_amplitude_med"] / r["background_proxy"] \
            if r["background_proxy"] else np.nan
    # intensity evolution within an observation
    if "mean_intensity_ch1" in S:
        g = S.groupby("track_id")
        first = g.mean_intensity_ch1.first()
        last = g.mean_intensity_ch1.last()
        n = g.size()
        ok = n >= 10
        r["intensity_end_over_start_med"] = float((last[ok] / first[ok]).median()) \
            if ok.any() else np.nan
        # drift across the movie, not within tracks
        fb = S.assign(_b=pd.cut(S.frame, 10, labels=False)).groupby("_b")
        prof = fb.mean_intensity_ch1.median()
        r["movie_intensity_drift"] = float(prof.iloc[-1] / prof.iloc[0]) \
            if len(prof) > 1 and prof.iloc[0] else np.nan
        tr = g.agg(n_spots_spot=("frame", "size"),
                   mean_intensity=("mean_intensity_ch1", "mean"),
                   median_intensity=("median_intensity_ch1", "median"),
                   total_intensity=("total_intensity_ch1", "mean"),
                   snr=("snr_ch1", "mean"), contrast=("contrast_ch1", "mean"),
                   quality=("quality", "mean"))
        tr["movie_id"] = mid
        tr["well_id"] = wid
        tr["day"] = day
        trows.append(tr)
    mrows.append(r)

MOV = pd.DataFrame(mrows)
TRK = pd.concat(trows) if trows else pd.DataFrame()
TRK.index.name = "track_id"
MOV.to_csv(P("tables", "t3_detection_by_movie.csv"), index=False)
TRK.to_parquet(P("tables", "t3_detection_by_track.parquet"))

av = [c for c in MOV.columns if c.startswith("avail_")]
pr.note("feature availability (fraction of spots with a value, min over movies):\n"
        + MOV[av].min().round(4).to_string())
pr.note(f"\nmovies: {len(MOV)}, trajectories with detection features: {len(TRK):,}")
pr.step("per-movie and per-track detection features")

# ------------------------------------------------- 2. day-level comparison
rows = []
for c in [c for c in MOV.columns if c.endswith(("_med", "_p05", "_p95", "_iqr"))
          or c in ("background_proxy", "amp_over_background",
                   "movie_intensity_drift", "intensity_end_over_start_med")]:
    a = MOV.loc[MOV.day == "D1", c]
    b = MOV.loc[MOV.day == "D2", c]
    rows.append({"metric": c, **stats.compare(a, b)})
DAYC = pd.DataFrame(rows)
DAYC.to_csv(P("tables", "t3_day_comparison.csv"), index=False)
key = ["quality_med", "mean_intensity_ch1_med", "median_intensity_ch1_med",
       "total_intensity_ch1_med", "snr_ch1_med", "contrast_ch1_med",
       "background_proxy", "signal_amplitude_med", "amp_over_background"]
pr.note("\nmovie-level detection features, D1 vs D2 (each movie counts once):\n"
        + DAYC[DAYC.metric.isin(key)][
            ["metric", "D1_n", "D1_q50", "D2_n", "D2_q50", "ratio_median",
             "cliffs_delta"]].round(3).to_string(index=False))
pr.step("day-level comparison")

# ------------------------------------------------ 3. intensity grouping
# Defined ONLY from movie-level detection features, pooled over both days.
feat = "median_intensity_ch1_med"
# Movies whose intensity features are only partly exported cannot be grouped
# on intensity at all. This is checked against the organisers' qc_intensity
# flag, because a disagreement there is itself a finding.
MOV["intensity_availability"] = MOV.get("avail_snr_ch1", np.nan)
MOV = MOV.merge(M[["movie_id", "qc_intensity"]], on="movie_id", how="left")
bad = MOV.intensity_availability < 0.99
if bad.any():
    pr.note("\nMOVIES WITH INCOMPLETE INTENSITY FEATURES:\n"
            + MOV.loc[bad, ["movie_id", "well_id", "intensity_availability",
                            "qc_intensity"]].round(4).to_string(index=False))
    mism = MOV.loc[bad & (MOV.qc_intensity == "ok"), "movie_id"].tolist()
    if mism:
        pr.note(f"  DISCREPANCY: {len(mism)} movie(s) carry qc_intensity == "
                f"'ok' in the organisers' metadata but export intensity "
                f"features for only part of their spots: {mism}. "
                "They are excluded from the intensity grouping and reported "
                "separately; nothing is deleted from any dataset.")
GOOD = MOV.loc[~bad].copy()
v = np.log(GOOD[feat].to_numpy(float)).reshape(-1, 1)
km = KMeans(n_clusters=2, n_init=25, random_state=SEED).fit(v)
order = np.argsort(km.cluster_centers_.ravel())      # 0 = dim, 1 = bright
remap = {int(order[0]): "low_intensity", int(order[1]): "normal_intensity"}
MOV["intensity_group"] = "incomplete_features"
MOV.loc[~bad, "intensity_group"] = [remap[int(l)] for l in km.labels_]
lo = MOV.loc[MOV.intensity_group == "low_intensity", feat]
hi = MOV.loc[MOV.intensity_group == "normal_intensity", feat]
thresh = float((lo.max() + hi.min()) / 2)
gap = float(hi.min() - lo.max())
pr.note(f"\nintensity grouping on log({feat}), 2-means over all {len(MOV)} movies:"
        f"\n  low_intensity    : n={len(lo)}, range {lo.min():.1f}-{lo.max():.1f}"
        f"\n  normal_intensity : n={len(hi)}, range {hi.min():.1f}-{hi.max():.1f}"
        f"\n  separating value : {thresh:.1f} (gap {gap:.1f} intensity units)"
        f"\n  excluded from grouping (incomplete features): "
        f"{int(bad.sum())} movie(s)")
grp = (MOV.groupby(["well_id", "intensity_group"]).size().rename("n_movies")
       .reset_index().pivot(index="well_id", columns="intensity_group",
                            values="n_movies").fillna(0).astype(int).reindex(WELLS))
pr.note("\nlow-intensity movies occur on BOTH days:\n" + grp.to_string())
MOV.to_csv(P("tables", "t3_detection_by_movie.csv"), index=False)
pr.note("\nlow-intensity movies:\n"
        + MOV.loc[MOV.intensity_group == "low_intensity",
                  ["movie_id", "well_id", feat, "background_proxy",
                   "signal_amplitude_med", "snr_ch1_med", "contrast_ch1_med",
                   "quality_med"]].round(2).to_string(index=False))
pr.step("intensity grouping")

# ------------------------- 4. offset, weaker signal or poorer image quality?
rows = []
for c in ["median_intensity_ch1_med", "mean_intensity_ch1_med",
          "background_proxy", "signal_amplitude_med", "amp_over_background",
          "max_intensity_ch1_med", "std_intensity_ch1_med",
          "snr_ch1_med", "contrast_ch1_med", "quality_med",
          "total_intensity_ch1_med", "movie_intensity_drift"]:
    if c not in MOV:
        continue
    rows.append({"metric": c,
                 **stats.compare(MOV.loc[MOV.intensity_group == "normal_intensity", c],
                                 MOV.loc[MOV.intensity_group == "low_intensity", c],
                                 "normal", "low")})
GC = pd.DataFrame(rows)
GC.to_csv(P("tables", "t3_intensity_group_features.csv"), index=False)
pr.note("\nlow-intensity versus normal-intensity movies:\n"
        + GC[["metric", "normal_q50", "low_q50", "ratio_median",
              "cliffs_delta"]].round(3).to_string(index=False))
pr.note("\n  interpretation rule used: a pure additive background offset "
        "shifts background_proxy and the absolute intensities but leaves "
        "signal_amplitude and contrast nearly unchanged; a weaker particle "
        "signal lowers amplitude and SNR with little change in background; "
        "genuinely poorer image quality lowers SNR, contrast AND detection "
        "quality together.")
pr.step("decomposition of the intensity difference")

# ------------------- 5. do low-intensity movies differ in tracking outcome?
MQ = (Q.reset_index().groupby("movie_id")
      .agg(n_qc=("qc_pass", "sum"), n_tracks=("qc_pass", "size"),
           retained_pct=("retained_b", lambda s: 100 * s.mean()),
           gap_fraction=("gap_fraction", "median"),
           duration_s=("duration_s", "median"),
           n_spots_obs=("n_spots_obs", "median"),
           n_gap_events=("n_gap_events", "median"),
           frac_immobile=("frac_immobile", "mean"),
           frac_confined=("frac_confined", "mean"),
           frac_free=("frac_free", "mean"),
           frac_directed=("frac_directed", "mean")).reset_index())
# state fractions are averaged, not median-aggregated: most trajectories are
# single-state, so a median over trajectories is degenerate at 0 or 1
MM = MOV.merge(MQ, on="movie_id", how="left")
MM.to_csv(P("tables", "t3_movie_quality_and_tracking.csv"), index=False)
rows = []
for c in ["retained_pct", "gap_fraction", "duration_s", "n_spots_obs",
          "n_gap_events", "frac_immobile", "frac_confined", "frac_free",
          "frac_directed", "n_tracks"]:
    rows.append({"metric": c,
                 **stats.compare(MM.loc[MM.intensity_group == "normal_intensity", c],
                                 MM.loc[MM.intensity_group == "low_intensity", c],
                                 "normal", "low")})
TG = pd.DataFrame(rows)
TG.to_csv(P("tables", "t3_intensity_group_tracking.csv"), index=False)
pr.note("\ntracking and DC-MSS outcome by intensity group (movie level):\n"
        + TG[["metric", "normal_n", "normal_q50", "low_n", "low_q50",
              "ratio_median", "cliffs_delta"]].round(3).to_string(index=False))

# contribution of low-intensity movies to each day's population
contrib = (MM.groupby(["day", "intensity_group"])
           .agg(n_movies=("movie_id", "size"), n_original=("n_tracks", "sum"))
           .reset_index())
tot = contrib.groupby("day").n_original.sum()
contrib["pct_of_day_trajectories"] = 100 * contrib.n_original / contrib.day.map(tot)
pr.note("\ncontribution of each intensity group to the day's trajectories:\n"
        + contrib.round(2).to_string(index=False))
contrib.to_csv(P("tables", "t3_intensity_group_contribution.csv"), index=False)
pr.step("tracking outcome by intensity group")

# -------------------- 6. do low-intensity movies behave alike on both days?
rows = []
for c in ["frac_immobile", "frac_confined", "frac_free", "frac_directed",
          "duration_s", "gap_fraction", "snr_ch1_med", "contrast_ch1_med",
          "median_intensity_ch1_med"]:
    for grp_name in ("low_intensity", "normal_intensity"):
        sub = MM[MM.intensity_group == grp_name]
        rows.append({"intensity_group": grp_name, "metric": c,
                     **stats.compare(sub.loc[sub.day == "D1", c],
                                     sub.loc[sub.day == "D2", c])})
CROSS = pd.DataFrame(rows)
CROSS.to_csv(P("tables", "t3_intensity_group_by_day.csv"), index=False)
pr.note("\nD1 vs D2 WITHIN each intensity group (movie level):\n"
        + CROSS[["intensity_group", "metric", "D1_n", "D1_q50", "D2_n",
                 "D2_q50", "ratio_median", "cliffs_delta"]]
        .round(3).to_string(index=False))
pr.step("intensity group x day")

# ----------------------------------------------------------- 7. figures
IG_COLORS = {"low_intensity": "#b5495b", "normal_intensity": "#3a7d44"}
for c, ttl in [("median_intensity_ch1_med", "Median spot intensity per movie"),
               ("background_proxy", "Background proxy (median of per-spot minimum)"),
               ("signal_amplitude_med", "Signal amplitude (per-spot max - min)"),
               ("snr_ch1_med", "Median SNR per movie"),
               ("contrast_ch1_med", "Median contrast per movie"),
               ("quality_med", "Median detection quality per movie")]:
    if c in MOV:
        plots.movie_strip(MOV, c, P("figures", "detection", f"f3_{c}.png"),
                          ttl, c, hue="intensity_group")
plots.scatter_movies(MOV, "background_proxy", "signal_amplitude_med",
                     P("figures", "detection", "f3_offset_vs_signal.png"),
                     "Background offset versus signal amplitude per movie",
                     "background proxy (a.u.)", "signal amplitude (a.u.)",
                     annotate=True)
plots.scatter_movies(MOV, "snr_ch1_med", "contrast_ch1_med",
                     P("figures", "detection", "f3_snr_vs_contrast.png"),
                     "SNR versus contrast per movie", "median SNR",
                     "median contrast", annotate=True)
if len(TRK):
    TRK2 = TRK.merge(MOV[["movie_id", "intensity_group"]], on="movie_id")
    plots.ecdf_by_group(TRK2, "median_intensity", "intensity_group",
                        P("figures", "detection", "f3_track_intensity_ecdf.png"),
                        "Per-trajectory median intensity by movie group",
                        "median intensity (a.u.)", colors=IG_COLORS)
    plots.ecdf_by_day(TRK2, "snr", P("figures", "detection", "f3_track_snr_day.png"),
                      "Per-trajectory mean SNR by day", "SNR")
    plots.ecdf_by_group(TRK2, "snr", "well_id",
                        P("figures", "detection", "f3_track_snr_well.png"),
                        "Per-trajectory mean SNR by well", "SNR")
pr.step("figures")
pr.finish()
