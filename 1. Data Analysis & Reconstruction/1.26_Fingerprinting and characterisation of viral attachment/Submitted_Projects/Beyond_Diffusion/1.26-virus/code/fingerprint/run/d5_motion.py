"""Task 5/8 - original motion classification and physical descriptors.

First compares the organisers' own DC-MSS output between the two days
(class_dcmss, the confined-to-immobile reclassification, state occupancies,
segment durations, segment diffusion coefficients, switching), so that any
day difference can be located before our fingerprint is involved at all.

Then compares the primary physical and temporal descriptors we extracted.
No clustering is used in this task.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx import io, plots, stats
from dayfx.config import OUT, P, STATES, WELLS, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task5_motion.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Task 5/8 - motion classification and physical descriptors", 8, LOG)

M = io.movies()
S = io.segments_original()
T = io.tracks_original()
Q = io.trajectory_qc()
Q["retained_b"] = Q.retained.fillna(False).astype(bool)
IG = pd.read_csv(OUT / "tables" / "t3_detection_by_movie.csv")[
    ["movie_id", "intensity_group"]]

pr.note(f"original segments in these four wells: {len(S):,} "
        f"(tracks {S.track_id.nunique():,})")

# ------------------------------------- 1. class_dcmss vs class_final
S["points_weight"] = S.n_points
for col in ("class_dcmss", "class_final"):
    S[col] = S[col].astype(str)

def _prev(df, col, weight=None):
    if weight is None:
        v = df[col].value_counts()
    else:
        v = df.groupby(col)[weight].sum()
    v = v.reindex(STATES + [c for c in sorted(set(df[col])) if c not in STATES]).fillna(0)
    return v / v.sum()

rows = []
for (day, well), g in S.groupby(["day", "well_id"]):
    for col in ("class_dcmss", "class_final"):
        for wname, w in (("segments", None), ("points", "points_weight")):
            p = _prev(g, col, w)
            rows.append({"day": day, "well_id": well, "classification": col,
                         "weighting": wname, **p.to_dict()})
CL = pd.DataFrame(rows)
CL.to_csv(P("tables", "t5_state_prevalence_by_well.csv"), index=False)
pr.note("\nstate prevalence, point-weighted (the fraction of observed time in "
        "each state):\n"
        + CL[CL.weighting == "points"].round(4).to_string(index=False))

# JS distance between the days for each classification
for col in ("class_dcmss", "class_final"):
    sub = CL[(CL.classification == col) & (CL.weighting == "points")]
    cats = [c for c in STATES if c in sub.columns]
    v1 = sub[sub.day == "D1"][cats].mean().to_numpy()
    v2 = sub[sub.day == "D2"][cats].mean().to_numpy()
    pr.note(f"  JS distance between days ({col}, well-equal-weighted): "
            f"{stats.js_distance(v1, v2):.4f}")
pr.step("DC-MSS state prevalence")

# ------------------------------- 2. reclassification confined -> immobile
S["reclassified"] = (S.class_dcmss == "confined") & (S.class_final == "immobile")
S["was_confined"] = S.class_dcmss == "confined"
rc = (S.groupby(["day", "well_id", "movie_id"])
      .agg(n_segments=("reclassified", "size"),
           n_confined_dcmss=("was_confined", "sum"),
           n_reclassified=("reclassified", "sum")).reset_index())
rc["reclass_rate_of_confined"] = rc.n_reclassified / rc.n_confined_dcmss.replace(0, np.nan)
rc["reclass_rate_of_all"] = rc.n_reclassified / rc.n_segments
rc = rc.merge(IG, on="movie_id", how="left")
rc.to_csv(P("tables", "t5_reclassification_by_movie.csv"), index=False)
pr.note("\nconfined-to-immobile reclassification (movie level):\n"
        + rc.groupby(["day", "well_id"])[
            ["reclass_rate_of_confined", "reclass_rate_of_all"]]
        .median().round(4).to_string())
pr.note("\nD1 vs D2: "
        + str({k: round(v, 4) for k, v in
               stats.compare(rc.loc[rc.day == "D1", "reclass_rate_of_confined"],
                             rc.loc[rc.day == "D2", "reclass_rate_of_confined"]).items()
               if k in ("D1_q50", "D2_q50", "ratio_median", "cliffs_delta")}))
pr.note("  The reclassification threshold itself is not exported (Task 1); "
        "only the rate it produced can be compared. A different rate is "
        "therefore consistent with either a different threshold or a "
        "different distribution of segment diffusion coefficients.")
plots.movie_strip(rc, "reclass_rate_of_confined",
                  P("figures", "motion", "f5_reclassification.png"),
                  "Fraction of DC-MSS confined segments relabelled immobile",
                  "reclassification rate", hue="intensity_group")
pr.step("reclassification")

# ----------------------------------------- 3. segment durations and D
S["log_D"] = np.log10(S.D.where(S.D > 0))
seg_rows = []
for st in STATES:
    g = S[S.class_final == st]
    if not len(g):
        continue
    seg_rows.append({"state": st, "metric": "duration_s",
                     **stats.compare(g.loc[g.day == "D1", "duration_s"],
                                     g.loc[g.day == "D2", "duration_s"])})
    seg_rows.append({"state": st, "metric": "D_um2_s",
                     **stats.compare(g.loc[g.day == "D1", "D"],
                                     g.loc[g.day == "D2", "D"])})
    seg_rows.append({"state": st, "metric": "n_points",
                     **stats.compare(g.loc[g.day == "D1", "n_points"],
                                     g.loc[g.day == "D2", "n_points"])})
SEG = pd.DataFrame(seg_rows)
SEG.to_csv(P("tables", "t5_segment_day_comparison.csv"), index=False)
pr.note("\nsegment-level comparison by final state:\n"
        + SEG[["state", "metric", "D1_n", "D1_q50", "D2_n", "D2_q50",
               "ratio_median", "cliffs_delta"]].round(4).to_string(index=False))
for st in STATES:
    g = S[S.class_final == st]
    if len(g) > 50:
        plots.ecdf_by_day(g, "D", P("figures", "motion", f"f5_D_{st}.png"),
                          f"DC-MSS segment D, {st} segments", "D (um2/s)",
                          logx=True)
pr.step("segment durations and D")

# ------------------------------- 4. occupancies, single vs multi-state
TT = T.copy()
TT["qc_passed"] = TT.qc_pass.fillna(False).astype(bool)
TT = TT[TT.qc_passed]
occ_cols = [f"frac_{s}" for s in STATES if f"frac_{s}" in TT.columns]
occ = (TT.groupby(["day", "well_id"])[occ_cols].mean())
pr.note("\nmean trajectory occupancies (QC-passed, equal weight per "
        "trajectory within a well):\n" + occ.round(4).to_string())
occ.to_csv(P("tables", "t5_occupancy_by_well.csv"))

TT["n_states"] = (TT[occ_cols] > 0).sum(axis=1)
TT["multi_state"] = TT.n_states > 1
ms = (TT.groupby(["day", "well_id"])
      .agg(n=("multi_state", "size"), multi_pct=("multi_state", lambda s: 100 * s.mean()),
           switch_rate=("switch_Srate_all", "median"),
           n_segments=("n_segments_all", "median")).reset_index())
pr.note("\nsingle versus multi-state prevalence and switching (original "
        "tables, QC-passed):\n" + ms.round(3).to_string(index=False))
ms.to_csv(P("tables", "t5_multistate_by_well.csv"), index=False)
pr.step("occupancies and multi-state prevalence")

# ---------------------------- 5. per-movie state profile and JS distances
prof = (TT.groupby("movie_id")[occ_cols].mean())
prof = prof.div(prof.sum(axis=1), axis=0)
meta = TT.groupby("movie_id")[["well_id", "day"]].first()
prof = prof.join(meta)
prof.to_csv(P("tables", "t5_state_profile_by_movie.csv"))

pairs = []
ids = list(prof.index)
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        a, b = prof.loc[ids[i]], prof.loc[ids[j]]
        pairs.append({
            "movie_a": ids[i], "movie_b": ids[j],
            "comparison": stats.label_pair(a.day, b.day, a.well_id, b.well_id),
            "js": stats.js_distance(a[occ_cols].to_numpy(float),
                                    b[occ_cols].to_numpy(float))})
PJ = pd.DataFrame(pairs)
PJ.to_csv(P("tables", "t5_movie_js_distances.csv"), index=False)
pr.note("\nJensen-Shannon distance between movie state profiles, by pair type:\n"
        + PJ.groupby("comparison").js.agg(["count", "median", "mean", "std"])
        .round(4).to_string())
pr.note("  This is the key dispersion comparison for the DC-MSS states: if "
        "between-day pairs are no more distant than within-day pairs, the "
        "state composition itself does not carry a day effect.")
pr.step("movie-level state profiles")

# -------------------------------- 6. our extracted primary descriptors
X, META, QCF, SUP = io.features()
D = X.join(META[["movie_id", "well_id", "day", "frame_interval_ms",
                 "acq_window", "is_multistate", "n_transitions"]])
D = D.join(QCF[["msd_logfit_r2", "n_fit_lags", "n_lag1_pairs",
                "interpolated_msd_100ms_um2"]])
D.to_parquet(P("tables", "t5_features_four_wells.parquet"))
pr.note(f"\nextracted primary descriptors available for {len(D):,} retained "
        f"trajectories in these four wells")

num = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
       "asymmetry_wagner", "displacement_autocorr_normalized",
       "trajectory_complexity_index", "time_frac_immobile", "time_frac_confined",
       "time_frac_free", "time_frac_directed", "occupancy_entropy",
       "global_D_dcmss_gap_aware_time_weighted_mean", "global_mss_slope_median",
       "switching_rate_per_s", "longest_run_fraction",
       "half_mobility_change_normalized", "msd_logfit_r2"]
num = [c for c in num if c in D.columns]
rows = []
for c in num:
    rows.append({"descriptor": c, **stats.compare(D.loc[D.day == "D1", c],
                                                  D.loc[D.day == "D2", c])})
FD = pd.DataFrame(rows)
FD.to_csv(P("tables", "t5_descriptor_day_comparison.csv"), index=False)
pr.note("\nprimary descriptors, D1 vs D2 (trajectory level, all four wells):\n"
        + FD[["descriptor", "D1_n", "D1_q50", "D2_n", "D2_q50",
              "ratio_median", "cliffs_delta"]].round(4).to_string(index=False))
pr.step("primary descriptors")

# --------------------------- 7. movie-level spread for the same descriptors
mov = D.groupby("movie_id")[num].median()
mov = mov.join(D.groupby("movie_id")[["well_id", "day"]].first())
mov.reset_index().to_csv(P("tables", "t5_descriptors_by_movie.csv"), index=False)
wb = []
for c in num:
    wb.append({"descriptor": c, **stats.within_between(mov[c], mov.index,
                                                       mov.well_id, mov.day)})
WB = pd.DataFrame(wb)
WB.to_csv(P("tables", "t5_descriptor_within_between.csv"), index=False)
pr.note("\nmovie-level: within-well pooled SD versus between-day difference "
        "(> 1 means the day difference exceeds the movie-to-movie spread):\n"
        + WB[["descriptor", "within_well_pooled_sd", "between_day_difference",
              "between_over_within"]].round(4).to_string(index=False))
big = WB[WB.between_over_within > 1].sort_values("between_over_within",
                                                 ascending=False)
pr.note("\ndescriptors whose between-day difference exceeds the within-well "
        f"movie spread: {list(big.descriptor)}")
pr.step("descriptor dispersion")

# -------------------------------------------------------------- 8. figures
for c in ["D_effective_100ms", "radius_gyration_um", "alpha_nonnegative",
          "displacement_autocorr_normalized", "msd_logfit_r2",
          "occupancy_entropy", "switching_rate_per_s"]:
    if c in D.columns:
        plots.ecdf_by_day(D, c, P("figures", "motion", f"f5_ecdf_{c}.png"),
                          f"{c} (retained trajectories)", c,
                          logx=c in ("D_effective_100ms", "radius_gyration_um"))
        plots.movie_strip(mov.reset_index().merge(IG, on="movie_id", how="left"),
                          c, P("figures", "motion", f"f5_movie_{c}.png"),
                          f"{c}: movie medians", c, hue="intensity_group")
P5 = prof[occ_cols]
plots.stacked_states(P5.loc[sorted(P5.index)],
                     P("figures", "motion", "f5_state_composition_by_movie.png"),
                     "Mean DC-MSS occupancy per movie (QC-passed trajectories)")
pr.step("figures")
pr.finish()
