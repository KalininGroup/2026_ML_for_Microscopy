"""Task 7/9 - within-D1 contrast between the two acquisition settings.

Calu3_D1_W1 and Calu3_D1_W2 each contain movies recorded at BOTH acquisition
settings on the same day, in the same well, with the same cell preparation and
the same virus. Comparing the settings inside one well therefore isolates the
acquisition effect from the day effect.

The two settings are perfectly coupled and are treated as ONE factor
throughout:

  setting L : ROI 196.47 um per side, 33.10 ms frame interval, 1809 frames
  setting S : ROI 141.70 um per side, 23.89 ms frame interval, 2508 frames

No claim is made anywhere that the ROI or the frame interval acts separately.

Nothing is refitted, nothing is excluded from any dataset, and no batch
correction is applied.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx import io, plots, stats
from dayfx.config import INSPECT_MODELS, OUT, P, STATES, WELLS, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task7_roi_contrast.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Task 7/9 - within-D1 acquisition-setting contrast", 10, LOG)

M = io.movies()
FOV = pd.read_csv(OUT / "tables" / "t1_field_of_view.csv")
IG = pd.read_csv(OUT / "tables" / "t3_detection_by_movie.csv")
Q = io.trajectory_qc()
Q["retained_b"] = Q.retained.fillna(False).astype(bool)
T = io.tracks_original()

M = M.merge(FOV[["movie_id", "roi_um", "roi_area_um2"]], on="movie_id")
M["setting"] = np.where(M.roi_um > 150, "L_196um_33ms", "S_142um_24ms")
M = M.merge(IG[["movie_id", "intensity_group", "median_intensity_ch1_med",
                "background_proxy", "signal_amplitude_med", "snr_ch1_med",
                "contrast_ch1_med", "quality_med"]], on="movie_id", how="left")
SET_COLORS = {"L_196um_33ms": "#8a4fb0", "S_142um_24ms": "#2f9e8f"}

D1W = ["Calu3_D1_W1", "Calu3_D1_W2"]

# =====================================================================
# 1. the design of the within-D1 contrast, and what it is confounded with
# =====================================================================
des = (M[M.well_id.isin(D1W)]
       .sort_values(["well_id", "setting", "movie_number"])
       [["well_id", "setting", "acq_window", "movie_number", "movie_id",
         "frame_interval_ms", "last_frame_with_track", "n_tracks",
         "intensity_group", "median_intensity_ch1_med"]])
des.to_csv(P("tables", "t7_within_d1_design.csv"), index=False)
pr.note("movies available for the within-D1 contrast:\n" + des.to_string(index=False))

grp = (M[M.well_id.isin(D1W)].groupby(["well_id", "setting"])
       .agg(n_movies=("movie_id", "size"),
            windows=("acq_window", lambda s: sorted(set(s))),
            movie_numbers=("movie_number", lambda s: sorted(s)),
            n_tracks=("n_tracks", "sum"),
            n_low_intensity=("intensity_group",
                             lambda s: int((s == "low_intensity").sum())))
       .reset_index())
pr.note("\ngroup composition:\n" + grp.to_string(index=False))
grp.to_csv(P("tables", "t7_within_d1_groups.csv"), index=False)

pr.note("\nWHAT THE WITHIN-D1 CONTRAST IS ITSELF CONFOUNDED WITH")
for well in D1W:
    g = M[M.well_id == well]
    w_tab = pd.crosstab(g.setting, g.acq_window)
    o_tab = g.groupby("setting").movie_number.agg(["min", "max", "count"])
    i_tab = pd.crosstab(g.setting, g.intensity_group)
    pr.note(f"\n  {well}")
    pr.note("    acquisition window x setting:\n"
            + "      " + w_tab.to_string().replace("\n", "\n      "))
    pr.note("    imaging order (movie number) per setting:\n"
            + "      " + o_tab.to_string().replace("\n", "\n      "))
    pr.note("    background subtraction x setting:\n"
            + "      " + i_tab.to_string().replace("\n", "\n      "))

pr.note("""
  Reading of the design:
    Calu3_D1_W2 - every movie is t0, so the acquisition WINDOW is controlled.
      The setting is, however, perfectly aligned with imaging ORDER:
      m01-m05 at setting L, m06-m10 at setting S. Anything that drifts
      monotonically during a session (cell state, photobleaching, settling of
      particles onto the surface, operator refocusing) is confounded with the
      setting in this well.
    Calu3_D1_W1 - the setting is perfectly aligned with the acquisition
      WINDOW: all six t0 movies at setting L, all four 30min movies at
      setting S. Here the contrast cannot be separated from t0 versus 30min.
  The two wells are confounded in DIFFERENT ways, so agreement between them
  is the useful evidence: an effect that appears in both is unlikely to be
  explained by order in one well and by window in the other.""")
pr.step("design and its confounds")

# =====================================================================
# 2. does the acquisition setting affect tracking?
# =====================================================================
DEN = pd.read_csv(OUT / "tables" / "t2_detection_density.csv")
POP = pd.read_csv(OUT / "tables" / "t2_population_by_movie.csv")
SPA = pd.read_csv(OUT / "tables" / "t4_spatial_by_movie.csv")

MV = (M[["movie_id", "well_id", "day", "setting", "acq_window", "movie_number",
         "roi_um", "roi_area_um2", "intensity_group", "median_intensity_ch1_med",
         "background_proxy", "signal_amplitude_med", "snr_ch1_med",
         "contrast_ch1_med", "quality_med"]]
      .merge(DEN[["movie_id", "spots_per_frame_median", "density_per_1000um2_median",
                  "spots_per_track_median", "n_tracks", "n_spots"]], on="movie_id")
      .merge(POP[["movie_id", "n_original", "n_retained", "retained_pct_original"]],
             on="movie_id")
      .merge(SPA[["movie_id", "nn_dist_median_um", "morisita", "step_median_um",
                  "edge_dist_relative", "frac_within_5um_of_edge"]], on="movie_id"))
MV["tracks_per_1000_detections"] = 1000 * MV.n_tracks / MV.n_spots

# movie-level medians of trajectory quantities
tq = (Q.reset_index().groupby("movie_id")
      .agg(duration_s=("duration_s", "median"),
           n_spots_obs=("n_spots_obs", "median"),
           gap_fraction=("gap_fraction", "median"),
           n_gap_events=("n_gap_events", "median"),
           max_consec_missing=("max_consec_missing", "median"),
           median_local_gap_density=("median_local_gap_density", "median"),
           first_frame_obs=("first_frame_obs", "median"),
           last_frame_obs=("last_frame_obs", "median"),
           fail_global_gap=("pass_global_gap",
                            lambda s: 100 * (~s.fillna(True).astype(bool)).mean()),
           fail_local_gap=("pass_local_gap",
                           lambda s: 100 * (~s.fillna(True).astype(bool)).mean()),
           fail_unclassified=("pass_unclassified",
                              lambda s: 100 * (~s.fillna(True).astype(bool)).mean()),
           fail_min_spots=("pass_min_spots",
                           lambda s: 100 * (~s.fillna(True).astype(bool)).mean()))
      .reset_index())
MV = MV.merge(tq, on="movie_id", how="left")

# ---- endpoint proximity to the ROI boundary, from the original spots
rows = []
for mid, wid, roi in MV[["movie_id", "well_id", "roi_um"]].itertuples(index=False):
    S = io.spots_original(mid, wid).sort_values(["track_id", "frame"])
    g = S.groupby("track_id")
    fx, fy = g.x.first().to_numpy(), g.y.first().to_numpy()
    lx, ly = g.x.last().to_numpy(), g.y.last().to_numpy()
    def _edge(X, Y):
        return np.minimum.reduce([X, Y, roi - X, roi - Y])
    rows.append({"movie_id": mid,
                 "start_edge_dist_med": float(np.median(_edge(fx, fy))),
                 "end_edge_dist_med": float(np.median(_edge(lx, ly))),
                 "frac_end_within_3um_edge": float((_edge(lx, ly) < 3).mean()),
                 "frac_start_within_3um_edge": float((_edge(fx, fy) < 3).mean()),
                 "start_edge_dist_rel": float(np.median(_edge(fx, fy)) / (roi / 6)),
                 "end_edge_dist_rel": float(np.median(_edge(lx, ly)) / (roi / 6))})
MV = MV.merge(pd.DataFrame(rows), on="movie_id")
MV.to_csv(P("tables", "t7_movie_level_all.csv"), index=False)

TRACK_METRICS = [
    "density_per_1000um2_median", "tracks_per_1000_detections",
    "spots_per_track_median", "duration_s", "n_spots_obs",
    "gap_fraction", "n_gap_events", "max_consec_missing",
    "median_local_gap_density", "first_frame_obs", "last_frame_obs",
    "end_edge_dist_rel", "frac_end_within_3um_edge",
    "retained_pct_original", "fail_global_gap", "fail_local_gap",
    "fail_unclassified", "fail_min_spots",
    "median_intensity_ch1_med", "background_proxy", "signal_amplitude_med",
    "snr_ch1_med", "contrast_ch1_med", "quality_med",
    "step_median_um", "nn_dist_median_um", "morisita"]

rows = []
for well in D1W:
    g = MV[MV.well_id == well]
    for c in TRACK_METRICS:
        if c not in g:
            continue
        rows.append({"well_id": well, "metric": c,
                     **stats.compare(g.loc[g.setting == "S_142um_24ms", c],
                                     g.loc[g.setting == "L_196um_33ms", c],
                                     "S", "L")})
RT = pd.DataFrame(rows)
RT["signed_diff_L_minus_S"] = RT.L_q50 - RT.S_q50
RT.to_csv(P("tables", "t7_tracking_by_setting.csv"), index=False)
pr.note("\nsetting L (196 um / 33.1 ms) versus setting S (142 um / 23.9 ms), "
        "movie-level medians within each D1 well:\n"
        + RT[["well_id", "metric", "S_n", "S_q50", "L_n", "L_q50",
              "signed_diff_L_minus_S", "ratio_median", "cliffs_delta"]]
        .round(4).to_string(index=False))

agree = (RT.pivot(index="metric", columns="well_id", values="cliffs_delta")
         .join(RT.pivot(index="metric", columns="well_id",
                        values="ratio_median").add_suffix("_ratio")))
agree["same_direction"] = (np.sign(agree[D1W[0]]) == np.sign(agree[D1W[1]])) & \
                          (agree[D1W].abs().min(axis=1) > 0.1)
agree.to_csv(P("tables", "t7_setting_effect_agreement.csv"))
cons = list(agree.index[agree.same_direction.fillna(False)])
pr.note(f"\nmetrics where BOTH D1 wells show the same direction with "
        f"|Cliff's delta| > 0.1 (the two wells are confounded differently, "
        f"so agreement is the informative signal):\n  {cons}")
pr.step("tracking metrics by setting")

# -------- fragmentation versus genuinely shorter observation history
pr.note("""
  Distinguishing fragmentation from a shorter observation history:
    A shorter observation history alone lowers positions-per-track and
    duration but leaves tracks-per-1000-detections unchanged, because the
    same detections are simply spread over fewer frames per track only if
    tracks also end earlier - the number of track objects per detection stays
    put. Fragmentation raises tracks-per-1000-detections, because the same
    detections are divided among MORE track objects.""")
frag = MV[MV.well_id.isin(D1W)].groupby(["well_id", "setting"])[
    ["tracks_per_1000_detections", "spots_per_track_median", "duration_s",
     "density_per_1000um2_median", "n_tracks", "n_spots"]].median().round(3)
pr.note("\n" + frag.to_string())
pr.note("\n  TrackMate linking distance, gap-closing distance and maximum "
        "frame gap are NOT present in this export (verified in Task 1), so "
        "whether the settings themselves differed between movies cannot be "
        "checked. The fragmentation signature below is measured from the "
        "linked output only.")
pr.step("fragmentation versus observation length")

# =====================================================================
# 3. influence on physical and temporal behaviour
# =====================================================================
# ---- original population (every track, QC-passed) --------------------
TT = T[T.qc_pass.fillna(False).astype(bool)].copy()
TT = TT.join(M.set_index("movie_id")[["setting"]], on="movie_id")
occ_cols = [f"frac_{s}" for s in STATES if f"frac_{s}" in TT.columns]
TT["n_states"] = (TT[occ_cols] > 0).sum(axis=1)
TT["multi_state"] = TT.n_states > 1

orig = (TT.groupby(["well_id", "setting"])
        .agg(n=("multi_state", "size"),
             multi_pct=("multi_state", lambda s: 100 * s.mean()),
             **{c: (c, "mean") for c in occ_cols},
             n_segments_med=("n_segments_all", "median"),
             duration_med=("duration_s", "median"),
             n_spots_med=("n_spots", "median")).reset_index())
orig.to_csv(P("tables", "t7_original_states_by_setting.csv"), index=False)
pr.note("\nORIGINAL population (QC-passed, before our cleaning), by well and "
        "setting:\n" + orig.round(4).to_string(index=False))

# ---- cleaned population with our descriptors -------------------------
X, META, QCF, SUP = io.features()
F = META.join(X).join(QCF[["msd_logfit_r2"]])
F = F.join(M.set_index("movie_id")[["setting", "intensity_group"]], on="movie_id")
for m in INSPECT_MODELS:
    F = F.join(io.cluster_labels(m).rename(f"cl_{m}"), how="left")

DESC = ["D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
        "asymmetry_wagner", "displacement_autocorr_normalized",
        "trajectory_complexity_index", "time_frac_immobile", "time_frac_confined",
        "time_frac_free", "time_frac_directed", "occupancy_entropy",
        "global_D_dcmss_gap_aware_time_weighted_mean", "global_mss_slope_median",
        "switching_rate_per_s", "longest_run_fraction",
        "half_mobility_change_normalized", "msd_logfit_r2",
        "duration_s", "n_spots", "n_transitions"]
DESC = [c for c in DESC if c in F.columns]

rows = []
for well in D1W:
    g = F[F.well_id == well]
    for c in DESC:
        rows.append({"well_id": well, "descriptor": c,
                     **stats.compare(g.loc[g.setting == "S_142um_24ms", c],
                                     g.loc[g.setting == "L_196um_33ms", c],
                                     "S", "L")})
    rows.append({"well_id": well, "descriptor": "is_multistate_pct",
                 "S_q50": 100 * g.loc[g.setting == "S_142um_24ms", "is_multistate"].mean(),
                 "L_q50": 100 * g.loc[g.setting == "L_196um_33ms", "is_multistate"].mean(),
                 "S_n": int((g.setting == "S_142um_24ms").sum()),
                 "L_n": int((g.setting == "L_196um_33ms").sum()),
                 "cliffs_delta": stats.cliffs_delta(
                     g.loc[g.setting == "S_142um_24ms", "is_multistate"],
                     g.loc[g.setting == "L_196um_33ms", "is_multistate"])})
RD = pd.DataFrame(rows)
RD["signed_diff_L_minus_S"] = RD.L_q50 - RD.S_q50
RD["ratio_L_over_S"] = RD.L_q50 / RD.S_q50.replace(0, np.nan)
RD.to_csv(P("tables", "t7_descriptors_by_setting.csv"), index=False)
pr.note("\nCLEANED population, primary descriptors by setting within each D1 "
        "well:\n"
        + RD[["well_id", "descriptor", "S_n", "S_q50", "L_n", "L_q50",
              "signed_diff_L_minus_S", "ratio_L_over_S", "cliffs_delta"]]
        .round(4).to_string(index=False))
pr.step("descriptors by setting")

# ---- multi-state prevalence, the fragmentation hypothesis -------------
ms = (F.groupby(["well_id", "setting"])
      .agg(n=("is_multistate", "size"),
           multi_pct=("is_multistate", lambda s: 100 * s.mean()),
           n_transitions_mean=("n_transitions", "mean"),
           duration_med=("duration_s", "median"),
           n_spots_med=("n_spots", "median")).reset_index())
pr.note("\nmulti-state prevalence after cleaning, by setting:\n"
        + ms.round(3).to_string(index=False))

# multi-state prevalence at matched observation length
Fd = F[F.well_id.isin(D1W)]
msrows = []
for well in D1W:
    g = Fd[Fd.well_id == well]
    sub, rng = (lambda d: d)(g), None
    q = g.groupby("setting").n_spots.quantile([0.05, 0.95]).unstack()
    if len(q) == 2:
        lo, hi = float(q[0.05].max()), float(q[0.95].min())
        gm = g[(g.n_spots >= lo) & (g.n_spots <= hi)]
        for st, sg in gm.groupby("setting"):
            msrows.append({"well_id": well, "setting": st,
                           "n_spots_range": f"{lo:.0f}-{hi:.0f}",
                           "n": len(sg),
                           "multi_pct": 100 * sg.is_multistate.mean(),
                           "n_transitions_mean": float(sg.n_transitions.mean())})
MSM = pd.DataFrame(msrows)
MSM.to_csv(P("tables", "t7_multistate_matched_length.csv"), index=False)
pr.note("\nmulti-state prevalence at MATCHED observation length (common "
        "support of n_spots within each well):\n" + MSM.round(3).to_string(index=False))
pr.note("""
  If fragmentation were splitting genuine multi-state trajectories into
  several single-state pieces, setting L should show LOWER multi-state
  prevalence, and matching the observation length should remove most of the
  difference.""")
pr.step("multi-state and fragmentation")

# ---- existing cluster assignments -------------------------------------
clrows = []
for m in INSPECT_MODELS:
    col = f"cl_{m}"
    sub = F[F[col].notna()]
    cats = sorted(sub[col].unique())
    for well in D1W:
        g = sub[sub.well_id == well]
        for st, sg in g.groupby("setting"):
            v = stats.prevalence_vector(sg[col], cats)
            clrows.append({"model": m, "well_id": well, "setting": st,
                           "n": len(sg),
                           **{f"cluster_{c}": p for c, p in zip(cats, v)}})
CLP = pd.DataFrame(clrows)
CLP.to_csv(P("tables", "t7_cluster_prevalence_by_setting.csv"), index=False)
pr.note("\ncluster prevalence by acquisition setting (saved assignments, "
        "nothing refitted):\n" + CLP.round(4).to_string(index=False))
for m in INSPECT_MODELS:
    sub = CLP[CLP.model == m]
    ccols = [c for c in sub.columns if c.startswith("cluster_")]
    for well in D1W:
        g = sub[sub.well_id == well]
        if len(g) == 2:
            js = stats.js_distance(g.iloc[0][ccols].to_numpy(float),
                                   g.iloc[1][ccols].to_numpy(float))
            pr.note(f"  {m} / {well}: JS between settings = {js:.4f}")
pr.step("cluster prevalence by setting")

# =====================================================================
# 4. acquisition effect versus day effect, with signed differences
# =====================================================================
# profiles used: DC-MSS dominant state and the two saved partitions
REFS = [("dcmss_dominant_state", "dominant_state")] + \
       [(m, f"cl_{m}") for m in INSPECT_MODELS]

def movie_profiles(df, col, cats):
    rows = {}
    for mid, g in df.groupby("movie_id"):
        rows[mid] = stats.prevalence_vector(g[col], cats)
    Pm = pd.DataFrame(rows, index=[str(c) for c in cats]).T
    return Pm.join(df.groupby("movie_id")[["well_id", "day", "setting"]].first())

abc = []
for ref, col in REFS:
    sub = F[F[col].notna()] if col.startswith("cl_") else F
    cats = sorted(sub[col].astype(str).unique())
    Pm = movie_profiles(sub.assign(**{col: sub[col].astype(str)}), col, cats)
    cc = [str(c) for c in cats]
    ids = list(Pm.index)
    pairs = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = Pm.loc[ids[i]], Pm.loc[ids[j]]
            js = stats.js_distance(a[cc].to_numpy(float), b[cc].to_numpy(float))
            if a.well_id == b.well_id and a.setting == b.setting:
                kind = "A_within_well_within_setting"
            elif a.well_id == b.well_id and a.day == "D1":
                kind = "B_within_well_between_setting_D1"
            elif a.day != b.day and a.setting == b.setting == "S_142um_24ms":
                kind = "C_between_day_same_setting_S"
            elif a.day != b.day:
                kind = "D_between_day_mixed_setting"
            else:
                kind = "E_within_day_between_well"
            pairs.append({"kind": kind, "js": js})
    PD = pd.DataFrame(pairs)
    g = PD.groupby("kind").js.agg(["count", "median", "mean"])
    for kind, r in g.iterrows():
        abc.append({"reference": ref, "kind": kind, "n_pairs": int(r["count"]),
                    "median_js": r["median"], "mean_js": r["mean"]})
ABC = pd.DataFrame(abc)
ABC.to_csv(P("tables", "t7_ABC_variability.csv"), index=False)
piv = ABC.pivot(index="kind", columns="reference", values="median_js")
cnt = ABC.pivot(index="kind", columns="reference", values="n_pairs").iloc[:, 0]
piv.insert(0, "n_pairs", cnt)
pr.note("\nA / B / C variability, movie-level median JS distance:\n"
        + piv.round(4).to_string())
for ref in piv.columns[1:]:
    a = piv.loc["A_within_well_within_setting", ref]
    b = piv.loc.__getitem__(("B_within_well_between_setting_D1", ref)) \
        if "B_within_well_between_setting_D1" in piv.index else np.nan
    c = piv.loc["C_between_day_same_setting_S", ref] \
        if "C_between_day_same_setting_S" in piv.index else np.nan
    pr.note(f"  {ref}: B/A = {b/a:.3f}, C/A = {c/a:.3f}"
            if np.isfinite(a) and a > 0 else f"  {ref}: A is zero")
pr.step("A/B/C variability")

# ---- signed differences, equal-movie-weighted and trajectory-weighted
SIGN_METRICS = ["time_frac_free", "time_frac_immobile", "time_frac_confined",
                "D_effective_100ms", "alpha_nonnegative", "radius_gyration_um",
                "global_mss_slope_median", "displacement_autocorr_normalized",
                "is_multistate", "n_transitions", "duration_s", "n_spots"]
SIGN_METRICS = [c for c in SIGN_METRICS if c in F.columns]

def _mean(df, c, how):
    if df.empty:
        return np.nan
    if how == "trajectory":
        return float(pd.to_numeric(df[c], errors="coerce").mean())
    return float(df.groupby("movie_id")[c].mean().mean())

sg = []
for how in ("movie", "trajectory"):
    for c in SIGN_METRICS:
        d1L = F[(F.day == "D1") & (F.setting == "L_196um_33ms") & F.well_id.isin(D1W)]
        d1S = F[(F.day == "D1") & (F.setting == "S_142um_24ms") & F.well_id.isin(D1W)]
        d2S = F[(F.day == "D2") & (F.setting == "S_142um_24ms")]
        vLS = _mean(d1L, c, how) - _mean(d1S, c, how)
        vday = _mean(d1S, c, how) - _mean(d2S, c, how)
        vmix = _mean(F[F.day == "D1"], c, how) - _mean(F[F.day == "D2"], c, how)
        sg.append({"weighting": how, "metric": c,
                   "D1_L_mean": _mean(d1L, c, how),
                   "D1_S_mean": _mean(d1S, c, how),
                   "D2_S_mean": _mean(d2S, c, how),
                   "setting_effect_L_minus_S_withinD1": vLS,
                   "day_effect_D1S_minus_D2S": vday,
                   "raw_day_effect_D1_minus_D2": vmix})
SG = pd.DataFrame(sg)
SG["same_direction"] = np.sign(SG.setting_effect_L_minus_S_withinD1) == \
                       np.sign(SG.raw_day_effect_D1_minus_D2)
SG["setting_share_of_raw"] = (SG.setting_effect_L_minus_S_withinD1 /
                              SG.raw_day_effect_D1_minus_D2.replace(0, np.nan))
SG.to_csv(P("tables", "t7_signed_effects.csv"), index=False)
for how in ("movie", "trajectory"):
    pr.note(f"\nSIGNED effects, {how}-weighted "
            f"({'equal weight per movie' if how == 'movie' else 'equal weight per trajectory'}):\n"
            + SG[SG.weighting == how][
                ["metric", "D1_L_mean", "D1_S_mean", "D2_S_mean",
                 "setting_effect_L_minus_S_withinD1", "day_effect_D1S_minus_D2S",
                 "raw_day_effect_D1_minus_D2", "same_direction"]]
            .round(4).to_string(index=False))
pr.note("\n  'same_direction' compares the within-D1 setting effect with the "
        "raw D1-vs-D2 difference. Where it is True, changing the acquisition "
        "setting moves the quantity the same way the day does, which is what "
        "an acquisition explanation predicts.")
pr.step("signed effects")

# ------------------------------------------------------------- figures
MD = MV[MV.well_id.isin(D1W)]
for c in ["tracks_per_1000_detections", "spots_per_track_median", "duration_s",
          "gap_fraction", "retained_pct_original", "density_per_1000um2_median",
          "step_median_um", "end_edge_dist_rel", "snr_ch1_med"]:
    if c in MD.columns:
        plots.movie_strip(MD, c, P("figures", "roi", f"f7_{c}.png"),
                          f"{c}: within-D1, by acquisition setting", c,
                          hue="setting")
for c in ["D_effective_100ms", "time_frac_free", "radius_gyration_um",
          "alpha_nonnegative"]:
    if c in F.columns:
        plots.ecdf_by_group(F[F.well_id.isin(D1W)], c, "setting",
                            P("figures", "roi", f"f7_ecdf_{c}.png"),
                            f"{c}: within-D1 by acquisition setting", c,
                            colors=SET_COLORS,
                            logx=c in ("D_effective_100ms", "radius_gyration_um"))

import matplotlib.pyplot as plt
sub = SG[SG.weighting == "movie"].set_index("metric")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
idx = np.arange(len(sub))
ax.barh(idx - .2, sub.setting_effect_L_minus_S_withinD1, .4,
        label="acquisition setting (L - S, within D1)", color="#8a4fb0")
ax.barh(idx + .2, sub.raw_day_effect_D1_minus_D2, .4,
        label="day (D1 - D2, as observed)", color="#c8651a")
ax.set_yticks(idx)
ax.set_yticklabels(sub.index, fontsize=7)
ax.axvline(0, color="black", linewidth=.8)
ax.set_xlabel("signed difference of movie-equal-weighted means")
ax.set_title("Acquisition-setting effect versus day effect, same direction?",
             fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(P("figures", "roi", "f7_signed_effects.png"), bbox_inches="tight")
plt.close(fig)

plots.heatmap(piv.drop(columns="n_pairs"),
              P("figures", "roi", "f7_ABC.png"),
              "Movie-level JS distance by pair type", cmap="viridis")
pr.step("figures")
pr.finish()
