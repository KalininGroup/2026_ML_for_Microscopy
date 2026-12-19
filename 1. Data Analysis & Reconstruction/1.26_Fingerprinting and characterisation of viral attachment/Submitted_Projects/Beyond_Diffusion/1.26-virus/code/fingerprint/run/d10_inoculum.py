"""Preparatory Task 1/2 - dedicated inoculum sensitivity investigation.

Compares well pairs that differ in recorded inoculum volume against well pairs
that share it, restricted in every case to the t0 acquisition window and to the
acquisition setting(s) the two wells actually have in common.

WHAT THIS CAN AND CANNOT SHOW
  The recorded inoculum volume is NOT a measured viral concentration, and no
  causal inoculum effect is claimed: each comparison rests on a single pair of
  wells, so a well-to-well difference and a volume effect cannot be separated.
  The question answered here is strictly the comparative one the design does
  support - do different-volume well pairs differ MORE than same-volume well
  pairs measured the same way?

  The design is itself unbalanced: all three different-volume pairs fall on
  D1, and all but one same-volume pair fall on D2. That imbalance is reported
  with the results rather than averaged away.

Nothing is refitted, no descriptor is changed, no batch correction is applied
and no movie is excluded from any dataset - restrictions exist only inside
this script's comparison definitions.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from dayfx.config import FULL_OUT, OUT, P, ensure_out
from dayfx import plots
from dayfx import wide as W
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task10_inoculum.txt"
LOG.write_text("", encoding="utf-8")

SPOT_COLS = ["quality", "snr_ch1", "contrast_ch1", "median_intensity_ch1"]
MIN_MOVIES = 3
MIN_TRAJ = 50

# ------------------------------------------------------------------- the pairs
#   kind = "different_inoculum" | "same_inoculum"
PAIRS = [
    dict(key="NL63inact_D1_W3_5uL_vs_W4_10uL", cond="Calu-3 NL63 inactive",
         day="D1", a="Calu3_D1_W3", b="Calu3_D1_W4", kind="different_inoculum"),
    dict(key="NL63inact_D2_W3_10uL_vs_W4_10uL", cond="Calu-3 NL63 inactive",
         day="D2", a="Calu3_D2_W3", b="Calu3_D2_W4", kind="same_inoculum"),
    dict(key="NL63act_D1_W5_5uL_vs_W6_10uL", cond="Calu-3 NL63 active",
         day="D1", a="Calu3_D1_W5", b="Calu3_D1_W6", kind="different_inoculum"),
    dict(key="NL63act_D2_W5_10uL_vs_W6_10uL", cond="Calu-3 NL63 active",
         day="D2", a="Calu3_D2_W5", b="Calu3_D2_W6", kind="same_inoculum"),
    dict(key="Omicron_D1_W7_5uL_vs_W8_2uL", cond="Calu-3 Omicron BA.1",
         day="D1", a="Calu3_D1_W7", b="Calu3_D1_W8", kind="different_inoculum"),
    dict(key="Omicron_D2_W7_2uL_vs_W8_2uL", cond="Calu-3 Omicron BA.1",
         day="D2", a="Calu3_D2_W7", b="Calu3_D2_W8", kind="same_inoculum"),
    dict(key="Wuhan_D1_W1_1uL_vs_W2_1uL", cond="Calu-3 Wuhan",
         day="D1", a="Calu3_D1_W1", b="Calu3_D1_W2", kind="same_inoculum"),
    dict(key="Wuhan_D2_W1_1uL_vs_W2_1uL", cond="Calu-3 Wuhan",
         day="D2", a="Calu3_D2_W1", b="Calu3_D2_W2", kind="same_inoculum"),
]

N_STEPS = 9
pr = Progress("Preparatory task 1/2 - inoculum sensitivity", N_STEPS, LOG)

# ====================================================== 1. eligible movie sets
MOV = W.movies_all()
MOV_T0 = MOV[MOV.acq_window == "t0"].copy()

design = []
for p in PAIRS:
    A = MOV_T0[MOV_T0.well_id == p["a"]]
    B = MOV_T0[MOV_T0.well_id == p["b"]]
    shared = sorted(set(A.setting) & set(B.setting))
    Ar, Br = A[A.setting.isin(shared)], B[B.setting.isin(shared)]
    design.append({
        "pair": p["key"], "condition": p["cond"], "day": p["day"],
        "kind": p["kind"], "well_A": p["a"], "well_B": p["b"],
        "inoculum_A_uL": float(A.inoculum_uL.iloc[0]) if len(A) else np.nan,
        "inoculum_B_uL": float(B.inoculum_uL.iloc[0]) if len(B) else np.nan,
        "settings_A_t0": "+".join(sorted(set(A.setting))),
        "settings_B_t0": "+".join(sorted(set(B.setting))),
        "shared_settings": "+".join(shared),
        "n_movies_A_t0": len(A), "n_movies_B_t0": len(B),
        "n_movies_A_used": len(Ar), "n_movies_B_used": len(Br),
        "feasible": bool(len(Ar) >= MIN_MOVIES and len(Br) >= MIN_MOVIES),
    })
DES = pd.DataFrame(design)
DES.to_csv(P("tables", "t10_comparison_design.csv"), index=False)

USE = {}        # pair -> (list of movie_ids A, list B)
for p in PAIRS:
    row = DES[DES.pair == p["key"]].iloc[0]
    sh = [s for s in row.shared_settings.split("+") if s]
    USE[p["key"]] = (
        sorted(MOV_T0[(MOV_T0.well_id == p["a"]) & MOV_T0.setting.isin(sh)].movie_id),
        sorted(MOV_T0[(MOV_T0.well_id == p["b"]) & MOV_T0.setting.isin(sh)].movie_id))

ALL_MOVIES = sorted({m for a, b in USE.values() for m in a + b})
pr.note("comparison design (t0 only, restricted to shared acquisition "
        "settings; the inoculum volume is a recorded volume, not a measured "
        "viral concentration):\n" + DES.to_string(index=False))
pr.note(f"\n{len(ALL_MOVIES)} distinct movies enter the analysis")
infeasible = DES[~DES.feasible]
if len(infeasible):
    pr.note("\nNOT FEASIBLE (fewer than %d shared-setting t0 movies on a "
            "side) - reported as unavailable, never as zero difference:\n%s"
            % (MIN_MOVIES, infeasible[["pair", "shared_settings",
                                       "n_movies_A_used",
                                       "n_movies_B_used"]].to_string(index=False)))
pr.step("comparison design")

# =========================================== 2. per-movie acquisition/density
MM = MOV[MOV.movie_id.isin(ALL_MOVIES)].set_index("movie_id")
rows = []
for m, r in MM.iterrows():
    area = float(r.roi_area_um2)
    nf = float(r.n_frames)
    rows.append({
        "movie_id": m, "well_id": r.well_id, "day": r.day,
        "setting": r.setting, "inoculum_uL": r.inoculum_uL,
        "roi_area_um2": area, "n_frames": nf,
        "n_tracks_original": r.n_tracks, "n_spots_original": r.n_spots,
        "detections_per_frame": r.n_spots / nf,
        "detections_per_frame_per_1000um2": r.n_spots / nf / area * 1000.0,
        "tracks_per_1000_detections": r.n_tracks / r.n_spots * 1000.0,
        "tracks_per_1000um2": r.n_tracks / area * 1000.0,
    })
MV = pd.DataFrame(rows).set_index("movie_id")
pr.step("detection density per frame and unit area")

# ======================================== 3. QC / retention / observation time
Q = W.qc_all()
Q = Q[Q.movie_id.isin(ALL_MOVIES)]
g = Q.groupby("movie_id")
MV["n_tracks_qc_table"] = g.size()
MV["n_qc_passed"] = g.qc_passed.sum()
MV["n_retained"] = g.retained_b.sum()
MV["retention_rate"] = MV.n_retained / MV.n_tracks_qc_table
MV["qc_pass_rate"] = MV.n_qc_passed / MV.n_tracks_qc_table
MV["retained_per_1000um2"] = MV.n_retained / MV.roi_area_um2 * 1000.0

RET = Q[Q.retained_b]
gr = RET.groupby("movie_id")
MV["median_n_spots_retained"] = gr.n_spots.median()
MV["median_duration_s_retained"] = gr.duration_s.median()
MV["mean_gap_fraction_retained"] = gr.gap_fraction.mean()
MV["frac_with_any_gap"] = gr.n_gap_events.apply(lambda s: float((s > 0).mean()))
MV["median_max_consec_missing"] = gr.max_consec_missing.median()
pr.step("tracking quality, gaps, observation duration, cleaning retention")


# ======================================================== 4. detection quality
def _spot_stats(movie_id: str, well_id: str) -> dict:
    d = pd.read_parquet(W.spots_original_path(movie_id, well_id),
                        columns=SPOT_COLS)
    out = {"movie_id": movie_id, "n_spots_read": len(d)}
    for c in SPOT_COLS:
        v = pd.to_numeric(d[c], errors="coerce")
        out[f"median_{c}"] = float(v.median())
        out[f"frac_{c}_available"] = float(v.notna().mean())
    return out


res = Parallel(n_jobs=4, backend="loky")(
    delayed(_spot_stats)(m, MM.well_id[m]) for m in ALL_MOVIES)
SP = pd.DataFrame(res).set_index("movie_id")
MV = MV.join(SP)
pr.step(f"detection quality from {len(ALL_MOVIES)} original spot tables")

# ===================================================== 5. DC-MSS state mixture
SO = W.segments_original_all()
SO = SO[SO.movie_id.isin(ALL_MOVIES)]
OCC_ORIG = W.weighted_occupancy(SO, "class_dcmss", "movie_id")
OCC_ORIG.columns = [f"orig_frac_{c}" for c in OCC_ORIG.columns]

SC = W.segments_clean_all()
SC = SC[SC.movie_id.isin(ALL_MOVIES)]
OCC_FIN = W.weighted_occupancy(SC, "class_final", "movie_id")
OCC_FIN.columns = [f"final_frac_{c}" for c in OCC_FIN.columns]
OCC_DC_RET = W.weighted_occupancy(SC, "class_dcmss", "movie_id")
OCC_DC_RET.columns = [f"origclass_retained_frac_{c}" for c in OCC_DC_RET.columns]
MV = MV.join(OCC_ORIG).join(OCC_FIN).join(OCC_DC_RET)
pr.step("original and final DC-MSS state occupancies")

# ================================================= 6. primary descriptors
META = W.metadata_all()
FEA = W.features_all()
sel = META.index[META.movie_id.isin(ALL_MOVIES)]
TRAJ = FEA.loc[sel].join(META.loc[sel, ["movie_id", "well_id", "day", "setting"]])
NUMD = W.F1_COLS + [c for c in W.F2_COLS] + W.F3_NUM
MV = MV.join(TRAJ.groupby("movie_id")[NUMD].median()
             .add_prefix("median_"))
for s in W.STATES:
    MV[f"first_state_frac_{s}"] = TRAJ.groupby("movie_id").first_state.apply(
        lambda v, s=s: float((v.astype(str) == s).mean()))
    MV[f"final_state_frac_{s}"] = TRAJ.groupby("movie_id").final_state.apply(
        lambda v, s=s: float((v.astype(str) == s).mean()))
MS = META.loc[sel].groupby("movie_id").is_multistate.mean()
MV["frac_multistate"] = MS
MV.reset_index().to_csv(P("tables", "t10_movie_level_metrics.csv"), index=False)
pr.step("primary physical and temporal descriptors")

# ============================================= 7. metric-by-metric comparison
MOVIE_METRICS = [c for c in MV.columns
                 if c not in ("well_id", "day", "setting", "inoculum_uL")
                 and pd.api.types.is_numeric_dtype(MV[c])]

cmp_rows = []
for p in PAIRS:
    ma, mb = USE[p["key"]]
    row0 = DES[DES.pair == p["key"]].iloc[0]
    A, B = MV.loc[ma], MV.loc[mb]
    # the ordinary within-well movie spread, pooled over the two wells
    both = pd.concat([A, B])
    for met in MOVIE_METRICS:
        a, b = A[met], B[met]
        sd = W.pooled_sd(both[met], both.well_id)
        da, db = float(a.median()), float(b.median())
        cmp_rows.append({
            "pair": p["key"], "condition": p["cond"], "day": p["day"],
            "kind": p["kind"], "shared_settings": row0.shared_settings,
            "feasible": bool(row0.feasible), "level": "movie",
            "metric": met, "median_A": da, "median_B": db,
            "diff_B_minus_A": db - da,
            "ratio_B_over_A": db / da if da not in (0.0,) and np.isfinite(da) else np.nan,
            "within_well_pooled_sd": sd,
            "abs_diff_over_within_sd": abs(db - da) / sd if sd and sd > 0 else np.nan,
            "cliffs_delta_movies": W.cliffs_delta(a, b),
            "n_movies_A": len(a), "n_movies_B": len(b)})

# trajectory-level effect sizes for the primary descriptors
for p in PAIRS:
    ma, mb = USE[p["key"]]
    row0 = DES[DES.pair == p["key"]].iloc[0]
    TA = TRAJ[TRAJ.movie_id.isin(ma)]
    TB = TRAJ[TRAJ.movie_id.isin(mb)]
    for met in NUMD:
        a, b = TA[met], TB[met]
        cmp_rows.append({
            "pair": p["key"], "condition": p["cond"], "day": p["day"],
            "kind": p["kind"], "shared_settings": row0.shared_settings,
            "feasible": bool(row0.feasible), "level": "trajectory",
            "metric": met, "median_A": float(a.median()),
            "median_B": float(b.median()),
            "diff_B_minus_A": float(b.median() - a.median()),
            "ratio_B_over_A": float(b.median() / a.median())
            if a.median() != 0 else np.nan,
            "within_well_pooled_sd": np.nan, "abs_diff_over_within_sd": np.nan,
            "cliffs_delta_movies": np.nan,
            "cliffs_delta_trajectories": W.cliffs_delta(a, b),
            "n_traj_A": int(len(a)), "n_traj_B": int(len(b))})
CMP = pd.DataFrame(cmp_rows)
CMP.to_csv(P("tables", "t10_metric_comparisons.csv"), index=False)
pr.step("metric-by-metric comparison tables")


# ======================================= 8. distances: DC-MSS and all models
def compare_profiles(dfA, dfB, lab_col, cats, label, extra=None) -> dict:
    """Movie-level and well-level JS distances, kept strictly separate.

    Unavailable quantities are NaN, never zero.
    """
    out = {"comparison": label, **(extra or {})}
    out["n_traj_A"], out["n_traj_B"] = int(len(dfA)), int(len(dfB))
    out["n_movies_A"] = int(dfA.movie_id.nunique()) if len(dfA) else 0
    out["n_movies_B"] = int(dfB.movie_id.nunique()) if len(dfB) else 0
    out["n_wells_A"] = int(dfA.well_id.nunique()) if len(dfA) else 0
    out["n_wells_B"] = int(dfB.well_id.nunique()) if len(dfB) else 0
    out["sufficient_support"] = bool(
        out["n_movies_A"] >= MIN_MOVIES and out["n_movies_B"] >= MIN_MOVIES
        and out["n_traj_A"] >= MIN_TRAJ and out["n_traj_B"] >= MIN_TRAJ)
    for k in ("js_movie_between", "js_movie_within_well_A",
              "js_movie_within_well_B", "js_movie_within_well",
              "ratio_movie_between_over_within", "js_well_centroid",
              "n_pairs_movie_between"):
        out[k] = np.nan
    if not len(dfA) or not len(dfB):
        return out

    both = pd.concat([dfA, dfB])
    ids, Pm, _n = W.profiles(both, "movie_id", lab_col, cats)
    if len(ids) >= 2:
        Jm = W.js_matrix(Pm)
        pos = {m: i for i, m in enumerate(ids)}
        ia = [pos[m] for m in dfA.movie_id.unique() if m in pos]
        ib = [pos[m] for m in dfB.movie_id.unique() if m in pos]
        if ia and ib:
            sub = Jm[np.ix_(ia, ib)].ravel()
            sub = sub[np.isfinite(sub)]
            if sub.size:
                out["js_movie_between"] = float(np.median(sub))
                out["n_pairs_movie_between"] = int(sub.size)
        inner = []
        for tag, idxs in (("A", ia), ("B", ib)):
            if len(idxs) >= 2:
                v = Jm[np.ix_(idxs, idxs)][np.triu_indices(len(idxs), 1)]
                v = v[np.isfinite(v)]
                if v.size:
                    out[f"js_movie_within_well_{tag}"] = float(np.median(v))
                    inner.append(v)
        if inner:
            out["js_movie_within_well"] = float(np.median(np.concatenate(inner)))
            if out["js_movie_within_well"] > 0:
                out["ratio_movie_between_over_within"] = (
                    out["js_movie_between"] / out["js_movie_within_well"])
    # Well level, kept strictly separate from the movie level. Each side is a
    # single well, so only the centroid distance is defined; there is no
    # within-group well reference available and none is invented.
    pa = W.profiles(dfA, "well_id", lab_col, cats)[1]
    pb = W.profiles(dfB, "well_id", lab_col, cats)[1]
    if len(pa) and len(pb):
        out["js_well_centroid"] = W.js_pair(np.asarray(pa).mean(axis=0),
                                            np.asarray(pb).mean(axis=0))
    out["well_level_single_well_per_side"] = True
    return out


dist_rows = []
# --- DC-MSS, at the trajectory level, using the dominant final state
DOM = META.loc[sel, ["movie_id", "well_id", "dominant_state"]].copy()
for p in PAIRS:
    ma, mb = USE[p["key"]]
    row0 = DES[DES.pair == p["key"]].iloc[0]
    extra = {"pair": p["key"], "condition": p["cond"], "day": p["day"],
             "kind": p["kind"], "shared_settings": row0.shared_settings,
             "model_id": "DCMSS_dominant_final_state", "analysis": "reference"}
    dist_rows.append(compare_profiles(DOM[DOM.movie_id.isin(ma)],
                                      DOM[DOM.movie_id.isin(mb)],
                                      "dominant_state", W.STATES,
                                      "inoculum_pair", extra))
    # time-weighted occupancy distance from the movie-level mixtures
    oa = MV.loc[ma, [f"final_frac_{s}" for s in W.STATES]]
    ob = MV.loc[mb, [f"final_frac_{s}" for s in W.STATES]]
    Jm = W.js_matrix(np.vstack([oa.to_numpy(), ob.to_numpy()]))
    na = len(oa)
    between = Jm[:na, na:].ravel()
    wa = Jm[:na, :na][np.triu_indices(na, 1)]
    wb = Jm[na:, na:][np.triu_indices(len(ob), 1)]
    inner = np.concatenate([wa, wb])
    dist_rows.append({
        **extra, "model_id": "DCMSS_time_weighted_occupancy",
        "comparison": "inoculum_pair", "n_movies_A": na, "n_movies_B": len(ob),
        "n_wells_A": 1, "n_wells_B": 1,
        "sufficient_support": bool(na >= MIN_MOVIES and len(ob) >= MIN_MOVIES),
        "js_movie_between": float(np.median(between)),
        "js_movie_within_well_A": float(np.median(wa)) if wa.size else np.nan,
        "js_movie_within_well_B": float(np.median(wb)) if wb.size else np.nan,
        "js_movie_within_well": float(np.median(inner)) if inner.size else np.nan,
        "ratio_movie_between_over_within": float(np.median(between) / np.median(inner))
        if inner.size and np.median(inner) > 0 else np.nan,
        "js_well_centroid": W.js_pair(oa.mean().to_numpy(), ob.mean().to_numpy()),
        "n_pairs_movie_between": int(between.size)})

# --- all existing fitted partitions (READ ONLY, nothing refitted)
MASTER_CAND = [FULL_OUT / "clustering" / "ALL_MODELS_comparison_refreshed.csv",
               FULL_OUT / "clustering" / "ALL_MODELS_comparison.csv"]
MASTER_PATH = max([p for p in MASTER_CAND if p.exists()],
                  key=lambda p: p.stat().st_mtime)
MASTER = pd.read_csv(MASTER_PATH)
GL = FULL_OUT / "clustering" / "labels"
MSD = FULL_OUT / "multistate" / "labels"
pr.note(f"\nreading {len(MASTER)} saved partitions from {MASTER_PATH.name} "
        f"(no model is refitted)")

sub_meta = META.loc[sel, ["movie_id", "well_id"]]
for r in MASTER.itertuples(index=False):
    lp = (MSD if r.analysis == "multi_state" else GL) / f"{r.model_id}.parquet"
    if not lp.exists():
        continue
    lab = pd.read_parquet(lp)["cluster"]
    idx = sub_meta.index.intersection(lab.index)
    D = sub_meta.loc[idx].copy()
    D["_lab"] = lab.reindex(idx).astype(str)
    cats = sorted(D._lab.unique())
    base = {"model_id": r.model_id, "analysis": r.analysis,
            "representation": getattr(r, "representation", None),
            "algorithm": getattr(r, "algorithm", None),
            "k": getattr(r, "k", None), "n_categories": len(cats)}
    for p in PAIRS:
        ma, mb = USE[p["key"]]
        row0 = DES[DES.pair == p["key"]].iloc[0]
        dist_rows.append({**base, **compare_profiles(
            D[D.movie_id.isin(ma)], D[D.movie_id.isin(mb)], "_lab", cats,
            "inoculum_pair",
            {"pair": p["key"], "condition": p["cond"], "day": p["day"],
             "kind": p["kind"], "shared_settings": row0.shared_settings})})
DIST = pd.DataFrame(dist_rows)
DIST.to_csv(P("tables", "t10_pair_distances.csv"), index=False)
pr.step(f"cluster-prevalence and DC-MSS distances ({len(DIST)} rows)")

# ==================================================== 9. summary and figures
sup = DIST[DIST.sufficient_support & (DIST.analysis != "reference")]
PIV = sup.pivot_table(index=["kind", "pair"],
                      values=["js_movie_between", "js_movie_within_well",
                              "ratio_movie_between_over_within",
                              "js_well_centroid"],
                      aggfunc="median").round(4)
pr.note("\nCLUSTER-PREVALENCE DISTANCE between the two wells of each pair, "
        "median over all fitted models:\n" + PIV.to_string())

REF = DIST[DIST.analysis == "reference"].pivot_table(
    index=["kind", "pair", "model_id"],
    values=["js_movie_between", "js_movie_within_well",
            "ratio_movie_between_over_within", "js_well_centroid"],
    aggfunc="median").round(4)
pr.note("\nDC-MSS reference distances (not model-dependent):\n" + REF.to_string())

KIND = sup.groupby(["kind", "model_id"]).ratio_movie_between_over_within.median()
KIND = KIND.reset_index().groupby("kind").ratio_movie_between_over_within.describe()
pr.note("\nRATIO between-well / within-well, summarised over models, by pair "
        "kind:\n" + KIND.round(4).to_string())

# per-model paired contrast: different-inoculum minus same-inoculum
w = sup.pivot_table(index="model_id", columns="kind",
                    values="ratio_movie_between_over_within", aggfunc="median")
if {"different_inoculum", "same_inoculum"} <= set(w.columns):
    w["difference"] = w.different_inoculum - w.same_inoculum
    w["ratio_of_ratios"] = w.different_inoculum / w.same_inoculum
    w.to_csv(P("tables", "t10_kind_contrast_by_model.csv"))
    n_above = int((w.difference > 0).sum())
    pr.note(f"\nper-model contrast (different-inoculum minus same-inoculum, "
            f"median ratio): median {w.difference.median():.4f}, "
            f"{n_above}/{len(w)} models positive, "
            f"ratio-of-ratios median {w.ratio_of_ratios.median():.4f}")

# a compact summary table combining every level of evidence
summary = []
for p in PAIRS:
    row0 = DES[DES.pair == p["key"]].iloc[0]
    s = sup[sup.pair == p["key"]]
    rf = DIST[(DIST.pair == p["key"]) & (DIST.analysis == "reference")]
    cm = CMP[(CMP.pair == p["key"]) & (CMP.level == "movie")]
    summary.append({
        "pair": p["key"], "condition": p["cond"], "day": p["day"],
        "kind": p["kind"], "shared_settings": row0.shared_settings,
        "inoculum_A_uL": row0.inoculum_A_uL, "inoculum_B_uL": row0.inoculum_B_uL,
        "n_movies_A": row0.n_movies_A_used, "n_movies_B": row0.n_movies_B_used,
        "n_models_sufficient": int(s.model_id.nunique()),
        "density_ratio_B_over_A": float(
            cm[cm.metric == "detections_per_frame_per_1000um2"].ratio_B_over_A.iloc[0]),
        "retention_diff_pp": float(
            cm[cm.metric == "retention_rate"].diff_B_minus_A.iloc[0] * 100),
        "median_nspots_ratio": float(
            cm[cm.metric == "median_n_spots_retained"].ratio_B_over_A.iloc[0]),
        "js_dcmss_occupancy": float(
            rf[rf.model_id == "DCMSS_time_weighted_occupancy"].js_movie_between.iloc[0]),
        "ratio_dcmss_occupancy": float(
            rf[rf.model_id == "DCMSS_time_weighted_occupancy"]
            .ratio_movie_between_over_within.iloc[0]),
        "js_models_median": float(s.js_movie_between.median()),
        "ratio_models_median": float(s.ratio_movie_between_over_within.median()),
        "ratio_models_q25": float(s.ratio_movie_between_over_within.quantile(.25)),
        "ratio_models_q75": float(s.ratio_movie_between_over_within.quantile(.75)),
        "js_well_centroid_models_median": float(s.js_well_centroid.median()),
        "n_metrics_above_1sd": int(
            (cm.abs_diff_over_within_sd > 1).sum()),
        "n_metrics_above_2sd": int((cm.abs_diff_over_within_sd > 2).sum()),
        "n_metrics_evaluated": int(cm.abs_diff_over_within_sd.notna().sum()),
    })
SUM = pd.DataFrame(summary)
SUM.to_csv(P("tables", "t10_pair_summary.csv"), index=False)
pr.note("\nPAIR SUMMARY:\n" + SUM.to_string(index=False))

# ----- figures
fd = OUT / "figures" / "inoculum"
fd.mkdir(parents=True, exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLK = {"different_inoculum": "#b03a2e", "same_inoculum": "#1f6f8b"}


def _pairbar(col, title, ylab, fname, hline=None):
    S = SUM.sort_values(["kind", "pair"])
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.bar(range(len(S)), S[col], color=[COLK[k] for k in S.kind],
           edgecolor="white")
    ax.set_xticks(range(len(S)))
    ax.set_xticklabels(S.pair, rotation=35, ha="right", fontsize=7)
    if hline is not None:
        ax.axhline(hline, color="black", linestyle="--", linewidth=1)
    ax.set_ylabel(ylab)
    ax.set_title(title, fontsize=10)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLK.values()]
    ax.legend(h, list(COLK), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(fd / fname, bbox_inches="tight", dpi=140)
    plt.close(fig)


_pairbar("ratio_models_median",
         "Between-well cluster-prevalence distance / within-well movie distance\n"
         "(median over all fitted models; t0 and shared acquisition setting only)",
         "ratio", "t10_ratio_by_pair.png", hline=1.0)
_pairbar("js_models_median",
         "Absolute between-well cluster-prevalence JS distance\n"
         "(median over all fitted models)", "JS distance",
         "t10_absolute_js_by_pair.png")
_pairbar("ratio_dcmss_occupancy",
         "DC-MSS time-weighted occupancy: between-well / within-well distance",
         "ratio", "t10_dcmss_ratio_by_pair.png", hline=1.0)
_pairbar("density_ratio_B_over_A",
         "Detected particle density per frame and unit area, well B / well A",
         "ratio", "t10_density_ratio_by_pair.png", hline=1.0)

# distribution of the model-wise ratio, split by kind
fig, ax = plt.subplots(figsize=(7.4, 4.2))
for kind, c in COLK.items():
    v = sup[sup.kind == kind].groupby("model_id") \
        .ratio_movie_between_over_within.median().dropna().sort_values()
    ax.plot(v.to_numpy(), np.arange(1, v.size + 1) / v.size, color=c,
            linewidth=1.9, label=f"{kind} (n={v.size} models)")
ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
ax.set_xlabel("between-well / within-well movie distance")
ax.set_ylabel("cumulative fraction of models")
ax.set_title("Model-wise between-well distance ratio, by pair kind", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(fd / "t10_ratio_ecdf_by_kind.png", bbox_inches="tight", dpi=140)
plt.close(fig)

# movie-level density and retention strips
for col, lab, fn in [("detections_per_frame_per_1000um2",
                      "detections per frame per 1000 um2", "t10_density_strip.png"),
                     ("retention_rate", "cleaning retention rate",
                      "t10_retention_strip.png"),
                     ("median_n_spots_retained", "median detections per retained track",
                      "t10_nspots_strip.png"),
                     ("tracks_per_1000_detections", "tracks per 1000 detections",
                      "t10_fragmentation_strip.png")]:
    S = MV.reset_index()
    order = [w for p in PAIRS for w in (p["a"], p["b"])]
    order = list(dict.fromkeys(order))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    rng = np.random.default_rng(0)
    for i, wname in enumerate(order):
        s = S[S.well_id == wname]
        y = pd.to_numeric(s[col], errors="coerce").to_numpy(float)
        x = np.full(y.shape, i, float) + rng.uniform(-.16, .16, y.size)
        ax.scatter(x, y, s=30, alpha=.85, edgecolor="white", linewidth=.5,
                   color="#2f6fb3" if "D1" in wname else "#c8651a")
        if np.isfinite(y).any():
            ax.hlines(np.nanmedian(y), i - .3, i + .3, color="black", linewidth=1.7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([w.replace("Calu3_", "") for w in order], rotation=60,
                       fontsize=7)
    ax.set_ylabel(lab)
    ax.set_title(f"{lab} - t0 movies at the shared acquisition setting", fontsize=10)
    fig.tight_layout()
    fig.savefig(fd / fn, bbox_inches="tight", dpi=140)
    plt.close(fig)

# stacked final-state occupancy per well
occ = MV.groupby("well_id")[[f"final_frac_{s}" for s in W.STATES]].mean()
occ = occ.reindex([w for w in order if w in occ.index])
occ.columns = W.STATES
plots.stacked_states(occ, fd / "t10_final_occupancy_by_well.png",
                     "Final DC-MSS occupancy per well (t0, shared setting)",
                     order=W.STATES)

pr.step("summary tables and figures")
pr.finish(str(OUT / "tables") + " ; " + str(fd))
