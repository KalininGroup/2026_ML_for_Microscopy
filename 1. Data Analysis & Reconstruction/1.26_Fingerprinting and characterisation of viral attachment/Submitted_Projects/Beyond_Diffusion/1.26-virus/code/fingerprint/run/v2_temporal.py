"""Task 2 - duration-controlled temporal complexity.

Question: do SARS-CoV-2 trajectories show more detectable temporal
heterogeneity than NL63 independently of observation duration?

A particle observed for longer has more opportunity to switch state, so the
pooled multi-state fraction can differ between conditions merely because their
observation-duration distributions differ.  This script therefore

  1. verifies the pooled fractions from the ELIGIBLE-population metadata (not
     a model-specific denominator);
  2. summarises six temporal metrics per movie, well and condition
     (equal-well weighting is the primary biological summary);
  3. repeats the comparison inside observation-duration strata;
  4. direct-standardises every well to a common duration distribution, using
     only strata supported by all wells of the compared pair, and reports the
     excluded fraction;
  5. repeats it on the FIRST 1 s / 2 s of sufficiently long trajectories, from
     the existing segments (no DC-MSS re-run, no interpolation).

Individual trajectories are never treated as independent replicates; the
replicate unit is the well.  "Duration" is observation duration, not the
lifetime of an attachment event.
"""
from __future__ import annotations

import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from final import common as C
from vfpfull.ckpt import Progress

TAB = C.OUT / "tables"
LOG = C.OUT / "logs" / "v2_temporal.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Final 2 - duration-controlled temporal complexity", 6, LOG)
t0 = time.time()

MIN_N = 15          # trajectories per well per stratum
METRICS = ["multistate", "switching_rate_per_s", "n_distinct_states",
           "n_transitions", "toward_immobile_any", "away_immobile_any"]
POPS = ["P1_Calu3_D1_S24", "P2_Calu3_D1_S24_t0", "P4a_Calu3_D2_S24",
        "P5_LLC_D1_S20_t0", "P5b_LLC_D1_S20", "P3_Calu3_D2_all_settings"]
ORDER = ["Wuhan", "Omicron", "NL63_active", "NL63_inactive"]

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
for m in ("toward_immobile_any", "away_immobile_any", "multistate"):
    DF[m] = DF[m].astype(float)
pr.note(f"eligible population: {len(DF):,} trajectories; "
        f"{DF.well_id.nunique()} wells; {DF.movie_id.nunique()} movies")

# ------------------------------------------------------------ 1. verification
rows = []
for pk in POPS:
    d = DF[C.pop_mask(DF, pk)]
    if d.empty:
        continue
    for grp, g in d.groupby("group"):
        wt = g.groupby("well_id").multistate.mean()
        rows.append({"population": pk, "condition": grp,
                     "n_trajectories": len(g),
                     "n_multistate": int(g.multistate.sum()),
                     "pooled_multistate_fraction": g.multistate.mean(),
                     "equal_well_multistate_fraction": wt.mean(),
                     "well_values": ";".join(f"{x:.4f}" for x in wt),
                     "n_wells": g.well_id.nunique(),
                     "n_movies": g.movie_id.nunique(),
                     "median_duration_s": g.duration_s.median(),
                     "frac_duration_ge_2s": float((g.duration_s >= 2).mean())})
VER = pd.DataFrame(rows)
VER.to_csv(TAB / "t2_verified_multistate_fractions.csv", index=False)

QUOTED = {("P1_Calu3_D1_S24", "Wuhan"): 17.08, ("P1_Calu3_D1_S24", "Omicron"): 18.53,
          ("P1_Calu3_D1_S24", "NL63_active"): 9.19,
          ("P1_Calu3_D1_S24", "NL63_inactive"): 12.56,
          ("P4a_Calu3_D2_S24", "Wuhan"): 29.96,
          ("P4a_Calu3_D2_S24", "NL63_inactive"): 9.85,
          ("P4a_Calu3_D2_S24", "NL63_active"): 10.31,
          ("P5_LLC_D1_S20_t0", "Wuhan"): 23.36,
          ("P5_LLC_D1_S20_t0", "NL63_active"): 7.19,
          ("P5_LLC_D1_S20_t0", "NL63_inactive"): 6.60}
VER["quoted_pooled_pct"] = [QUOTED.get((p, c), np.nan)
                            for p, c in zip(VER.population, VER.condition)]
VER["pooled_pct_verified"] = VER.pooled_multistate_fraction * 100
VER["abs_diff_from_quoted_pp"] = (VER.pooled_pct_verified
                                  - VER.quoted_pooled_pct).abs()
VER.to_csv(TAB / "t2_verified_multistate_fractions.csv", index=False)
pr.note("\n1. POOLED MULTI-STATE FRACTIONS FROM THE ELIGIBLE-POPULATION "
        "METADATA\n"
        + VER[["population", "condition", "n_trajectories", "n_wells",
               "pooled_pct_verified", "quoted_pooled_pct",
               "abs_diff_from_quoted_pp", "equal_well_multistate_fraction",
               "median_duration_s", "frac_duration_ge_2s"]]
        .round(3).to_string(index=False))
pr.step("verification")

# ----------------------------------------------- 2. metrics by movie/well/cond
def summarise(d, level):
    g = d.groupby(level, observed=True)
    out = g[METRICS].mean()
    out["n_traj"] = g.size()
    out["median_duration_s"] = g.duration_s.median()
    return out.reset_index()

MOV, WEL, CON = [], [], []
for pk in POPS:
    d = DF[C.pop_mask(DF, pk)]
    if d.empty:
        continue
    m = summarise(d, ["movie_id", "well_id", "group"]); m.insert(0, "population", pk)
    w = summarise(d, ["well_id", "group"]);            w.insert(0, "population", pk)
    MOV.append(m); WEL.append(w)
    wt = w.copy()
    wt["n_movies"] = d.groupby("well_id").movie_id.nunique().reindex(wt.well_id).to_numpy()
    c = C.equal_well(wt, METRICS); c.insert(0, "population", pk)
    # trajectory-weighted pooled value alongside, kept separate
    pooled = d.groupby("group")[METRICS].mean().add_suffix("__pooled").reset_index()
    CON.append(c.merge(pooled, on="group"))
pd.concat(MOV).to_csv(TAB / "t2_metrics_by_movie.csv", index=False)
WELT = pd.concat(WEL); WELT.to_csv(TAB / "t2_metrics_by_well.csv", index=False)
CONT = pd.concat(CON); CONT.to_csv(TAB / "t2_metrics_by_condition.csv", index=False)
pr.note("\n2. UNCONTROLLED EQUAL-WELL METRICS, PRIMARY POPULATIONS\n"
        + CONT[CONT.population.isin(POPS[:4])][
            ["population", "group", "n_wells", "multistate__eqwell",
             "switching_rate_per_s__eqwell", "n_distinct_states__eqwell",
             "toward_immobile_any__eqwell", "away_immobile_any__eqwell"]]
        .round(4).to_string(index=False))
pr.step("movie/well/condition metrics")

# ------------------------------------------------------- 3. duration strata
def pairs_in(d):
    present = [g for g in ORDER if g in set(d.group)]
    return list(combinations(present, 2))


strat_rows, support_rows, contr_rows = [], [], []
for pk in POPS:
    d = DF[C.pop_mask(DF, pk)]
    if d.empty:
        continue
    cell = (d.groupby(["well_id", "group", "dur_bin"], observed=True)
            .agg(n_traj=("multistate", "size"),
                 **{m: (m, "mean") for m in METRICS}).reset_index())
    cell["population"] = pk
    cell["supported"] = cell.n_traj >= MIN_N
    support_rows.append(cell)
    for stratum, sc in cell[cell.supported].groupby("dur_bin", observed=True):
        for a, b in pairs_in(d):
            for m in METRICS:
                r = C.pair_contrast(sc, a, b, m)
                if r["available"]:
                    contr_rows.append({"population": pk, "dur_bin": stratum,
                                       "metric": m, **r})
SUP = pd.concat(support_rows); SUP.to_csv(TAB / "t2_duration_cell_support.csv", index=False)
STR = pd.DataFrame(contr_rows); STR.to_csv(TAB / "t2_stratified_contrasts.csv", index=False)

ms = STR[(STR.metric == "multistate")
         & STR.population.isin(["P1_Calu3_D1_S24", "P4a_Calu3_D2_S24",
                                "P5_LLC_D1_S20_t0"])]
pr.note("\n3. MULTI-STATE FRACTION WITHIN OBSERVATION-DURATION STRATA "
        "(signed difference a-b, percentage points; one-sided pairs only "
        "shown if both conditions have supported wells)\n"
        + ms[ms.a.isin(["Wuhan", "Omicron"]) & ms.b.isin(["NL63_active", "NL63_inactive"])]
        .assign(diff_pp=lambda x: x["diff"] * 100)
        [["population", "dur_bin", "a", "b", "diff_pp", "n_wells_a", "n_wells_b",
          "complete_well_separation", "single_well_one_side"]]
        .round(2).to_string(index=False))
pr.step("duration strata")

# ------------------------------------------------ 4. direct standardisation
std_rows, excl_rows = [], []
for pk in POPS:
    d = DF[C.pop_mask(DF, pk)]
    if d.empty:
        continue
    cell = SUP[SUP.population == pk]
    for a, b in pairs_in(d):
        wells = d[d.group.isin([a, b])].well_id.unique()
        cc = cell[cell.well_id.isin(wells)]
        # strata where EVERY well of the pair reaches the support threshold
        ok = (cc.groupby("dur_bin", observed=True)
              .apply(lambda x: (x.n_traj >= MIN_N).all()
                     and x.well_id.nunique() == len(wells)))
        keep = [s for s in C.DUR_LABELS if s in ok.index and bool(ok[s])]
        dd = d[d.group.isin([a, b])]
        for g_ in (a, b):
            gg = dd[dd.group == g_]
            excl_rows.append({"population": pk, "pair": f"{a} vs {b}",
                              "condition": g_, "strata_used": ";".join(keep),
                              "n_strata_used": len(keep),
                              "excluded_fraction": float(
                                  (~gg.dur_bin.astype(str).isin(keep)).mean())})
        if not keep:
            continue
        # reference = pooled duration distribution of the pair over used strata
        ref = (dd[dd.dur_bin.astype(str).isin(keep)].dur_bin.astype(str)
               .value_counts(normalize=True))
        for m in METRICS:
            piv = cc[cc.dur_bin.astype(str).isin(keep)].pivot_table(
                index=["well_id", "group"], columns="dur_bin", values=m,
                observed=True)
            piv.columns = [str(c) for c in piv.columns]
            wv = (piv[[k for k in keep]] * ref.reindex(keep).to_numpy()).sum(axis=1)
            wt = wv.rename("v").reset_index().rename(columns={"v": m})
            wt["n_traj"] = 1
            r = C.pair_contrast(wt, a, b, m)
            if r["available"]:
                std_rows.append({"population": pk, "metric": m,
                                 "strata_used": ";".join(keep), **r})
STD = pd.DataFrame(std_rows); STD.to_csv(TAB / "t2_standardised_contrasts.csv", index=False)
EXC = pd.DataFrame(excl_rows); EXC.to_csv(TAB / "t2_standardised_excluded_fraction.csv", index=False)

# raw (uncontrolled) equal-well contrasts for comparison with the standardised
raw_rows = []
for pk in POPS:
    d = DF[C.pop_mask(DF, pk)]
    if d.empty:
        continue
    w = WELT[WELT.population == pk]
    for a, b in pairs_in(d):
        for m in METRICS:
            r = C.pair_contrast(w, a, b, m)
            if r["available"]:
                raw_rows.append({"population": pk, "metric": m, **r})
RAW = pd.DataFrame(raw_rows); RAW.to_csv(TAB / "t2_raw_contrasts.csv", index=False)

cmpm = RAW[RAW.metric == "multistate"].merge(
    STD[STD.metric == "multistate"], on=["population", "a", "b"], how="inner",
    suffixes=("_raw", "_std"))
cmpm["raw_pp"] = cmpm.diff_raw * 100
cmpm["standardised_pp"] = cmpm.diff_std * 100
pr.note("\n4. RAW versus DURATION-STANDARDISED multi-state contrast "
        "(equal-well, percentage points)\n"
        + cmpm[cmpm.a.isin(["Wuhan", "Omicron"]) & cmpm.b.isin(["NL63_active", "NL63_inactive"])]
        [["population", "a", "b", "raw_pp", "standardised_pp",
          "complete_well_separation_raw", "complete_well_separation_std",
          "n_wells_a_std", "n_wells_b_std", "strata_used"]]
        .round(2).to_string(index=False))
pr.note("\nexcluded fraction of trajectories (strata unsupported by the pair):\n"
        + EXC[EXC.population.isin(POPS[:4])].round(3).to_string(index=False))
pr.step("direct standardisation")

# ----------------------------------------------------- 5. fixed-window check
SEG = pd.read_parquet(C.CLEANED / "datasets" / "all" / "segments.parquet",
                      columns=["track_id", "start_frame", "end_frame",
                               "frame_interval_s", "class_final", "seg_idx"])
fw_rows = []
for W, MINOV in ((1.0, 0.1), (2.0, 0.1), (2.0, 0.2)):
    sel = DF[(DF.duration_s >= W)
             & DF.index.isin(SEG.track_id.unique())]
    ids = set(sel.index)
    S = SEG[SEG.track_id.isin(ids)].sort_values(["track_id", "seg_idx"])
    f0 = S.groupby("track_id").start_frame.transform("min")
    S["rs"] = (S.start_frame - f0) * S.frame_interval_s
    S["re"] = (S.end_frame - f0) * S.frame_interval_s
    S["ov"] = np.minimum(S.re, W) - np.maximum(S.rs, 0.0)
    S = S[S.ov >= MINOV]
    res = {}
    for tid, g in S.groupby("track_id", sort=False):
        cls = g.class_final.tolist()
        runs = [cls[0]] + [c for p, c in zip(cls, cls[1:]) if c != p]
        tow = sum(1 for p, c in zip(runs, runs[1:]) if c == "immobile" and p != "immobile")
        awy = sum(1 for p, c in zip(runs, runs[1:]) if p == "immobile" and c != "immobile")
        res[tid] = (len(set(runs)), len(runs) - 1, tow, awy)
    R = pd.DataFrame.from_dict(res, orient="index",
                               columns=["nd", "ntr", "tow", "awy"])
    X = sel.join(R, how="inner")
    X["fw_multistate"] = (X.nd >= 2).astype(float)
    X["fw_transitions"] = X.ntr.astype(float)
    X["fw_toward"] = (X.tow >= 1).astype(float)
    X["fw_away"] = (X.awy >= 1).astype(float)
    X["fw_switch_rate"] = X.ntr / W
    for pk in POPS:
        d = X[C.pop_mask(X, pk)]
        if d.empty:
            continue
        w = d.groupby(["well_id", "group"], observed=True).agg(
            n_traj=("fw_multistate", "size"), fw_multistate=("fw_multistate", "mean"),
            fw_transitions=("fw_transitions", "mean"),
            fw_toward=("fw_toward", "mean"), fw_away=("fw_away", "mean"),
            fw_switch_rate=("fw_switch_rate", "mean")).reset_index()
        w = w[w.n_traj >= MIN_N]
        for a, b in pairs_in(d):
            for m in ("fw_multistate", "fw_transitions", "fw_toward", "fw_away",
                      "fw_switch_rate"):
                r = C.pair_contrast(w, a, b, m)
                if r["available"]:
                    fw_rows.append({"population": pk, "window_s": W,
                                    "min_overlap_s": MINOV, "metric": m,
                                    "n_traj_a": int(d[d.group == a].shape[0]),
                                    "n_traj_b": int(d[d.group == b].shape[0]),
                                    **r})
FW = pd.DataFrame(fw_rows); FW.to_csv(TAB / "t2_fixed_window_contrasts.csv", index=False)
pr.note("\n5. FIXED-OBSERVATION-WINDOW CHECK (first W s of trajectories lasting "
        ">= W s; multi-state = >=2 states with >=0.1 s overlap inside the window)\n"
        + FW[(FW.metric == "fw_multistate") & (FW.min_overlap_s == 0.1)
             & FW.a.isin(["Wuhan", "Omicron"]) & FW.b.isin(["NL63_active", "NL63_inactive"])
             & FW.population.isin(POPS[:4])]
        .assign(diff_pp=lambda x: x["diff"] * 100)
        [["population", "window_s", "a", "b", "diff_pp", "n_wells_a", "n_wells_b",
          "complete_well_separation", "n_traj_a", "n_traj_b"]]
        .round(2).to_string(index=False))
pr.step("fixed window")

pr.note(f"\ntotal {(time.time()-t0)/60:.1f} min")
pr.finish(str(TAB))
