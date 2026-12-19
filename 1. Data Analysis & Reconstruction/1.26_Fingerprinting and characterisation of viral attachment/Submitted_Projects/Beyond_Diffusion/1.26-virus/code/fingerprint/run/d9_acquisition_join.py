"""Task 9/9 - acquisition-aware repeatability and separation metrics for all
330 existing models.

Joins the acquisition-setting information recovered in Task 8 onto every saved
partition and recomputes, per condition:

  * D1 vs D2 distances under three matching regimes
  * within-condition and between-condition distances at comparable settings
  * acquisition sensitivity from the within-D1 Wuhan contrast

Nothing is refitted. Descriptors are unchanged. No batch correction is applied.
No movie is excluded from any dataset - restrictions exist only inside this
script's comparison definitions.

TERMINOLOGY
  The acquisition SETTING is keyed on the recorded frame interval, which is
  exact metadata. The physical extent of the field of view attached to each
  setting is INFERRED from the spread of detections (Task 8) and has not been
  independently verified against microscope records; it is reported as an
  inferred extent, never as a measured calibration.

  A comparison whose two sides share no acquisition setting is labelled
  "fully confounded". Such a comparison is NOT described as an acquisition
  effect: day and setting are inseparable in it, and either or both may be
  responsible.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx.config import FULL_OUT, OUT, P, ensure_out
from vfpfull.ckpt import Progress

ensure_out()
LOG = OUT / "logs" / "task9_acquisition_join.txt"
LOG.write_text("", encoding="utf-8")

# ----------------------------------------------------------- acquisition key
ACQ = pd.read_csv(OUT / "tables" / "t8_movie_acquisition_all.csv")
SETTING_OF_RATE = {19.9: "S20", 20.0: "S20", 23.8: "S24", 23.9: "S24",
                   33.1: "S33", 49.8: "S50"}
ACQ["setting"] = ACQ.frame_interval_nominal_ms.map(SETTING_OF_RATE).fillna("unknown")
INFERRED_EXTENT = {"S20": 128.920, "S24": 141.696, "S33": 196.468,
                   "S50": 128.920, "unknown": np.nan}
SETTING_LABEL = {
    "S20": "S20: ~20.0 ms, 2993 frames, inferred extent ~128.9 um",
    "S24": "S24: ~23.9 ms, 2508 frames, inferred extent ~141.7 um",
    "S33": "S33: 33.1 ms, 1809 frames, inferred extent ~196.5 um",
    "S50": "S50: 49.8 ms, 50 ms exposure, inferred extent ~128.9 um",
    "unknown": "unknown (frame interval invalid in the export)"}

# ----------------------------------------------------------------- metadata
META = pd.read_parquet(FULL_OUT / "features" / "trajectory_metadata.parquet")
META = META.join(ACQ.set_index("movie_id")[["setting"]], on="movie_id")
META["setting"] = META.setting.fillna("unknown")
META["day"] = META.replicate.astype(str)
META["inoculum"] = META.inoculum_uL.astype(str)
META["stratum"] = META.setting + "|" + META.inoculum + "|" + META.acq_window.astype(str)

CONDS = sorted(META.cell_condition.astype(str).unique())
CALU_CONDS = [c for c in CONDS if c.startswith("Calu")]

MASTER_CANDIDATES = [FULL_OUT / "clustering" / "ALL_MODELS_comparison_refreshed.csv",
                     FULL_OUT / "clustering" / "ALL_MODELS_comparison.csv"]
MASTER_PATH = max([p for p in MASTER_CANDIDATES if p.exists()],
                  key=lambda p: p.stat().st_mtime)
MASTER = pd.read_csv(MASTER_PATH)

pr = Progress("Task 9/9 - acquisition-aware model metrics", len(MASTER) + 6, LOG)
pr.note(f"model table: {MASTER_PATH.name} ({len(MASTER)} models)")
pr.note("\nacquisition settings (frame interval is exact metadata; the field "
        "extent is INFERRED from detections and not independently verified):")
for k in ["S20", "S24", "S33", "S50"]:
    n = int((ACQ.setting == k).sum())
    if n:
        pr.note(f"  {SETTING_LABEL[k]}  -  {n} movies")

pr.note("\nsetting composition per condition and day (movies):\n"
        + pd.crosstab([META.cell_condition.astype(str), META.day],
                      META.setting).to_string())


# ====================================================================== maths
def js_matrix(Pm: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon distance between the rows of a profile matrix."""
    Pm = np.asarray(Pm, float)
    A = Pm[:, None, :]
    B = Pm[None, :, :]
    Mid = 0.5 * (A + B)
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = np.where(A > 0, A * (np.log2(A) - np.log2(Mid)), 0.0)
        tb = np.where(B > 0, B * (np.log2(B) - np.log2(Mid)), 0.0)
    jsd = 0.5 * ta.sum(-1) + 0.5 * tb.sum(-1)
    return np.sqrt(np.clip(jsd, 0.0, None))


def profiles(df: pd.DataFrame, key: str, cats: list):
    """Prevalence profile per level of `key`, plus trajectory counts."""
    idx = pd.Categorical(df[key])
    lab = pd.Categorical(df["_lab"], categories=cats)
    tab = pd.crosstab(idx, lab, dropna=False)
    tab = tab.reindex(columns=cats, fill_value=0)
    n = tab.sum(axis=1)
    Pm = tab.to_numpy(float)
    keep = n.to_numpy() > 0
    return list(np.array(tab.index)[keep]), Pm[keep] / n.to_numpy()[keep, None], \
        n.to_numpy()[keep]


def block_median(Jm, ia, ib, cross: bool):
    """Median distance between two index sets (cross) or inside one (within)."""
    if cross:
        if not len(ia) or not len(ib):
            return np.nan, 0
        sub = Jm[np.ix_(ia, ib)].ravel()
    else:
        if len(ia) < 2:
            return np.nan, 0
        sub = Jm[np.ix_(ia, ia)][np.triu_indices(len(ia), 1)]
    sub = sub[np.isfinite(sub)]
    return (float(np.median(sub)), int(sub.size)) if sub.size else (np.nan, 0)


MIN_MOVIES = 3
MIN_TRAJ = 50


def compare(dfA, dfB, cats, label, extra=None):
    """All distance measures for one A-versus-B comparison.

    Movie-level and well-level aggregation are computed separately and are
    never mixed. Unavailable quantities are NaN, never zero.
    """
    out = {"comparison": label, **(extra or {})}
    out["n_traj_A"] = int(len(dfA))
    out["n_traj_B"] = int(len(dfB))
    out["n_movies_A"] = int(dfA.movie_id.nunique()) if len(dfA) else 0
    out["n_movies_B"] = int(dfB.movie_id.nunique()) if len(dfB) else 0
    out["n_wells_A"] = int(dfA.well_id.nunique()) if len(dfA) else 0
    out["n_wells_B"] = int(dfB.well_id.nunique()) if len(dfB) else 0
    out["settings_A"] = "+".join(sorted(set(dfA.setting))) if len(dfA) else ""
    out["settings_B"] = "+".join(sorted(set(dfB.setting))) if len(dfB) else ""
    shared = sorted(set(dfA.setting) & set(dfB.setting)) if len(dfA) and len(dfB) else []
    out["shared_settings"] = "+".join(shared)
    out["fully_confounded_with_setting"] = bool(
        len(dfA) and len(dfB) and not shared)
    out["sufficient_support"] = bool(
        out["n_movies_A"] >= MIN_MOVIES and out["n_movies_B"] >= MIN_MOVIES
        and out["n_traj_A"] >= MIN_TRAJ and out["n_traj_B"] >= MIN_TRAJ)

    for k in ["js_movie_between", "js_movie_within_well",
              "js_movie_within_group_between_well", "ratio_movie_between_over_within",
              "js_well_between", "js_well_within_group",
              "ratio_well_between_over_within", "js_well_centroid",
              "n_pairs_movie_between", "n_pairs_movie_within_well",
              "n_pairs_well_between"]:
        out[k] = np.nan
    if not len(dfA) or not len(dfB):
        return out

    both = pd.concat([dfA.assign(_g="A"), dfB.assign(_g="B")])

    # ---------------- movie level
    ids, Pm, _n = profiles(both, "movie_id", cats)
    if len(ids) >= 2:
        Jm = js_matrix(Pm)
        pos = {m: i for i, m in enumerate(ids)}
        ia = [pos[m] for m in dfA.movie_id.unique() if m in pos]
        ib = [pos[m] for m in dfB.movie_id.unique() if m in pos]
        v, n = block_median(Jm, ia, ib, True)
        out["js_movie_between"], out["n_pairs_movie_between"] = v, n
        wof = both.groupby("movie_id").well_id.first()
        wvals, nw = [], 0
        for _w, g in wof.groupby(wof.to_numpy()):
            idxs = [pos[m] for m in g.index if m in pos]
            if len(idxs) >= 2:
                sub = Jm[np.ix_(idxs, idxs)][np.triu_indices(len(idxs), 1)]
                wvals.append(sub[np.isfinite(sub)])
        if wvals:
            allw = np.concatenate(wvals)
            out["js_movie_within_well"] = float(np.median(allw))
            out["n_pairs_movie_within_well"] = int(allw.size)
        # same group, different well
        gvals = []
        for grp_ids in (ia, ib):
            if len(grp_ids) < 2:
                continue
            wl = [wof[ids[i]] for i in grp_ids]
            for x in range(len(grp_ids)):
                for y in range(x + 1, len(grp_ids)):
                    if wl[x] != wl[y]:
                        gvals.append(Jm[grp_ids[x], grp_ids[y]])
        gvals = [v for v in gvals if np.isfinite(v)]
        if gvals:
            out["js_movie_within_group_between_well"] = float(np.median(gvals))
        if np.isfinite(out["js_movie_within_well"]) and out["js_movie_within_well"] > 0:
            out["ratio_movie_between_over_within"] = \
                out["js_movie_between"] / out["js_movie_within_well"]

    # ---------------- well level (kept strictly separate)
    # If the two sides share wells, the well is not a unit that separates
    # them (this is the case for the within-well acquisition contrast). The
    # well-level measures are then undefined and stay NaN - they are never
    # reported as zero variability.
    overlap_wells = sorted(set(dfA.well_id) & set(dfB.well_id))
    out["well_level_defined"] = not overlap_wells
    out["shared_wells"] = "+".join(overlap_wells)
    wids, Pw, _nw = profiles(both, "well_id", cats)
    if len(wids) >= 2 and not overlap_wells:
        Jw = js_matrix(Pw)
        posw = {w: i for i, w in enumerate(wids)}
        wa = [posw[w] for w in dfA.well_id.unique() if w in posw]
        wb = [posw[w] for w in dfB.well_id.unique() if w in posw]
        v, n = block_median(Jw, wa, wb, True)
        out["js_well_between"], out["n_pairs_well_between"] = v, n
        inner = []
        for grp in (wa, wb):
            val, _ = block_median(Jw, grp, grp, False)
            if np.isfinite(val):
                inner.append(val)
        if inner:
            out["js_well_within_group"] = float(np.mean(inner))
            if out["js_well_within_group"] > 0:
                out["ratio_well_between_over_within"] = \
                    out["js_well_between"] / out["js_well_within_group"]
        if wa and wb:
            ca = Pw[wa].mean(axis=0)
            cb = Pw[wb].mean(axis=0)
            out["js_well_centroid"] = float(js_matrix(np.vstack([ca, cb]))[0, 1])
    return out


def shared_strata(dfA, dfB, col):
    s = set(dfA[col]) & set(dfB[col])
    return dfA[dfA[col].isin(s)], dfB[dfB[col].isin(s)], sorted(s)


# ==================================================================== models
GL = FULL_OUT / "clustering" / "labels"
MS = FULL_OUT / "multistate" / "labels"

WU = "Calu-3 | SARS-CoV-2 | Wuhan (ancestral) | na"
OM = "Calu-3 | SARS-CoV-2 | Omicron BA.1 | na"
NLI = "Calu-3 | NL63 | NL63 | inactive"

EXPORT_ONLY = "--export-only" in sys.argv

rows, acq_rows = [], []
for r in (MASTER.itertuples(index=False) if not EXPORT_ONLY else []):
    key, analysis = r.model_id, r.analysis
    lp = (MS if analysis == "multi_state" else GL) / f"{key}.parquet"
    if not lp.exists():
        pr.step(key, extra="no saved labels")
        continue
    lab = pd.read_parquet(lp)["cluster"]
    D = META.loc[META.index.intersection(lab.index)].copy()
    D["_lab"] = lab.reindex(D.index).astype(str)
    D = D[D._lab.notna()]
    cats = sorted(D._lab.unique())
    base = {"model_id": key, "analysis": analysis,
            "representation": getattr(r, "representation", None),
            "algorithm": getattr(r, "algorithm", None),
            "k": getattr(r, "k", None), "n_clusters": getattr(r, "n_clusters", None),
            "n_categories": len(cats)}

    # ---- (1-2) per-condition D1 vs D2 under three regimes
    for cond in CALU_CONDS:
        C = D[D.cell_condition.astype(str) == cond]
        A0, B0 = C[C.day == "D1"], C[C.day == "D2"]
        rows.append({**base, **compare(A0, B0, cats, "D1_vs_D2", extra={
            "condition": cond, "regime": "all_movies", "scope": "within_condition"})})
        for regime, col_, in (("common_setting", "setting"),
                              ("common_setting_inoculum_window", "stratum")):
            A1, B1, sh = shared_strata(A0, B0, col_)
            res = compare(A1, B1, cats, "D1_vs_D2", extra={
                "condition": cond, "regime": regime,
                "scope": "within_condition", "strata_used": "+".join(sh)})
            # the restriction empties both sides when nothing is shared, so
            # the confounding verdict is taken from the UNRESTRICTED groups
            res["fully_confounded_with_setting"] = bool(
                len(A0) and len(B0) and not set(A0.setting) & set(B0.setting))
            res["n_movies_A_unrestricted"] = int(A0.movie_id.nunique())
            res["n_movies_B_unrestricted"] = int(B0.movie_id.nunique())
            rows.append({**base, **res})

    # ---- (3) the three focus comparisons
    w4a = D[(D.well_id == "Calu3_D1_W4")]
    w4b = D[(D.well_id == "Calu3_D2_W4")]
    rows.append({**base, **compare(w4a, w4b, cats, "NL63inactive_W4_D1_vs_D2",
                                   extra={"condition": NLI, "regime": "well_pair",
                                          "scope": "focus"})})
    wu = D[(D.cell_condition.astype(str) == WU) & (D.setting == "S24")
           & D.well_id.str.contains("_W1|_W2")]
    rows.append({**base, **compare(wu[wu.day == "D1"], wu[wu.day == "D2"], cats,
                                   "Wuhan_W1W2_S24_D1_vs_D2",
                                   extra={"condition": WU, "regime": "common_setting",
                                          "scope": "focus", "strata_used": "S24"})})
    d1 = D[(D.day == "D1") & (D.setting == "S24")]
    rows.append({**base, **compare(d1[d1.cell_condition.astype(str) == WU],
                                   d1[d1.cell_condition.astype(str) == OM], cats,
                                   "Wuhan_vs_Omicron_withinD1_S24",
                                   extra={"condition": "Wuhan vs Omicron",
                                          "regime": "common_setting",
                                          "scope": "between_condition",
                                          "strata_used": "S24"})})

    # ---- (4) between-condition distances at comparable settings
    for i in range(len(CONDS)):
        for j in range(i + 1, len(CONDS)):
            ca, cb = CONDS[i], CONDS[j]
            A0 = D[D.cell_condition.astype(str) == ca]
            B0 = D[D.cell_condition.astype(str) == cb]
            A1, B1, sh = shared_strata(A0, B0, "setting")
            res = compare(A1, B1, cats, "between_condition",
                          extra={"condition": f"{ca} VS {cb}",
                                 "regime": "common_setting",
                                 "scope": "between_condition",
                                 "strata_used": "+".join(sh)})
            res["fully_confounded_with_setting"] = bool(
                len(A0) and len(B0) and not sh)
            res["n_movies_A_unrestricted"] = int(A0.movie_id.nunique())
            res["n_movies_B_unrestricted"] = int(B0.movie_id.nunique())
            rows.append({**base, **res})

    # ---- (6) acquisition sensitivity: within-D1 Wuhan, S33 versus S24
    WUD1 = D[(D.cell_condition.astype(str) == WU) & (D.day == "D1")]
    for scope_name, sub in [("Calu3_D1_W1", WUD1[WUD1.well_id == "Calu3_D1_W1"]),
                            ("Calu3_D1_W2", WUD1[WUD1.well_id == "Calu3_D1_W2"]),
                            ("pooled_W1_W2", WUD1)]:
        a = sub[sub.setting == "S33"]
        b = sub[sub.setting == "S24"]
        res = compare(a, b, cats, "acquisition_S33_vs_S24",
                      extra={"condition": WU, "regime": "within_D1_same_well",
                             "scope": scope_name})
        rows.append({**base, **res})
        acq_rows.append({**base, "scope": scope_name,
                         **{k: res[k] for k in
                            ("n_traj_A", "n_traj_B", "n_movies_A", "n_movies_B",
                             "n_wells_A", "n_wells_B", "sufficient_support",
                             "js_movie_between", "js_movie_within_well",
                             "ratio_movie_between_over_within",
                             "js_well_centroid")}})
    pr.step(key, extra=f"{len(cats)} clusters")

if EXPORT_ONLY:
    # reuse the distances already computed; nothing is recalculated
    R = pd.read_csv(OUT / "tables" / "t9_acquisition_aware_distances.csv")
    A = pd.read_csv(OUT / "tables" / "t9_acquisition_sensitivity_by_model.csv")
    pr.note("--export-only: reusing the saved distance tables")
else:
    R = pd.DataFrame(rows)
    R.to_csv(P("tables", "t9_acquisition_aware_distances.csv"), index=False)
    A = pd.DataFrame(acq_rows)
    A.to_csv(P("tables", "t9_acquisition_sensitivity_by_model.csv"), index=False)
pr.note(f"\nlong results table: {R.shape[0]} rows x {R.shape[1]} columns")
pr.step("long tables written")

# =============================================================== summaries
sup = R[(R.scope == "within_condition") & R.sufficient_support]
pr.note("\nmedian over models of the D1-vs-D2 distance, by condition and "
        "regime (movie level, sufficient support only):\n"
        + sup.pivot_table(index="condition", columns="regime",
                          values="js_movie_between", aggfunc="median")
        .round(4).to_string())
pr.note("\nsame, ratio to the within-well reference:\n"
        + sup.pivot_table(index="condition", columns="regime",
                          values="ratio_movie_between_over_within",
                          aggfunc="median").round(4).to_string())
pr.note("\nsame, WELL level (kept separate from movie level):\n"
        + sup.pivot_table(index="condition", columns="regime",
                          values="js_well_centroid", aggfunc="median")
        .round(4).to_string())

conf = (R[R.scope == "within_condition"]
        .groupby(["condition", "regime"])
        .agg(n_models=("model_id", "nunique"),
             n_fully_confounded=("fully_confounded_with_setting", "sum"),
             n_insufficient=("sufficient_support", lambda s: int((~s).sum())),
             median_movies_A=("n_movies_A", "median"),
             median_movies_B=("n_movies_B", "median")).reset_index())
conf.to_csv(P("tables", "t9_support_summary.csv"), index=False)
pr.note("\nsupport and confounding per condition and regime:\n"
        + conf.to_string(index=False))
pr.step("condition summaries")

foc = R[R.scope == "focus"]
pr.note("\nFOCUS COMPARISONS, median over models (sufficient support only):\n"
        + foc[foc.sufficient_support].groupby("comparison")
        .agg(n_models=("model_id", "nunique"),
             movies_A=("n_movies_A", "median"), movies_B=("n_movies_B", "median"),
             traj_A=("n_traj_A", "median"), traj_B=("n_traj_B", "median"),
             js_movie=("js_movie_between", "median"),
             js_movie_within_well=("js_movie_within_well", "median"),
             ratio_movie=("ratio_movie_between_over_within", "median"),
             js_well_centroid=("js_well_centroid", "median")).round(4).to_string())
ins = foc[~foc.sufficient_support].groupby("comparison").model_id.nunique()
if len(ins):
    pr.note("\nmodels with INSUFFICIENT support in the focus comparisons "
            "(reported as NaN, never as zero):\n" + ins.to_string())
pr.step("focus comparisons")

pr.note("\nACQUISITION SENSITIVITY (within-D1 Wuhan, setting S33 vs S24), "
        "median over models:\n"
        + A.groupby(["analysis", "scope"])
        .agg(n_models=("model_id", "nunique"),
             n_sufficient=("sufficient_support", "sum"),
             js_movie=("js_movie_between", "median"),
             js_within_well=("js_movie_within_well", "median"),
             ratio=("ratio_movie_between_over_within", "median"),
             js_well_centroid=("js_well_centroid", "median")).round(4).to_string())
pr.step("acquisition sensitivity")

# ====================================================== consolidated export
def wide(df, prefix, idx_cols, value_cols):
    out = df.copy()
    out["_key"] = prefix + "__" + out[idx_cols].astype(str).agg("__".join, axis=1)
    piv = out.pivot_table(index="model_id", columns="_key", values=value_cols,
                          aggfunc="first")
    piv.columns = [f"{c[1]}__{c[0]}" for c in piv.columns]
    # pivot_table silently drops a column that is entirely NaN (an undefined
    # measure, e.g. well-level distance when both sides share wells). Put it
    # back explicitly so downstream analyses see an empty column rather than
    # a missing one.
    want = [f"{k}__{v}" for k in sorted(out._key.unique()) for v in value_cols]
    return piv.reindex(columns=want)

SHORT = {WU: "Calu3_Wuhan", OM: "Calu3_Omicron",
         "Calu-3 | NL63 | NL63 | active": "Calu3_NL63act",
         NLI: "Calu3_NL63inact"}
VALS = ["js_movie_between", "js_movie_within_well",
        "ratio_movie_between_over_within", "js_well_centroid",
        "js_well_between", "ratio_well_between_over_within",
        "n_movies_A", "n_movies_B", "n_traj_A", "n_traj_B",
        "sufficient_support", "fully_confounded_with_setting"]

W = R[R.scope == "within_condition"].copy()
W["cond_short"] = W.condition.map(SHORT).fillna(W.condition)
piv1 = wide(W, "D1D2", ["cond_short", "regime"], VALS)

Fo = R[R.scope == "focus"].copy()
piv2 = wide(Fo, "FOCUS", ["comparison"], VALS)

Ac = R[R.comparison == "acquisition_S33_vs_S24"].copy()
piv3 = wide(Ac, "ACQSENS", ["scope"], VALS)

BC = R[(R.scope == "between_condition")
       & (R.comparison == "Wuhan_vs_Omicron_withinD1_S24")].copy()
piv4 = wide(BC, "BETWEEN", ["comparison"], VALS)

CONS = MASTER.merge(piv1, left_on="model_id", right_index=True, how="left")
for piv in (piv2, piv3, piv4):
    CONS = CONS.merge(piv, left_on="model_id", right_index=True, how="left")

# a compact set of Pareto-ready axes
def col(name):
    return CONS[name] if name in CONS.columns else pd.Series(np.nan, index=CONS.index)

CONS["pareto_clean_repeatability_js"] = col(
    "D1D2__Calu3_NL63inact__common_setting__js_movie_between")
CONS["pareto_clean_repeatability_ratio"] = col(
    "D1D2__Calu3_NL63inact__common_setting__ratio_movie_between_over_within")
CONS["pareto_acquisition_sensitivity_ratio"] = col(
    "ACQSENS__pooled_W1_W2__ratio_movie_between_over_within")
CONS["pareto_virus_separation_js"] = col(
    "BETWEEN__Wuhan_vs_Omicron_withinD1_S24__js_movie_between")
CONS["pareto_virus_separation_ratio"] = col(
    "BETWEEN__Wuhan_vs_Omicron_withinD1_S24__ratio_movie_between_over_within")
CONS["pareto_wuhan_S24_repeatability_js"] = col(
    "FOCUS__Wuhan_W1W2_S24_D1_vs_D2__js_movie_between")
CONS["pareto_nl63inact_W4_repeatability_js"] = col(
    "FOCUS__NL63inactive_W4_D1_vs_D2__js_movie_between")
CONS["pareto_virus_separation_over_repeat"] = (
    CONS.pareto_virus_separation_js / CONS.pareto_clean_repeatability_js)

dest = P("tables", "ALL_MODELS_with_acquisition_metrics.csv")
CONS.to_csv(dest, index=False)
pr.note(f"\nconsolidated export: {CONS.shape[0]} models x {CONS.shape[1]} columns"
        f"\n  -> {dest}")
pr.note("\nPareto-ready axes (median over models, NaN where support is "
        "insufficient - never zero):\n"
        + CONS[[c for c in CONS.columns if c.startswith("pareto_")]]
        .describe().round(4).to_string())
pr.note("\nPareto axis definitions:"
        "\n  pareto_clean_repeatability_js        D1 vs D2 on Calu-3 NL63-inactive, "
        "the only fully setting-matched replicate comparison (lower = better)"
        "\n  pareto_clean_repeatability_ratio     the same, divided by the "
        "within-well movie reference (lower = better)"
        "\n  pareto_acquisition_sensitivity_ratio within-D1 Wuhan S33 vs S24, "
        "divided by the within-well reference (closer to 1 = less sensitive)"
        "\n  pareto_virus_separation_js           Wuhan vs Omicron within D1 at "
        "the shared S24 setting (higher = better)"
        "\n  pareto_virus_separation_over_repeat  separation divided by clean "
        "repeatability (higher = better)")
pr.step("consolidated export")
pr.finish()
