"""Task 3 - descriptor and phenotype sensitivity with FROZEN labels.

What this tests (and what it does not):

* The cluster labels, PCA and features are NOT recomputed.  Cluster
  assignments are frozen; only the trajectories entering the comparison
  change (minimum track length, minimum observation duration, maximum gap
  fraction).  This therefore measures robustness of a contrast to POPULATION
  SELECTION.  It does not show that refitting the clustering on the filtered
  data would recover the same clusters.
* Segment-level checks recompute immobile occupancy, multi-state fraction,
  switching rate and 'toward immobile' transitions directly from the existing
  DC-MSS segment table under (i) the original DC-MSS classes, (ii) the final
  reclassified classes, and (iii) the confined->immobile reclassification
  threshold scaled around its INFERRED per-movie value.  DC-MSS itself is not
  re-run, so this does not test whether the segmentation would change.
* Per-well values are the replicate unit; trajectories are never replicates.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catalog import fingerprints as FP
from final import common as C
from vfpfull.ckpt import Progress

TAB = C.OUT / "tables"
FIG = C.OUT / "figures"
LOG = C.OUT / "logs" / "v3_sensitivity.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Final 3 - descriptor and phenotype sensitivity", 6, LOG)
t0 = time.time()

MIN_DEN = 10   # trajectories (or multi-state trajectories) per well
POPS = {"P1_Calu3_D1_S24": "D1", "P4a_Calu3_D2_S24": "D2",
        "P5_LLC_D1_S20_t0": "LLC"}

DF = C.load_eligible()
DF["group"] = C.group_label(DF)
DF["multistate"] = DF.multistate.astype(float)
DF["log10_Deff"] = np.log10(DF.D_effective_100ms.where(DF.D_effective_100ms > 0))
pr.note(f"eligible trajectories {len(DF):,}; switching_rate NaN share "
        f"{DF.switching_rate_per_s.isna().mean():.4f}; "
        f"D_effective_100ms NaN/<=0 share {DF.log10_Deff.isna().mean():.4f}")

# ---------------------------------------------------------- frozen labels
CAT = pd.read_csv(C.OUT / "tables" / "t0_catalogue_corrected.csv", low_memory=False)
CAT["cluster"] = CAT.cluster.astype(str)
INV = FP.model_inventory()
PHENO = {}
for pf in ("PF11", "PF10", "PF07", "PF25", "PF09"):
    r = CAT[CAT.phenotype_family_id == pf].iloc[0]
    path = INV[(INV.family == r.family) & (INV.model_id == r.model_id)].labels_path.iloc[0]
    PHENO[pf] = {"analysis": r.analysis, "cluster": r.cluster,
                 "labels": FP.load_labels(path), "model": f"{r.family}/{r.model_id}"}
    pr.note(f"{pf}: {r.family}/{r.model_id} cluster {r.cluster} ({r.analysis}); "
            f"{len(PHENO[pf]['labels']):,} labelled trajectories")

# ---------------------------------------------------------- filters
FILTERS = {
    "original": lambda d: np.ones(len(d), bool),
    "n_spots>=40": lambda d: (d.n_spots >= 40).to_numpy(),
    "n_spots>=60": lambda d: (d.n_spots >= 60).to_numpy(),
    "duration>=1 s": lambda d: (d.duration_s >= 1.0).to_numpy(),
    "duration>=2 s": lambda d: (d.duration_s >= 2.0).to_numpy(),
    "gap<=0.10": lambda d: (d.gap_fraction <= 0.10).to_numpy(),
    "gap<=0.05": lambda d: (d.gap_fraction <= 0.05).to_numpy(),
    "combined (n>=40, dur>=1 s, gap<=0.10)": lambda d: (
        (d.n_spots >= 40) & (d.duration_s >= 1.0) & (d.gap_fraction <= 0.10)).to_numpy(),
}
FKEYS = list(FILTERS)

# (label, kind, key, a, b, populations)
CONTRASTS = [
    ("PF11 prevalence, inactive-Wuhan", "pheno_global", "PF11", "NL63_inactive", "Wuhan", list(POPS)),
    ("PF10 cond. prevalence, inactive-Wuhan", "pheno_cond", "PF10", "NL63_inactive", "Wuhan", list(POPS)),
    ("PF10 uncond. prevalence, inactive-Wuhan", "pheno_uncond", "PF10", "NL63_inactive", "Wuhan", list(POPS)),
    ("log10 D_effective_100ms, inactive-Wuhan", "metric_median", "log10_Deff", "NL63_inactive", "Wuhan", list(POPS)),
    ("immobile occupancy, inactive-Wuhan", "metric_mean", "time_frac_immobile", "NL63_inactive", "Wuhan", list(POPS)),
    ("multi-state fraction, Wuhan-inactive", "metric_mean", "multistate", "Wuhan", "NL63_inactive", list(POPS)),
    ("multi-state fraction, Wuhan-active", "metric_mean", "multistate", "Wuhan", "NL63_active", list(POPS)),
    ("switching rate, Wuhan-inactive", "metric_mean", "switching_rate_per_s", "Wuhan", "NL63_inactive", list(POPS)),
    ("PF07 prevalence, Wuhan-inactive", "pheno_global", "PF07", "Wuhan", "NL63_inactive", ["P1_Calu3_D1_S24", "P4a_Calu3_D2_S24"]),
    ("PF25 prevalence, Omicron-Wuhan", "pheno_global", "PF25", "Omicron", "Wuhan", ["P1_Calu3_D1_S24"]),
    ("PF09 cond. prevalence, active-inactive", "pheno_cond", "PF09", "NL63_active", "NL63_inactive", ["P1_Calu3_D1_S24", "P4a_Calu3_D2_S24"]),
]


def well_values(dp: pd.DataFrame, kind: str, key: str) -> pd.DataFrame:
    """Per-well value and denominator for one contrast metric."""
    if kind.startswith("pheno"):
        P = PHENO[key]
        lab = P["labels"].reindex(dp.index)
        lab_ok = lab.notna()
        num = (lab == P["cluster"]).astype(float)
        if kind == "pheno_uncond":
            den = pd.Series(1.0, index=dp.index)
        elif kind == "pheno_cond":
            den = (lab_ok & (dp.multistate > 0)).astype(float)
            num = num * den
        else:
            den = lab_ok.astype(float)
            num = num * den
        t = pd.DataFrame({"well_id": dp.well_id, "group": dp.group,
                          "num": num, "den": den}).groupby(
            ["well_id", "group"], observed=True).sum().reset_index()
        t["value"] = t.num / t.den.where(t.den > 0)
        t["n_traj"] = t.den
        return t
    g = dp.groupby(["well_id", "group"], observed=True)
    if kind == "metric_median":
        v = g[key].median()
    else:
        v = g[key].mean()
    out = pd.DataFrame({"value": v, "n_traj": g[key].count()}).reset_index()
    return out


def contrast_row(dp, kind, key, a, b):
    wt = well_values(dp, kind, key)
    wt = wt[wt.n_traj >= MIN_DEN].dropna(subset=["value"])
    res = C.pair_contrast(wt, a, b, "value")
    if not res["available"]:
        return None
    na = int(wt[wt.group == a].n_traj.sum())
    nb = int(wt[wt.group == b].n_traj.sum())
    return {**res, "n_a": na, "n_b": nb,
            "min_well_n_a": int(wt[wt.group == a].n_traj.min()),
            "min_well_n_b": int(wt[wt.group == b].n_traj.min())}


# ============================================================== A. filters
rows, keep = [], []
for pk, ps in POPS.items():
    mp = C.pop_mask(DF, pk)
    base = DF[mp]
    for fk, fn in FILTERS.items():
        dp = base[fn(base)]
        for g, gg in dp.groupby("group"):
            keep.append({"population": pk, "filter": fk, "condition": g,
                         "n_traj": len(gg),
                         "n_traj_original": int((base.group == g).sum()),
                         "retained_fraction": len(gg) / max((base.group == g).sum(), 1),
                         "n_wells": gg.well_id.nunique(),
                         "n_movies": gg.movie_id.nunique(),
                         "median_duration_s": gg.duration_s.median(),
                         "multistate_fraction_pooled": gg.multistate.mean()})
        for lab, kind, key, a, b, pops in CONTRASTS:
            if pk not in pops:
                continue
            r = contrast_row(dp, kind, key, a, b)
            if r is None:
                continue
            scale = 100.0 if (kind.startswith("pheno") or key in ("multistate", "time_frac_immobile")) else 1.0
            rows.append({"contrast": lab, "kind": kind, "key": key, "population": pk,
                         "pop_short": ps, "filter": fk, "a": a, "b": b,
                         "diff": r["diff"] * scale,
                         "unit": "pp" if scale == 100 else "native",
                         "mean_a": r["mean_a"] * scale, "mean_b": r["mean_b"] * scale,
                         "n_wells_a": r["n_wells_a"], "n_wells_b": r["n_wells_b"],
                         "n_a": r["n_a"], "n_b": r["n_b"],
                         "min_well_n": min(r["min_well_n_a"], r["min_well_n_b"]),
                         "diff_over_pooled_well_sd": r["diff_over_pooled_well_sd"],
                         "complete_well_separation": r["complete_well_separation"],
                         "wells_a": r["wells_a"], "wells_b": r["wells_b"]})
S = pd.DataFrame(rows)
K = pd.DataFrame(keep)
orig = S[S["filter"] == "original"].set_index(["contrast", "population"])
S["diff_original"] = [orig["diff"].get((c, p), np.nan) for c, p in zip(S.contrast, S.population)]
S["ratio_to_original"] = S["diff"] / S["diff_original"]
S["sign_retained"] = np.sign(S["diff"]) == np.sign(S["diff_original"])
S["adequately_supported"] = (S.n_wells_a >= 2) & (S.n_wells_b >= 2)
S.to_csv(TAB / "t3_filter_sensitivity.csv", index=False)
K.to_csv(TAB / "t3_filter_retention.csv", index=False)
pr.note(f"\nA. FILTER SENSITIVITY: {len(S)} contrast rows; "
        f"{len(K)} retention rows")
pr.step("filters")

# summary per contrast x population (sign retained in how many filters)
summ = (S[S["filter"] != "original"]
        .groupby(["contrast", "population"])
        .agg(n_filters=("filter", "size"),
             n_sign_retained=("sign_retained", "sum"),
             n_sep_retained=("complete_well_separation", "sum"),
             min_ratio=("ratio_to_original", "min"),
             max_ratio=("ratio_to_original", "max"),
             n_adequate=("adequately_supported", "sum"),
             min_n_wells_a=("n_wells_a", "min"), min_n_wells_b=("n_wells_b", "min"))
        .reset_index())
summ.to_csv(TAB / "t3_filter_sensitivity_summary.csv", index=False)
pr.note(summ.round(2).to_string(index=False))

# ======================================================= B. segment-level
seg = pd.read_parquet(r"C:\PROJECT_ROOT\cleaned_data\datasets\all\segments.parquet",
                      columns=["track_id", "movie_id", "seg_idx", "D", "class_dcmss",
                               "class_final", "duration_s"])
seg = seg[seg.track_id.isin(DF.index)].sort_values(["track_id", "seg_idx"]).reset_index(drop=True)
pr.note(f"\nB. segments: {len(seg):,} for {seg.track_id.nunique():,} eligible trajectories; "
        f"classes {sorted(seg.class_final.unique())}")

conf = seg[seg.class_dcmss == "confined"]
rec = conf[conf.class_final == "immobile"].groupby("movie_id").D.max()
kept = conf[conf.class_final == "confined"].groupby("movie_id").D.min()
thr = pd.DataFrame({"max_reclassified_D": rec, "min_kept_confined_D": kept})
thr["clean_boundary"] = thr.max_reclassified_D < thr.min_kept_confined_D
thr["inferred_threshold"] = np.sqrt(thr.max_reclassified_D * thr.min_kept_confined_D)
thr.loc[~thr.clean_boundary, "inferred_threshold"] = np.nan
thr.to_csv(TAB / "t3_threshold_inference_by_movie.csv")
pr.note(f"movies with a reclassification boundary: {len(thr)}; clean boundary "
        f"{int(thr.clean_boundary.sum())}; inferred thresholds "
        f"{thr.inferred_threshold.min():.5f}-{thr.inferred_threshold.max():.5f} "
        f"(per-frame D units; INFERRED midpoints, not a validated constant)")

seg["thr"] = seg.movie_id.map(thr.inferred_threshold)
is_conf = seg.class_dcmss == "confined"
VARIANTS = {"DC-MSS original classes": seg.class_dcmss.to_numpy(),
            "final (reclassified) classes": seg.class_final.to_numpy()}
changed = {}
for f in (0.5, 0.75, 1.0, 1.5, 2.0):
    st = np.where(is_conf & seg.thr.notna(),
                  np.where(seg.D < f * seg.thr, "immobile", "confined"),
                  seg.class_final.to_numpy())
    VARIANTS[f"threshold x{f:g}"] = st
    changed[f"threshold x{f:g}"] = int((st != seg.class_final.to_numpy()).sum())
pr.note("segments whose state differs from the final classes: "
        + "; ".join(f"{k}={v:,}" for k, v in changed.items())
        + f"; DC-MSS original: {int((seg.class_dcmss != seg.class_final).sum()):,}")


def traj_metrics(state: np.ndarray) -> pd.DataFrame:
    s = pd.Series(state, index=seg.index)
    tid = seg.track_id
    prev = s.groupby(tid).shift(1)
    trans = (prev.notna() & (s != prev)).astype(int)
    tow = ((s == "immobile") & prev.notna() & (prev != "immobile")).astype(int)
    away = ((prev == "immobile") & (s != "immobile")).astype(int)
    imm_t = seg.duration_s.where(s == "immobile", 0.0)
    g = pd.DataFrame({"tid": tid, "trans": trans, "tow": tow, "away": away,
                      "imm_t": imm_t, "dur": seg.duration_s, "st": s})
    agg = g.groupby("tid").agg(n_transitions=("trans", "sum"), toward=("tow", "sum"),
                               away=("away", "sum"), imm_t=("imm_t", "sum"),
                               dur=("dur", "sum"), n_states=("st", "nunique"))
    out = pd.DataFrame({
        "occ_immobile": agg.imm_t / agg.dur.where(agg.dur > 0),
        "multistate": (agg.n_states >= 2).astype(float),
        "switching_rate": agg.n_transitions / agg.dur.where(agg.dur > 0),
        "toward_immobile_any": (agg.toward >= 1).astype(float),
        "away_immobile_any": (agg.away >= 1).astype(float)})
    return out


TM = {k: traj_metrics(v) for k, v in VARIANTS.items()}

# sanity: final classes recomputed vs stored features
base = TM["final (reclassified) classes"].join(
    DF[["time_frac_immobile", "multistate", "switching_rate_per_s",
        "toward_immobile_any"]], how="inner", rsuffix="_stored")
san = {
    "n_trajectories": len(base),
    "immobile_occupancy_max_abs_diff": float((base.occ_immobile - base.time_frac_immobile).abs().max()),
    "immobile_occupancy_corr": float(base.occ_immobile.corr(base.time_frac_immobile)),
    "multistate_agreement": float((base.multistate == base.multistate_stored).mean()),
    "switching_rate_corr": float(base.switching_rate.corr(base.switching_rate_per_s)),
    "switching_rate_max_abs_diff": float((base.switching_rate - base.switching_rate_per_s.fillna(0)).abs().max()),
    "toward_immobile_agreement": float((base.toward_immobile_any == base.toward_immobile_any_stored.astype(float)).mean())}
pd.DataFrame([san]).to_csv(TAB / "t3_state_definition_sanity.csv", index=False)
pr.note("sanity (final classes recomputed vs stored features): "
        + "; ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in san.items()))

# contrasts under each state definition
SEGM = [("immobile occupancy, inactive-Wuhan", "occ_immobile", "NL63_inactive", "Wuhan"),
        ("multi-state fraction, Wuhan-inactive", "multistate", "Wuhan", "NL63_inactive"),
        ("multi-state fraction, Wuhan-active", "multistate", "Wuhan", "NL63_active"),
        ("switching rate, Wuhan-inactive", "switching_rate", "Wuhan", "NL63_inactive"),
        ("toward-immobile (any), Wuhan-inactive", "toward_immobile_any", "Wuhan", "NL63_inactive"),
        ("away-from-immobile (any), Wuhan-inactive", "away_immobile_any", "Wuhan", "NL63_inactive")]
rows2 = []
for pk, ps in POPS.items():
    mp = C.pop_mask(DF, pk)
    idx = DF.index[mp]
    for vk, tm in TM.items():
        dp = DF.loc[idx, ["well_id", "group"]].join(tm, how="inner")
        for lab, col, a, b in SEGM:
            wt = dp.groupby(["well_id", "group"], observed=True)[col].agg(["mean", "size"]).reset_index()
            wt = wt[wt["size"] >= MIN_DEN].rename(columns={"mean": "value"})
            r = C.pair_contrast(wt, a, b, "value")
            if not r["available"]:
                continue
            sc = 1.0 if col == "switching_rate" else 100.0
            rows2.append({"contrast": lab, "population": pk, "pop_short": ps,
                          "state_definition": vk, "diff": r["diff"] * sc,
                          "unit": "per s" if sc == 1 else "pp",
                          "n_wells_a": r["n_wells_a"], "n_wells_b": r["n_wells_b"],
                          "complete_well_separation": r["complete_well_separation"],
                          "wells_a": r["wells_a"], "wells_b": r["wells_b"]})
S2 = pd.DataFrame(rows2)
o2 = S2[S2.state_definition == "final (reclassified) classes"].set_index(["contrast", "population"])["diff"]
S2["diff_final_classes"] = [o2.get((c, p), np.nan) for c, p in zip(S2.contrast, S2.population)]
S2["ratio_to_final_classes"] = S2["diff"] / S2.diff_final_classes
S2["sign_retained"] = np.sign(S2["diff"]) == np.sign(S2.diff_final_classes)
S2["adequately_supported"] = (S2.n_wells_a >= 2) & (S2.n_wells_b >= 2)
S2.to_csv(TAB / "t3_state_definition_sensitivity.csv", index=False)
pr.note("\nB. STATE-DEFINITION SENSITIVITY (diff by definition)\n"
        + S2.pivot_table(index=["contrast", "pop_short"], columns="state_definition",
                         values="diff").round(2).to_string())
pr.step("state definitions")

# ======================================================= C. prior reliability
PRIOR = pd.DataFrame([
    ["artificial gaps", "172 gap-free reference windows; 13,760 trials; 0 errors", "duration preserved; D from gap-aware estimator reproducible", "demonstrated", "feature_development_and_reliability_report s.11"],
    ["shortening to 20-200 detections", "46 references >=100 detections (45 >=200); 4,540 trials", "apparent D biased downward; median relative error up to 23.9% at 20 detections", "demonstrated (bias, not invariance)", "s.12"],
    ["temporal down-sampling x2", "263 windows, 248 trajectories, 2,367 comparisons", "common-lag D median error 2.92% (RMSE/IQR 0.039); gap-aware DC-MSS D 31.1% (0.188); D_app_lag1 21.6% (0.360)", "demonstrated for common-lag D", "s.13"],
    ["descriptor RMSE/IQR (down-sampling)", "see above", "radius_gyration 0.016; interpolated_msd_100ms (=> D_effective_100ms) 0.043; alpha 0.092; asymmetry 0.203; displacement autocorr 0.238; step_cv_robust 0.768; half_mobility_change 0.881", "ranked", "s.13/15"],
    ["F2 DC-MSS state-based descriptors (159)", "NOT perturbation-tested (needs a DC-MSS re-run)", "state occupancy, multi-state, switching, transitions, dwell times", "UNTESTED", "s.15"],
    ["directed motion at long lengths", "zero eligible long directed references", "cannot be assessed", "untestable here", "s.12"],
    ["supplied segment D", "per-frame units; compresses gaps (gap-aware reproduction 55.15% vs 98.81% compressed; 44.64% of segments contain gaps)", "segment D is not directly a physical D(um2/s)", "caveat", "s.8"],
], columns=["experiment", "scale", "result", "status", "source"])
PRIOR.to_csv(TAB / "t3_prior_reliability_summary.csv", index=False)
pr.step("prior reliability")

# ================================================================ figure
def draw(ax, mat, rows_lbl, cols_lbl, flags, title, fs=7):
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(np.clip(mat, -1.0, 3.0), cmap=cmap, vmin=-1.0, vmax=3.0, aspect="auto")
    ax.set_xticks(range(len(cols_lbl)))
    ax.set_xticklabels(cols_lbl, rotation=45, ha="right", fontsize=fs)
    ax.set_yticks(range(len(rows_lbl)))
    ax.set_yticklabels(rows_lbl, fontsize=fs)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isnan(mat[i, j]):
                continue
            ax.text(j, i, f"{mat[i, j]:.2f}{flags[i][j]}", ha="center", va="center",
                    fontsize=fs - 1.5, color="black")
    ax.set_title(title, fontsize=fs + 2, loc="left")
    return im


# panel A: filters
Sa = S.copy()
Sa["row"] = Sa.contrast + " [" + Sa.pop_short + "]"
rows_order = list(dict.fromkeys(Sa.sort_values(["contrast", "pop_short"]).row))
Sa["flag"] = np.where(~Sa.adequately_supported, "°",
                      np.where(~Sa.complete_well_separation, "*", ""))
cols = [f for f in FKEYS if f != "original"]
mat = np.full((len(rows_order), len(cols)), np.nan)
flg = [[""] * len(cols) for _ in rows_order]
for r in Sa[Sa["filter"].isin(cols)].itertuples():
    i, j = rows_order.index(r.row), cols.index(r.filter)
    mat[i, j] = r.ratio_to_original
    flg[i][j] = r.flag
# panel B: state definitions
Sb = S2[S2.state_definition != "final (reclassified) classes"].copy()
Sb["row"] = Sb.contrast + " [" + Sb.pop_short + "]"
rows_b = list(dict.fromkeys(Sb.sort_values(["contrast", "pop_short"]).row))
cols_b = [c for c in VARIANTS if c != "final (reclassified) classes"]
matb = np.full((len(rows_b), len(cols_b)), np.nan)
flb = [[""] * len(cols_b) for _ in rows_b]
for r in Sb.itertuples():
    i, j = rows_b.index(r.row), cols_b.index(r.state_definition)
    # a ratio to a near-zero reference difference (< 0.5 pp) is meaningless
    if r.unit == "pp" and abs(r.diff_final_classes) < 0.5:
        continue
    matb[i, j] = r.ratio_to_final_classes
    flb[i][j] = "" if r.adequately_supported and r.complete_well_separation else (
        "°" if not r.adequately_supported else "*")

fig, axs = plt.subplots(1, 2, figsize=(22, 9.5), gridspec_kw={"width_ratios": [7, 6]})
fig.subplots_adjust(wspace=0.95)
im = draw(axs[0], mat, rows_order, [c.replace("combined (n>=40, dur>=1 s, gap<=0.10)", "combined") for c in cols], flg,
          "A. Population-selection filters, frozen labels\n(cell = filtered difference / original difference)")
draw(axs[1], matb, rows_b, [c.replace("DC-MSS original classes", "DC-MSS original") for c in cols_b], flb,
     "B. State definition, segment-level\n(cell = difference / difference with final classes; grey = reference ~0)")
cb = fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01)
cb.set_label("ratio to reference difference (1 = unchanged; <0 = sign reversed; clipped to [-1, 3])", fontsize=8)
fig.suptitle("Do the headline contrasts survive population selection and state definition?  "
             "(* complete well separation lost;  ° fewer than 2 wells on one side)",
             fontsize=10, y=0.995)
fig.savefig(FIG / "fig2_descriptor_phenotype_sensitivity.png", dpi=150, bbox_inches="tight")
plt.close(fig)
pr.step("figure")
pr.note(f"done in {(time.time()-t0)/60:.1f} min")
pr.finish(str(TAB))

