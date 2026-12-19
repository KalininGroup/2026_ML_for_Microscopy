"""Final integration step 4 - compare the full-dataset and S24 model families.

Three evaluation sets are kept rigorously apart:

  FULL / full population   the original models on all 77,184 trajectories.
                           Retained as the reference; NOT comparable to S24.
  FULL / S24 population    the original models, evaluated only on the 29,916
                           S24 trajectories.
  S24  / S24 population    the new models, fitted and evaluated on S24.

Only the last two may be compared directly. The difference between them is
attributable to the TRAINING population, because the evaluation population is
identical. The difference between the first and the third confounds the
training population with the evaluation population and is reported separately
and labelled as such.

Nothing is refitted here. No model is selected.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phen.config import CLEANED, RARE_MAX_PREVALENCE
from vfpfull.ckpt import Progress

FULL = CLEANED / "feature_clustering_full_primary_v1"
S24 = CLEANED / "feature_clustering_S24_primary_v1"
OUT = CLEANED / "model_family_comparison_v1"
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
(OUT / "logs").mkdir(parents=True, exist_ok=True)
(OUT / "reports").mkdir(parents=True, exist_ok=True)
LOG = OUT / "logs" / "model_family_comparison.txt"
LOG.write_text("", encoding="utf-8")

SETS = {
    "FULL_on_full": (FULL, "phenotype_discovery",
                     "original models, complete 77,184-trajectory population "
                     "(reference only - not comparable with S24)"),
    "FULL_on_S24": (FULL, "phenotype_discovery_eval_s24",
                    "original models, evaluated on the S24 trajectories only"),
    "S24_on_S24": (S24, "phenotype_discovery",
                   "new models, fitted and evaluated on S24"),
}
COMPARABLE = ["FULL_on_S24", "S24_on_S24"]

pr = Progress("Final integration 4/4 - model-family comparison", 7, LOG)


def T(n):
    return OUT / "tables" / n


def load(tag):
    base, sub, _ = SETS[tag]
    d = base / sub / "tables"
    out = {}
    for name, f in [("contrasts", "cluster_contrasts_with_objectives.csv"),
                    ("categories", "candidate_categories.csv"),
                    ("ranked", "ranked_candidates.csv"),
                    ("support", "cluster_support.csv"),
                    ("profiles", "cluster_profiles.csv"),
                    ("repro", "cluster_day_reproducibility.csv"),
                    ("acq", "cluster_acquisition_sensitivity.csv")]:
        p = d / f
        out[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return out


AV = {t: load(t) for t in SETS if (SETS[t][0] / SETS[t][1] / "tables"
                                   / "cluster_support.csv").exists()}
pr.note("evaluation sets available: " + ", ".join(AV))
for t in SETS:
    pr.note(f"  {t:14s} {'OK ' if t in AV else 'MISSING '} - {SETS[t][2]}")
missing = [t for t in COMPARABLE if t not in AV]
if missing:
    pr.note(f"!! the directly comparable sets {missing} are missing; the "
            f"comparison below is incomplete")
pr.step("inputs")

# ====================================================== 1. mathematical quality
rows = []
for tag, base in (("FULL", FULL), ("S24", S24)):
    for f, analysis in ((base / "clustering" / "model_comparison_master.csv", "global"),
                        (base / "multistate" / "multistate_model_comparison.csv",
                         "multi_state")):
        if not f.exists():
            continue
        A = pd.read_csv(f)
        A["family"] = tag
        A["analysis"] = analysis
        rows.append(A)
MATH = pd.concat(rows, ignore_index=True)
MATH.to_csv(T("mathematical_metrics_both_families.csv"), index=False)

mq = MATH.groupby(["family", "analysis", "algorithm"]).agg(
    n_models=("model_id", "nunique"),
    median_silhouette=("silhouette", "median"),
    max_silhouette=("silhouette", "max"),
    median_n_clusters=("n_clusters", "median"),
    median_min_cluster_prevalence=("min_cluster_prevalence", "median"),
    median_noise_fraction=("noise_fraction", "median"),
    median_davies_bouldin=("davies_bouldin", "median")).round(4).reset_index()
mq.to_csv(T("mathematical_quality_summary.csv"), index=False)
pr.note("\n1. MATHEMATICAL CLUSTERING QUALITY\n" + mq.to_string(index=False))

st = (MATH.groupby(["family", "analysis"]).screening_status
      .value_counts().unstack(fill_value=0))
st.to_csv(T("screening_status_counts.csv"))
pr.note("\nscreening status counts:\n" + st.to_string())
pr.step("mathematical quality")

# ================================================ 2. cluster size distribution
sz = []
for tag in AV:
    S = AV[tag]["support"]
    if S.empty:
        continue
    s = S[~S.is_noise_category.fillna(False)]
    sz.append({"evaluation_set": tag, "n_models": s.model_id.nunique(),
               "n_clusters": len(s),
               "median_cluster_prevalence": s.prevalence_population.median(),
               "q10_cluster_prevalence": s.prevalence_population.quantile(.10),
               "q90_cluster_prevalence": s.prevalence_population.quantile(.90),
               "n_rare_clusters": int((s.prevalence_population
                                       <= RARE_MAX_PREVALENCE).sum()),
               "frac_rare_clusters": float((s.prevalence_population
                                            <= RARE_MAX_PREVALENCE).mean()),
               "median_n_movies_present": s.n_movies_present.median(),
               "median_n_wells_present": s.n_wells_present.median(),
               "median_max_single_movie_share": s.max_single_movie_share.median(),
               "n_single_movie_dominated": int(s.single_movie_dominated.sum()),
               "frac_support_ok": float(s.support_ok.mean())})
SZ = pd.DataFrame(sz)
SZ.to_csv(T("cluster_size_and_support_summary.csv"), index=False)
pr.note("\n2. CLUSTER SIZE DISTRIBUTION AND OBSERVATIONAL SUPPORT\n"
        + SZ.round(4).to_string(index=False))
pr.step("cluster sizes")

# ========================= 3-9. biological comparison on the shared population
def bio_summary(tag) -> pd.DataFrame:
    C = AV[tag]["contrasts"]
    if C.empty:
        return pd.DataFrame()
    S = C[(C.regime == "common_setting")
          & C.comparison_available.fillna(False)
          & ~C.is_noise_category.fillna(False)
          & C.group_support_ok.fillna(False)
          & C.cluster_support_ok.fillna(False)]
    if S.empty:
        return pd.DataFrame()
    g = S.groupby(["analysis", "contrast"])
    out = g.agg(
        n_models=("model_id", "nunique"), n_clusters=("cluster", "size"),
        # individual phenotype absolute enrichment
        median_abs_diff_well_pp=("abs_diff_well_pp", "median"),
        p90_abs_diff_well_pp=("abs_diff_well_pp", lambda s: s.quantile(.90)),
        max_abs_diff_well_pp=("abs_diff_well_pp", "max"),
        # relative enrichment
        median_abs_log2_ratio=("abs_log2_ratio", "median"),
        max_abs_log2_ratio=("abs_log2_ratio", "max"),
        # within-condition variability
        median_within_condition_well_sd=("pooled_within_condition_well_sd", "median"),
        median_diff_over_within_sd=("abs_diff_well_over_sd", "median"),
        max_diff_over_within_sd=("abs_diff_well_over_sd", "max"),
        # well consistency
        frac_fully_well_consistent=("frac_well_pairs_same_direction",
                                    lambda s: float((s >= 0.999).mean())),
        n_complete_well_separation=("complete_well_separation", "sum"),
        frac_loo_sign_stable=("loo_sign_stable", "mean"),
        # rare phenotypes
        n_rare_candidates=("population_prevalence",
                           lambda s: int((s <= RARE_MAX_PREVALENCE).sum())),
        # acquisition sensitivity
        median_acquisition_sensitivity_pp=("acquisition_sensitivity_pp", "median"),
        median_enrichment_over_acq=("enrichment_over_acquisition_sensitivity",
                                    "median"),
        # technical hygiene
        frac_technically_flagged=("technical_quality_flag", "mean"),
    ).reset_index()
    out.insert(0, "evaluation_set", tag)
    return out


BIO = pd.concat([bio_summary(t) for t in AV if len(AV[t]["contrasts"])],
                ignore_index=True)
BIO.to_csv(T("biological_summary_by_evaluation_set.csv"), index=False)

CMP = BIO[BIO.evaluation_set.isin(COMPARABLE)]
if len(CMP):
    key = ["analysis", "contrast"]
    metrics = ["median_abs_diff_well_pp", "p90_abs_diff_well_pp",
               "max_abs_diff_well_pp", "median_abs_log2_ratio",
               "median_within_condition_well_sd", "median_diff_over_within_sd",
               "frac_fully_well_consistent", "n_complete_well_separation",
               "n_rare_candidates", "median_acquisition_sensitivity_pp",
               "frac_technically_flagged", "n_clusters"]
    W = CMP.pivot_table(index=key, columns="evaluation_set", values=metrics)
    W.columns = [f"{m}__{t}" for m, t in W.columns]
    for m in metrics:
        a, b = f"{m}__FULL_on_S24", f"{m}__S24_on_S24"
        if a in W.columns and b in W.columns:
            W[f"{m}__S24_minus_FULL"] = W[b] - W[a]
    W = W.reset_index()
    W.to_csv(T("head_to_head_same_population.csv"), index=False)
    cols = [c for c in W.columns if c.startswith(
        ("analysis", "contrast", "median_abs_diff_well_pp",
         "frac_fully_well_consistent", "median_diff_over_within_sd"))]
    pr.note("\n3. HEAD-TO-HEAD ON THE SAME S24 TRAJECTORY POPULATION\n"
            "(the only comparison in which the evaluation population is "
            "identical, so a difference is attributable to the training "
            "population)\n" + W[cols].round(4).to_string(index=False))
pr.step("biological summary")

# ======================================= 4. matched D1-D2 repeatability
rr = []
for tag in AV:
    R = AV[tag]["repro"]
    if R.empty:
        continue
    for variant, g in (R.groupby("day_regime") if "day_regime" in R
                       else [("all", R)]):
        ok = g[g.support_ok_D1 & g.support_ok_D2]
        rr.append({"evaluation_set": tag, "day_regime": variant,
                   "n_rows": len(g), "n_supported": len(ok),
                   "n_contrasts_with_both_days": g.contrast.nunique(),
                   "n_acquisition_matched": int(g.acquisition_matched_both_days.sum()),
                   "n_direction_agrees": int(ok.direction_agrees.sum()),
                   "frac_direction_agrees": float(ok.direction_agrees.mean())
                   if len(ok) else np.nan,
                   "median_min_abs_delta_pp": ok.min_abs_delta_pp.median()
                   if len(ok) else np.nan,
                   "median_cosine": ok.contrast_vector_cosine.median()
                   if len(ok) else np.nan})
RR = pd.DataFrame(rr)
RR.to_csv(T("day_reproducibility_summary.csv"), index=False)
pr.note("\n4. AVAILABLE MATCHED D1-D2 REPEATABILITY\n"
        + (RR.round(4).to_string(index=False) if len(RR) else "none"))

# which contrasts are structurally unavailable where
avail = []
for tag in AV:
    C = AV[tag]["contrasts"]
    if C.empty:
        continue
    g = C[C.regime == "common_setting"].groupby("contrast").agg(
        n_models=("model_id", "nunique"),
        available=("comparison_available", "max"),
        supported=("group_support_ok", "max"),
        median_movies_A=("n_movies_A", "median"),
        median_movies_B=("n_movies_B", "median"),
        median_wells_A=("n_wells_A", "median"),
        median_wells_B=("n_wells_B", "median")).reset_index()
    g.insert(0, "evaluation_set", tag)
    avail.append(g)
AVT = pd.concat(avail, ignore_index=True) if avail else pd.DataFrame()
AVT.to_csv(T("contrast_availability_by_evaluation_set.csv"), index=False)
if len(AVT):
    pr.note("\ncontrast availability (a comparison absent from a population is "
            "reported as unavailable, never scored as zero):\n"
            + AVT.pivot_table(index="contrast", columns="evaluation_set",
                              values="supported", aggfunc="max",
                              fill_value=False).to_string())
pr.step("repeatability and availability")

# ===================================== 5. aggregate biological separation
agg = []
for tag, base in (("FULL", FULL), ("S24", S24)):
    for f in (base / "clustering" / "ALL_MODELS_comparison_refreshed.csv",
              base / "clustering" / "ALL_MODELS_comparison.csv"):
        if f.exists():
            A = pd.read_csv(f)
            A["family"] = tag
            agg.append(A)
            break
if agg:
    AG = pd.concat(agg, ignore_index=True)
    keep = [c for c in ["family", "model_id", "analysis", "representation",
                        "algorithm", "k", "silhouette", "R_within_session",
                        "R_overall", "mean_A_within_cond_within_session",
                        "mean_B_within_cond_between_session",
                        "mean_C_between_cond_within_session",
                        "mean_D_between_cond_between_session"]
            if c in AG.columns]
    AG[keep].to_csv(T("aggregate_separation_both_families.csv"), index=False)
    num = [c for c in keep if c not in ("family", "model_id", "analysis",
                                        "representation", "algorithm")]
    pr.note("\n5. AGGREGATE BIOLOGICAL SEPARATION (the original metric, kept "
            "for methodological comparability; note that the two families are "
            "measured on different populations here)\n"
            + AG.groupby(["family", "analysis"])[num].median().round(4).to_string())
pr.step("aggregate separation")

# ========================================== 6. figures and shortlist overlap
if len(CMP) and {"FULL_on_S24", "S24_on_S24"} <= set(AV):
    a = AV["FULL_on_S24"]["contrasts"]
    b = AV["S24_on_S24"]["contrasts"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, lab, xmax) in zip(axes, [
            ("abs_diff_well_pp", "|equal-well difference| (pp)", None),
            ("abs_log2_ratio", "|log2 prevalence ratio|", 5),
            ("abs_diff_well_over_sd", "|difference| / within-condition well SD", 10)]):
        for S, name, c in ((a, "FULL models on S24", "#8c8c8c"),
                           (b, "S24 models on S24", "#1f6f8b")):
            v = S[(S.regime == "common_setting")
                  & S.group_support_ok.fillna(False)
                  & S.cluster_support_ok.fillna(False)
                  & ~S.is_noise_category.fillna(False)][col].dropna()
            if xmax:
                v = v.clip(upper=xmax)
            v = np.sort(v.to_numpy())
            if v.size:
                ax.plot(v, np.arange(1, v.size + 1) / v.size, lw=1.9,
                        color=c, label=f"{name} (n={v.size:,})")
        ax.set_xlabel(lab)
        ax.set_ylabel("cumulative fraction of cluster/contrast pairs")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Cluster-level biological enrichment, both model families "
                 "measured on the identical S24 trajectory population",
                 fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .93])
    fig.savefig(OUT / "figures" / "enrichment_ecdf_same_population.png",
                dpi=140, bbox_inches="tight")
    plt.close(fig)

    # per-contrast best candidate in each family
    best = []
    for tag, S in (("FULL_on_S24", a), ("S24_on_S24", b)):
        q = S[(S.regime == "common_setting") & S.group_support_ok.fillna(False)
              & S.cluster_support_ok.fillna(False)
              & ~S.is_noise_category.fillna(False)]
        if q.empty:
            continue
        for (an, co), g in q.groupby(["analysis", "contrast"]):
            r = g.nlargest(1, "abs_diff_well_pp").iloc[0]
            best.append({"evaluation_set": tag, "analysis": an, "contrast": co,
                         "model_id": r.model_id, "cluster": r.cluster,
                         "diff_well_pp": r.diff_well_pp,
                         "p_A_well_mean": r.p_A_well_mean,
                         "p_B_well_mean": r.p_B_well_mean,
                         "log2_ratio": r.log2_prevalence_ratio_haldane,
                         "well_consistency": r.frac_well_pairs_same_direction,
                         "n_A": r.n_A, "n_B": r.n_B,
                         "technically_flagged": r.technical_quality_flag})
    B = pd.DataFrame(best)
    B.to_csv(T("best_candidate_per_contrast.csv"), index=False)
    pr.note("\n6. STRONGEST INDIVIDUAL PHENOTYPE PER CONTRAST, EACH FAMILY "
            "(same evaluation population)\n" + B.round(4).to_string(index=False))
pr.step("figures and shortlists")

pr.note("\nNOTE. A larger enrichment in one family is not by itself evidence "
        "that that family is better: more clusters, finer partitions and "
        "selection over many models all inflate the maximum. Read the "
        "head-to-head table together with the support columns and the "
        "within-condition variability.")
pr.finish(str(OUT / "tables"))
