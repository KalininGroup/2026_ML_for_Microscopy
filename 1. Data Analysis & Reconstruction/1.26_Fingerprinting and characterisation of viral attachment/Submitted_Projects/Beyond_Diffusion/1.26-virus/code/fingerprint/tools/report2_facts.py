"""Assemble every number Report 2 needs, in one compact dump."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_colwidth", 70)

OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\feature_clustering_v1")


def head(t):
    print("\n" + "=" * 100)
    print(t)
    print("=" * 100)


def read(rel):
    p = OUT / rel
    if not p.exists():
        print(f"  [missing] {rel}")
        return pd.DataFrame()
    return pd.read_csv(p)


head("1. manifests and populations")
print(read("manifests/redundancy_reduction_plan.csv").to_string(index=False))
print()
print(read("preprocessing/complete_case_populations.csv").to_string(index=False))

head("2. PCA component selection (canonical)")
R = read("pca/component_selection.csv")
if len(R):
    c = R[R.config.isin(["canonical", "reduced"])]
    cols = ["representation", "config", "p", "n", "pc1_pct", "pc1_2_pct",
            "pc1_3_pct", "n_for_80pct", "n_for_90pct", "n_for_95pct",
            "n_elbow", "participation_ratio"]
    cols = [x for x in cols if x in c.columns]
    print(c[cols].sort_values(["config", "representation"]).round(2).to_string(index=False))

head("3. parallel analysis")
PA = read("pca/parallel_analysis.csv")
if len(PA):
    print(PA.groupby("representation").retained.sum().to_string())

head("4. isometry check")
I = read("pca/isometry_check.csv")
if len(I):
    print(f"max abs distance difference over all matrices: "
          f"{I.max_abs_distance_difference.max():.3e}")

head("5. discreteness / nearest-neighbour geometry")
print(read("clustering/nearest_neighbour_distances.csv").round(4).to_string(index=False))

head("6. agreement with the encoded categorical structure (stage 4c)")
A = read("comparison/agreement_with_encoded_structure.csv")
if len(A):
    a = A[A.pca_input == "pc3"]
    p = a.pivot_table(index="representation", columns="structure", values="ari")
    p.insert(0, "silhouette",
             a.groupby("representation")["silhouette"].first())
    print(p.round(3).to_string())

head("7. effect of removing the categorical columns (stage 4d)")
print(read("comparison/categorical_removal_effect.csv").round(3).to_string(index=False))

head("8. continuous-only agreement, incl. multi-state subpopulation")
C = read("comparison/continuous_only_agreement.csv")
if len(C):
    cols = ["representation", "config", "pca_input", "k", "silhouette",
            "ari_occupied_state_set", "ari_dominant_state", "ari_is_multistate"]
    cols = [x for x in cols if x in C.columns]
    print(C[C.pca_input == "pc3"][cols].round(3).to_string(index=False))

head("9. BIC over an extended k range, and the gap statistic")
B = read("clustering/bic_extended_k.csv")
if len(B):
    for tag, g in B.dropna(subset=["bic"]).groupby("tag"):
        print(f"  {tag:34s} BIC minimum at k={int(g.loc[g.bic.idxmin(),'k'])}")
G = read("clustering/gap_statistic.csv")
if len(G):
    print(G.round(3).to_string(index=False))

head("10. stability")
for f in ["stability/seed_stability.csv", "stability/subsample_stability.csv",
          "stability/well_holdout_summary.csv", "stability/stability_summary.csv"]:
    d = read(f)
    if not len(d):
        continue
    print(f"\n--- {f} ({len(d)} rows) ---")
    num = d.select_dtypes("number")
    print(num.describe().loc[["mean", "50%", "min", "max"]].round(3).to_string())

S = read("stability/stability_summary.csv")
if len(S):
    cols = ["representation", "config", "pca_input", "algorithm", "k",
            "silhouette", "seed_ari", "subsample_ari", "holdout_overlap_ari",
            "generalisation_ari", "min_cluster_jaccard", "median_cluster_jaccard"]
    cols = [x for x in cols if x in S.columns]
    print("\nper candidate:")
    print(S[cols].sort_values("subsample_ari", ascending=False).round(3)
          .to_string(index=False))

head("11. per-cluster Jaccard")
PC = read("stability/per_cluster_stability.csv")
if len(PC):
    print(f"{int((PC.mean_jaccard < 0.5).sum())} of {len(PC)} clusters below 0.5; "
          f"{int((PC.mean_jaccard >= 0.75).sum())} at or above 0.75")
    print(PC.nsmallest(12, "mean_jaccard")[
        ["job", "algorithm", "cluster", "n_base", "mean_jaccard", "min_jaccard"]
    ].round(3).to_string(index=False))

head("12. preprocessing / component-count sensitivity")
SE = read("stability/preprocessing_sensitivity.csv")
if len(SE):
    print(SE.groupby("axis").ari.agg(["median", "min", "max", "count"]).round(3)
          .to_string())
    print("\nby setting:")
    print(SE.groupby(["axis", "setting_b"]).ari.median().round(3).to_string())

head("13. technical confounding")
CF = read("interpretation/technical_confounding_full.csv")
if len(CF):
    pv = CF[CF.analysis == "prevalence"]
    print(pv.groupby("grouping")[["cramers_v", "max_prevalence_range"]]
          .agg(["median", "max"]).round(3).to_string())
    cv = CF[CF.analysis == "covariate"]
    print("\ncovariate effect sizes across clusters:")
    print(cv.groupby("covariate").epsilon_squared.agg(["median", "max"])
          .sort_values("median", ascending=False).round(3).to_string())
PR = read("interpretation/technical_predictability.csv")
if len(PR):
    print("\nleave-one-well-out predictability of cluster membership:")
    print(PR[["representation", "algorithm", "pca_input", "balanced_accuracy",
              "baseline_balanced_accuracy", "chance_level"]].round(3)
          .to_string(index=False))

head("14. within-state clustering")
W = read("interpretation/within_state_clustering.csv")
if len(W):
    k = W[(W.algorithm == "kmeans") & W.silhouette.notna() & (W.pca_input == "pc3")]
    b = k.loc[k.groupby(["family", "subgroup", "representation"]).silhouette.idxmax()]
    cols = ["family", "subgroup", "representation", "n_subgroup", "n_clusters",
            "silhouette", "pc1_pct", "n_for_90pct"]
    cols = [c for c in cols if c in b.columns]
    print(b[cols].sort_values(["family", "subgroup"]).round(3).to_string(index=False))
    acols = [c for c in b.columns if c.startswith("ari_")]
    if acols:
        print("\nwhat within-subgroup partitions still track:")
        print(b.groupby(["family", "combination"])[acols].median().round(3).to_string())
print(read("interpretation/subgroup_inventory.csv").to_string(index=False))

head("15. F1 deep dive")
for f in ["interpretation/f1/cluster_separating_descriptors.csv",
          "interpretation/f1/exploration_and_duration_by_cluster.csv",
          "interpretation/f1/cluster_sizes_and_components.csv",
          "interpretation/f1/frame_interval_prevalence_summary.csv"]:
    d = read(f)
    if len(d):
        print(f"\n--- {f} ---")
        print(d.round(4).to_string(index=False))

head("16. primary vs extended")
print(read("interpretation/extended_descriptor_assessment.csv").round(3).to_string(index=False))
print()
print(read("interpretation/primary_vs_extended_comparison.csv").round(3).to_string(index=False))

head("17. shortlist")
SH = read("interpretation/model_shortlist.csv")
if len(SH):
    cols = ["lens", "representation", "config", "pca_input", "n_components",
            "algorithm", "n_clusters", "noise_fraction", "min_cluster_fraction",
            "silhouette", "subsample_ari", "generalisation_ari",
            "struct_occupied_state_set", "technical_predictability"]
    cols = [c for c in cols if c in SH.columns]
    print(SH[cols].round(3).to_string(index=False))

head("18. interpreted models")
IM = read("interpretation/interpreted_models.csv")
if len(IM):
    print(IM.to_string(index=False))
