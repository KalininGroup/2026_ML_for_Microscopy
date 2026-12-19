import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path(r"C:\PROJECT_ROOT\cleaned_data\feature_clustering_v1")
M = pd.read_csv(OUT / "clustering" / "cluster_metrics_all.csv")
print(f"{len(M)} partitions, {M.job.nunique()} jobs")

print("\n=== best silhouette per representation (canonical, pca_input=pc3) ===")
s = M[(M.config == "canonical") & (M.pca_input == "pc3") & M.silhouette.notna()]
for rep, g in s.groupby("representation"):
    r = g.loc[g.silhouette.idxmax()]
    print(f"{rep:20s} {r.key:22s} k={int(r.n_clusters):2d} "
          f"sil={r.silhouette:.3f} CH={r.calinski_harabasz:8.0f} "
          f"DB={r.davies_bouldin:.3f} noise={r.noise_fraction:.3f}")

print("\n=== k-means silhouette vs k (primary, canonical, pc3) ===")
km = s[(s.algorithm == "kmeans") & s.representation.str.startswith("primary")]
piv = km.pivot_table(index="n_clusters", columns="representation", values="silhouette")
print(piv.round(3).to_string())

print("\n=== GMM BIC minimum per representation (canonical, all components) ===")
g2 = M[(M.config == "canonical") & (M.pca_input == "all") & (M.algorithm == "gmm")
       & M.bic.notna()]
for rep, g in g2.groupby("representation"):
    r = g.loc[g.bic.idxmin()]
    print(f"{rep:20s} {r.key:18s} BIC={r.bic:12.0f} k={int(r.n_clusters)}")

print("\n=== effect of PCA input (k-means, best k) ===")
for rep in ["primary:F1+F2+F3", "extended:F1+F2+F3"]:
    for pin in ["all", "pc2", "pc3", "pc90"]:
        g = M[(M.representation == rep) & (M.config == "canonical")
              & (M.pca_input == pin) & (M.algorithm == "kmeans")]
        if len(g):
            r = g.loc[g.silhouette.idxmax()]
            print(f"{rep:20s} {pin:5s} (p={int(r.n_components):2d}) "
                  f"k={int(r.n_clusters)} sil={r.silhouette:.3f}")

print("\n=== effect of preprocessing config (k-means, pc3 or all) ===")
for rep in ["primary:F1+F2+F3", "extended:F1+F2+F3"]:
    for cfgname in ["canonical", "canonical_weighted", "reduced"]:
        g = M[(M.representation == rep) & (M.config == cfgname)
              & (M.algorithm == "kmeans") & (M.pca_input == "pc3")]
        if len(g):
            r = g.loc[g.silhouette.idxmax()]
            print(f"{rep:20s} {cfgname:20s} k={int(r.n_clusters)} "
                  f"sil={r.silhouette:.3f}")

print("\n=== HDBSCAN noise fractions (canonical, pc3) ===")
h = M[(M.config == "canonical") & (M.pca_input == "pc3") & (M.algorithm == "hdbscan")]
print(h.groupby("representation")[["noise_fraction", "n_clusters"]]
      .agg(["min", "max"]).round(3).to_string())
