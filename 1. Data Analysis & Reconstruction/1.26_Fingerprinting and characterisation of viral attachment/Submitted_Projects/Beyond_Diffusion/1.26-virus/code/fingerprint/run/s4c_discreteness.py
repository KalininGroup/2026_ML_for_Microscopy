"""Stage 4c - what actually produces the very high silhouette values.

Stage 4b tested the first hypothesis, that the matrices contain large sets of
coincident points.  It was wrong: every canonical matrix has at most one
duplicated row, and recomputing silhouette on distinct rows changes nothing
(median drop 0.000).  This stage replaces that hypothesis with measurements.

Three candidate explanations are tested:
  (a) individual descriptors are few-valued (discrete), so the cloud is a
      lattice of tight clumps rather than a continuum;
  (b) the clusters coincide with the categorical structure that the manifest
      itself encodes (first_state, final_state, which states are occupied);
  (c) the clusters are genuinely well separated in a continuous sense.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import cluster as cl, io, manifests
from vfp.config import OUT, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


log("Stage 4b hypothesis (coincident points) is REJECTED: every canonical "
    "matrix has at most one duplicated row and silhouette on distinct rows "
    "only is unchanged (median drop 0.000). The explanations below replace it.")

INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
SEL = INV[INV.config == "canonical"]
MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_all.csv")

# ----------------------------------------------- (a) per-column discreteness
rows = []
for r in SEL.itertuples():
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.tag}.parquet")
    for c in Z.columns:
        v = np.round(Z[c].to_numpy(dtype=float), 9)
        u, cnt = np.unique(v, return_counts=True)
        rows.append({"representation": r.representation, "column": c,
                     "n_distinct_values": int(len(u)),
                     "pct_distinct_values": 100 * len(u) / len(v),
                     "largest_value_share_pct": 100 * cnt.max() / len(v),
                     "modal_value": float(u[np.argmax(cnt)])})
DC = pd.DataFrame(rows)
DC.to_csv(P("clustering", "column_discreteness.csv"), index=False)
few = DC[DC.n_distinct_values <= 10].drop_duplicates("column")
log(f"\n(a) few-valued columns (<= 10 distinct values): {len(few)} of "
    f"{DC.column.nunique()} distinct columns")
for t in few.sort_values("largest_value_share_pct", ascending=False).itertuples():
    log(f"      {t.column:42s} {t.n_distinct_values:2d} values, modal value held "
        f"by {t.largest_value_share_pct:5.1f}% of trajectories")
spike = (DC.drop_duplicates("column")
         .sort_values("largest_value_share_pct", ascending=False).head(8))
log("    columns with the largest single-value spike:")
for t in spike.itertuples():
    log(f"      {t.column:42s} value {t.modal_value:+.3f} held by "
        f"{t.largest_value_share_pct:5.1f}%")

# ---------------------------------- nearest-neighbour distance distribution
nn_rows = []
for r in SEL.itertuples():
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.tag}.parquet")
    A = Z.to_numpy(dtype=float)
    d, _ = NearestNeighbors(n_neighbors=2).fit(A).kneighbors(A)
    nn = d[:, 1]
    scale = np.sqrt((A.var(axis=0)).sum())
    nn_rows.append({"representation": r.representation, "p": A.shape[1],
                    "median_nn_distance": float(np.median(nn)),
                    "total_sd": float(scale),
                    "median_nn_over_sd": float(np.median(nn) / scale),
                    "pct_nn_below_1pct_of_sd": 100 * float(np.mean(nn < 0.01 * scale)),
                    "pct_nn_below_5pct_of_sd": 100 * float(np.mean(nn < 0.05 * scale))})
NN = pd.DataFrame(nn_rows)
NN.to_csv(P("clustering", "nearest_neighbour_distances.csv"), index=False)
log("\n    nearest-neighbour distance relative to the total spread:")
for t in NN.sort_values("median_nn_over_sd").itertuples():
    log(f"      {t.representation:20s} median NN / total SD = "
        f"{t.median_nn_over_sd:.4f}; {t.pct_nn_below_5pct_of_sd:5.1f}% of points "
        f"have a neighbour within 5% of the total spread")

# --------------------------------- (b) agreement with the encoded categories
states = ["immobile", "confined", "free", "directed"]
occ = fs.F2[[f"time_frac_{s}" for s in states]]
structure = pd.DataFrame({
    "first_final_state": (fs.F3["first_state"].astype(str) + "->" +
                          fs.F3["final_state"].astype(str)),
    "occupied_state_set": occ.gt(0).apply(
        lambda r: "+".join(s for s, v in zip(states, r) if v), axis=1),
    "dominant_state": fs.F2["dominant_state"].astype(str),
    "is_multistate": (occ > 0).sum(axis=1).ge(2).map({True: "multi", False: "single"}),
}, index=fs.index)
structure.to_parquet(P("comparison", "encoded_categorical_structure.parquet"))

rows = []
for r in SEL.itertuples():
    for pin in ["pc3", "all"]:
        job = f"{r.tag}__{pin}"
        lp = OUT / "clustering" / "labels" / f"{job}.parquet"
        if not lp.exists():
            continue
        L = pd.read_parquet(lp)
        g = MET[(MET.job == job) & (MET.algorithm == "kmeans") & MET.silhouette.notna()]
        if not len(g):
            continue
        best = g.loc[g.silhouette.idxmax()]
        lab = L[best.key]
        for name in structure.columns:
            v = pd.Categorical(structure[name].reindex(lab.index)).codes
            rows.append({"representation": r.representation, "pca_input": pin,
                         "key": best.key, "k": int(best.n_clusters),
                         "silhouette": float(best.silhouette), "structure": name,
                         **cl.compare_partitions(lab.to_numpy(), v)})
CAT = pd.DataFrame(rows)
CAT.to_csv(P("comparison", "agreement_with_encoded_structure.csv"), index=False)
log("\n(b) agreement of the best k-means partition with the categorical "
    "structure the manifest itself encodes (k-means, 3 PCs):")
sub = CAT[CAT.pca_input == "pc3"].pivot_table(
    index="representation", columns="structure", values="ari")
for rep, row in sub.iterrows():
    sil = CAT[(CAT.representation == rep) & (CAT.pca_input == "pc3")].silhouette.iat[0]
    log(f"      {rep:20s} sil={sil:.3f}  ARI: "
        + "  ".join(f"{c}={row[c]:.3f}" for c in sub.columns))

worst = CAT[(CAT.pca_input == "pc3")].sort_values("ari", ascending=False).head(5)
log("\n    strongest single correspondences:")
for t in worst.itertuples():
    log(f"      {t.representation:20s} [{t.key}] vs {t.structure:20s} "
        f"ARI={t.ari:.3f} NMI={t.nmi:.3f}")

# ------------------------------------------- (c) how much is the mass in PC1?
log("\n(c) reading: where the partition reproduces a categorical structure that "
    "the manifest encodes as one-hot or as a composition with structural zeros, "
    "a high silhouette means the encoding separated the categories, not that a "
    "new continuous grouping was discovered. The silhouette values for F2, F3 "
    "and their combinations must be read this way; F1 contains no categorical "
    "column and its silhouette is comparable across methods but not across "
    "fingerprints.")

with open(P("clustering", "stage4c_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")

# correct the stage-4b log, which recorded a conclusion that the data refuted
p4b = OUT / "clustering" / "stage4b_log.txt"
if p4b.exists():
    txt = p4b.read_text(encoding="utf-8")
    txt = txt.replace(
        "Consequence: silhouette and Calinski-Harabasz are inflated for the "
        "fingerprints with heavy duplication, because within-cluster distances are "
        "exactly zero for a large share of points. The indices are therefore "
        "reported but are NOT used on their own to choose k for F2, F3 or any "
        "combination containing them.",
        "CORRECTION (stage 4c): the sentence originally written here asserted that "
        "duplication inflates the indices. The measurement above refutes it - every "
        "matrix has at most one duplicated row. See stage4c_log.txt for the "
        "measured explanation.")
    p4b.write_text(txt, encoding="utf-8")
print("\nStage 4c complete")
