"""Stage 4b - diagnostics for two anomalies in the stage-4 grid.

(1) Discreteness.  Several fingerprints contain large sets of exactly or
    nearly coincident points, because most trajectories occupy a single
    DC-MSS state and the state-based and temporal descriptors are then
    structurally degenerate.  Silhouette and Calinski-Harabasz are inflated
    when a "cluster" is a pile of identical points, so the amount of
    duplication has to be quantified before any index is interpreted.

(2) BIC.  The Gaussian-mixture BIC decreases monotonically to the edge of the
    searched range for every representation, i.e. it selects no model.  The
    range is extended here to confirm that this is monotone behaviour rather
    than a minimum just outside k = 10.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vfp import cluster as cl
from vfp.config import OUT, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
SEL = INV[INV.config == "canonical"]

# ------------------------------------------------------------ 1. discreteness
rows = []
for r in SEL.itertuples():
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.tag}.parquet")
    A = np.round(Z.to_numpy(dtype=float), 9)
    uniq, counts = np.unique(A, axis=0, return_counts=True)
    # nearest-neighbour distance: how many points have an exact duplicate
    rows.append({
        "representation": r.representation, "tag": r.tag,
        "n": len(A), "p": A.shape[1],
        "n_distinct_rows": int(len(uniq)),
        "pct_distinct": 100 * len(uniq) / len(A),
        "largest_duplicate_group": int(counts.max()),
        "pct_in_largest_group": 100 * counts.max() / len(A),
        "pct_in_duplicate_groups": 100 * counts[counts > 1].sum() / len(A),
    })
D = pd.DataFrame(rows).sort_values("pct_distinct")
D.to_csv(P("clustering", "discreteness_diagnostics.csv"), index=False)
log("coincident points in the preprocessed matrices (canonical):")
for t in D.itertuples():
    log(f"  {t.representation:20s} n={t.n} p={t.p:2d}  distinct rows="
        f"{t.n_distinct_rows:5d} ({t.pct_distinct:5.1f}%)  largest identical "
        f"group={t.largest_duplicate_group:5d} ({t.pct_in_largest_group:4.1f}%)  "
        f"in any duplicate group={t.pct_in_duplicate_groups:5.1f}%")
log("Consequence: silhouette and Calinski-Harabasz are inflated for the "
    "fingerprints with heavy duplication, because within-cluster distances are "
    "exactly zero for a large share of points. The indices are therefore "
    "reported but are NOT used on their own to choose k for F2, F3 or any "
    "combination containing them.")

# Silhouette recomputed on distinct rows only, for the leading partitions
MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_all.csv")
adj = []
for r in SEL.itertuples():
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{r.tag}.parquet")
    for pin, n in [("pc3", 3), ("all", Z.shape[1])]:
        job = f"{r.tag}__{pin}"
        lp = OUT / "clustering" / "labels" / f"{job}.parquet"
        if not lp.exists():
            continue
        L = pd.read_parquet(lp)
        if pin == "pc3":
            X = pd.read_parquet(OUT / "pca" / "scores" /
                                f"{r.tag}.parquet").iloc[:, :3].to_numpy()
        else:
            X = Z.to_numpy(dtype=float)
        A = np.round(X, 9)
        _, first = np.unique(A, axis=0, return_index=True)
        keep = np.zeros(len(A), dtype=bool)
        keep[first] = True
        g = MET[(MET.job == job) & (MET.algorithm == "kmeans") & MET.silhouette.notna()]
        if not len(g):
            continue
        best = g.loc[g.silhouette.idxmax()]
        lab = L[best.key].to_numpy()
        res = cl.ClusterResult("kmeans", {}, lab[keep])
        m = cl.internal_metrics(X[keep], res, cfg.seed)
        adj.append({"representation": r.representation, "pca_input": pin,
                    "key": best.key, "k": int(best.n_clusters),
                    "silhouette_all_points": float(best.silhouette),
                    "n_distinct": int(keep.sum()),
                    "silhouette_distinct_only": m["silhouette"],
                    "ch_all_points": float(best.calinski_harabasz),
                    "ch_distinct_only": m["calinski_harabasz"]})
ADJ = pd.DataFrame(adj)
ADJ.to_csv(P("clustering", "silhouette_duplicate_adjusted.csv"), index=False)
drop = (ADJ.silhouette_all_points - ADJ.silhouette_distinct_only)
log(f"\nsilhouette recomputed on distinct rows only (k-means, best k): median "
    f"drop = {drop.median():.3f}, maximum drop = {drop.max():.3f} "
    f"({ADJ.loc[drop.idxmax(), 'representation']} / "
    f"{ADJ.loc[drop.idxmax(), 'pca_input']})")

# ------------------------------------------------------------- 2. extended k
K_EXT = list(range(2, 31))
bic_rows = []
for rep_tag in ["primary__F1F2F3__canonical", "extended__F1F2F3__canonical",
                "primary__F2__canonical", "primary__F3__canonical"]:
    Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{rep_tag}.parquet")
    X = Z.to_numpy(dtype=float)
    for k in K_EXT:
        try:
            res = cl.fit_gmm(X, k, "full", cfg.seed, n_init=3)
        except Exception as e:
            bic_rows.append({"tag": rep_tag, "k": k, "error": str(e)})
            continue
        bic_rows.append({"tag": rep_tag, "k": k,
                         "bic": float(res.model.bic(X)),
                         "aic": float(res.model.aic(X)),
                         "log_likelihood": float(res.model.score(X) * len(X)),
                         "n_parameters": int(res.model._n_parameters())})
B = pd.DataFrame(bic_rows)
B.to_csv(P("clustering", "bic_extended_k.csv"), index=False)
log("\nGaussian-mixture BIC over an extended range (k = 2..30, full covariance):")
for tag, g in B.groupby("tag"):
    g = g.dropna(subset=["bic"])
    kmin = int(g.loc[g.bic.idxmin(), "k"])
    log(f"  {tag:32s} minimum at k={kmin}"
        + ("  (still at the edge of the range: BIC does not select a model)"
           if kmin == max(K_EXT) else ""))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for tag, g in B.groupby("tag"):
    ax[0].plot(g.k, g.bic, "o-", ms=3, label=tag)
    ax[1].plot(g.k, g.log_likelihood, "o-", ms=3, label=tag)
ax[0].set_xlabel("k"); ax[0].set_ylabel("BIC"); ax[0].set_title("BIC, full covariance")
ax[1].set_xlabel("k"); ax[1].set_ylabel("log likelihood")
ax[1].set_title("log likelihood")
ax[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(P("figures", "clustering", "bic_extended_k.png"), dpi=150)
plt.close(fig)

# ------------------------------------------------------------ 3. gap statistic
gap_rows = []
for rep_tag in ["primary__F1F2F3__canonical", "extended__F1F2F3__canonical"]:
    S = pd.read_parquet(OUT / "pca" / "scores" / f"{rep_tag}.parquet").iloc[:, :3]
    g = cl.gap_statistic(S.to_numpy(), cfg.k_range, n_refs=20, seed=cfg.seed)
    g.insert(0, "tag", rep_tag)
    gap_rows.append(g)
G = pd.concat(gap_rows, ignore_index=True)
G.to_csv(P("clustering", "gap_statistic.csv"), index=False)
for tag, g in G.groupby("tag"):
    g = g.reset_index(drop=True)
    sel = None
    for i in range(len(g) - 1):
        if g.gap[i] >= g.gap[i + 1] - g.sk[i + 1]:
            sel = int(g.k[i])
            break
    log(f"gap statistic [{tag}] (3 PCs): first k with "
        f"gap(k) >= gap(k+1) - s(k+1) is k={sel}")

with open(P("clustering", "stage4b_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 4b complete")
