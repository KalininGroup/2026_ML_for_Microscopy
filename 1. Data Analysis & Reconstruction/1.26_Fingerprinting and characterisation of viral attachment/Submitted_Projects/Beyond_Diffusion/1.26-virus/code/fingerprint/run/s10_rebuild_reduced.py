"""Stage 10 - rebuild the redundancy-reduced representations under the
corrected rule, and recluster only those.

The first implementation of `reduce_redundancy()` removed every column in the
drop dictionary as soon as a representation contained two blocks, without
checking that the duplicated counterpart was present.  Stage 9 established
the corrected rule.  Only the `reduced` matrices are affected: the canonical,
weighted, robust, composition and Approach B results used the full manifests
and remain valid.  Nothing else is recomputed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck          # sets thread limits before numpy

import joblib
import numpy as np
import pandas as pd

from vfp import cluster as cl, io, manifests, pca_tools as pt
from vfp.config import OUT, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
HDBSCAN_GRID = [(m, s) for m in cfg.hdbscan_min_cluster_sizes
                for s in cfg.hdbscan_min_samples]

PLAN = manifests.reduction_plan()
PLAN.to_csv(P("manifests", "redundancy_reduction_plan.csv"), index=False)
pd.concat([manifests.drops_frame("primary"), manifests.drops_frame("extended")]
          ).to_csv(P("manifests", "redundancy_drops.csv"), index=False)
print(PLAN.to_string(index=False))

# ------------------------------------------- retire the superseded matrices
INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
old = INV[INV.config == "reduced"]
retired = P("preprocessing", "superseded_reduced_matrices")
retired.mkdir(parents=True, exist_ok=True)
moved = []
for t in old.tag:
    src = OUT / "preprocessing" / "matrices" / f"{t}.parquet"
    if src.exists():
        src.replace(retired / f"{t}.parquet")
        moved.append(t)
    for sub in ("clustering/labels", "pca/scores"):
        q = OUT / sub / (f"{t}__pc3.parquet" if sub.endswith("labels")
                         else f"{t}.parquet")
        if q.exists():
            q.replace(retired / f"{Path(sub).name}__{q.name}")
    for pin in ("all", "pc3"):
        q = OUT / "clustering" / "labels" / f"{t}__{pin}.parquet"
        if q.exists():
            q.replace(retired / f"labels__{t}__{pin}.parquet")
print(f"\nretired {len(moved)} superseded 'reduced' matrices to "
      f"preprocessing/superseded_reduced_matrices/ (nothing deleted)")
INV = INV[INV.config != "reduced"].copy()

# ---------------------------------------------------- rebuild and recluster
def population(level: str) -> pd.Index:
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


new_rows, metrics = [], []
for r in PLAN[PLAN.reduced_differs_from_full].itertuples():
    specs, removed = manifests.reduce_redundancy(
        manifests.combo_specs(r.combination, r.level), r.level)
    idx = population(r.level)
    pp = Preprocessor(specs, PreprocessOptions())
    Z = pp.fit_transform(fs, idx)
    tag = f"{r.level}__{r.combination.replace('+','')}__reduced"
    Z.to_parquet(P("preprocessing", "matrices", f"{tag}.parquet"))
    joblib.dump(pp, P("models", "preprocessors", f"{tag}.joblib"))
    pp.report().to_csv(P("preprocessing", "reports", f"{tag}.csv"), index=False)

    p = pt.fit_pca(Z, cfg.seed)
    joblib.dump(p, P("models", "pca", f"{tag}.joblib"))
    V = pt.variance_table(p)
    V.insert(0, "tag", tag)
    V.insert(1, "representation", f"{r.level}:{r.combination}")
    V.insert(2, "config", "reduced")
    V.to_csv(P("pca", "variance", f"{tag}.csv"), index=False)
    pt.loadings(p, Z).to_csv(P("pca", "loadings", f"{tag}.csv"))
    pt.correlation_loadings(p, Z).to_csv(P("pca", "correlation_loadings", f"{tag}.csv"))
    pt.scores(p, Z).to_parquet(P("pca", "scores", f"{tag}.parquet"))

    new_rows.append({"representation": f"{r.level}:{r.combination}",
                     "config": "reduced", "tag": tag, "n_rows": Z.shape[0],
                     "n_columns": Z.shape[1], "dropped_constant": "",
                     "composition": "hellinger", "scaler": "standard",
                     "block_weighting": False, "weight_unit": "",
                     "include_entropy": "occupancy_entropy" not in removed,
                     "transforms": True, "removed_redundant": ";".join(removed),
                     "max_abs_value": float(np.abs(Z.to_numpy()).max()),
                     "n_for_90pct": pt.n_components_for(p, 0.90),
                     "p": Z.shape[1]})

    for pin, n in [("all", Z.shape[1]), ("pc3", min(3, Z.shape[1])),
                   ("pc90", pt.n_components_for(p, 0.90))]:
        X = (Z.to_numpy(dtype=float) if n >= Z.shape[1]
             else pt.scores(p, Z, n).to_numpy())
        job = f"{tag}__{pin}"
        M, labels = cl.sweep(X, cfg.k_range, cfg.seed, HDBSCAN_GRID)
        M["job"], M["tag"] = job, tag
        M["representation"], M["level"] = f"{r.level}:{r.combination}", r.level
        M["config"], M["pca_input"] = "reduced", pin
        M["n_components"], M["p_total"] = n, Z.shape[1]
        metrics.append(M)
        L = pd.DataFrame(labels, index=Z.index)
        L.index.name = "track_id"
        L.to_parquet(P("clustering", "labels", f"{job}.parquet"))
    print(f"  rebuilt {tag}: p={Z.shape[1]} (removed {removed or 'nothing'})")

NEW = pd.DataFrame(new_rows)
INV = pd.concat([INV, NEW[INV.columns.intersection(NEW.columns)]], ignore_index=True)
INV.to_csv(OUT / "preprocessing" / "matrix_inventory.csv", index=False)

MR = pd.concat(metrics, ignore_index=True)
MR.to_csv(P("clustering", "cluster_metrics_reduced_corrected.csv"), index=False)

# refresh the combined metrics table, replacing the superseded reduced rows
COMB = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
COMB = COMB[COMB.config != "reduced"]
MR2 = MR.copy()
MR2["approach"] = "A"
COMB = pd.concat([COMB, MR2], ignore_index=True)
COMB.to_csv(OUT / "clustering" / "cluster_metrics_combined.csv", index=False)
print(f"\n{len(MR)} partitions refitted; combined metrics table now "
      f"{len(COMB)} rows")

# also refresh the per-component-count record for the new tags
RANK = pd.read_csv(OUT / "pca" / "component_selection.csv")
RANK = RANK[~RANK.tag.isin(NEW.tag)]
add = []
for r in NEW.itertuples():
    V = pd.read_csv(OUT / "pca" / "variance" / f"{r.tag}.csv")
    ev = V.eigenvalue.to_numpy()
    rr = ev / ev.sum()
    add.append({"tag": r.tag, "representation": r.representation,
                "config": "reduced", "p": r.n_columns, "n": r.n_rows,
                "pc1_pct": 100 * rr[0], "pc1_2_pct": 100 * rr[:2].sum(),
                "pc1_3_pct": 100 * rr[:3].sum(),
                "n_for_80pct": int(np.searchsorted(np.cumsum(rr), .80) + 1),
                "n_for_90pct": int(np.searchsorted(np.cumsum(rr), .90) + 1),
                "n_for_95pct": int(np.searchsorted(np.cumsum(rr), .95) + 1)})
pd.concat([RANK, pd.DataFrame(add)], ignore_index=True).to_csv(
    OUT / "pca" / "component_selection.csv", index=False)
print("Stage 10 complete")
