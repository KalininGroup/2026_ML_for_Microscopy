"""Stage 15 - cluster the preprocessing variants that the main grid skipped.

Stage 4 clustered the canonical, block-weighted and redundancy-reduced
matrices only.  The robust-scaling, compositional-treatment and
no-transformation matrices were built and projected but never clustered, so
three of the requested sensitivity axes - scaling, compositional treatment and
marginal transformation - had no evidence behind them.  This stage closes that
gap; the PCA fits already exist and are reused.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd

from vfp import cluster as cl
from vfp.config import OUT, RunConfig, ensure_out

CONFIGS = ["robust", "composition_raw", "composition_ilr", "untransformed",
           "no_entropy", "group_weighted"]
PCA_INPUTS = ["all", "pc3"]

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
RANK = pd.read_csv(OUT / "pca" / "component_selection.csv").set_index("tag")
HDBSCAN_GRID = [(m, s) for m in cfg.hdbscan_min_cluster_sizes
                for s in cfg.hdbscan_min_samples]

jobs = []
for r in INV[INV.config.isin(CONFIGS)].itertuples():
    for pin in PCA_INPUTS:
        jobs.append({"tag": r.tag, "representation": r.representation,
                     "config": r.config, "pca_input": pin,
                     "p_total": int(r.n_columns)})
print(f"{len(jobs)} clustering jobs over {len(CONFIGS)} preprocessing variants")


def one(job: dict) -> pd.DataFrame:
    tag, pin = job["tag"], job["pca_input"]
    p_total = job["p_total"]
    n = p_total if pin == "all" else min(3, p_total)
    if n >= p_total:
        Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{tag}.parquet")
        X, idx = Z.to_numpy(dtype=float), Z.index
    else:
        S = pd.read_parquet(OUT / "pca" / "scores" / f"{tag}.parquet")
        X, idx = S.iloc[:, :n].to_numpy(), S.index
    M, labels = cl.sweep(X, cfg.k_range, cfg.seed, HDBSCAN_GRID)
    M["tag"], M["representation"] = tag, job["representation"]
    M["level"] = job["representation"].split(":")[0]
    M["config"], M["pca_input"] = job["config"], pin
    M["n_components"], M["p_total"] = n, p_total
    M["job"] = f"{tag}__{pin}"
    L = pd.DataFrame(labels, index=idx)
    L.index.name = "track_id"
    L.to_parquet(P("clustering", "labels", f"{tag}__{pin}.parquet"))
    return M


R = ck.run_checkpointed(
    jobs, one, OUT / "clustering" / "_checkpoints_variants",
    lambda j: f"var__{j['tag']}__{j['pca_input']}",
    n_jobs=4, label="variants")
R = R[R.get("algorithm").notna()] if "algorithm" in R.columns else R
R.to_csv(P("clustering", "cluster_metrics_variants.csv"), index=False)

COMB = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
COMB = COMB[~COMB.config.isin(CONFIGS)]
R2 = R.copy()
R2["approach"] = "A"
COMB = pd.concat([COMB, R2], ignore_index=True)
COMB.to_csv(OUT / "clustering" / "cluster_metrics_combined.csv", index=False)
print(f"{len(R)} partitions added; combined metrics table now {len(COMB)} rows")
print("Stage 15 complete")
