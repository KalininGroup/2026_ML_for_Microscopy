"""Stage 4 - clustering of the independent and combined fingerprints.

Grid
----
representation  7 fingerprint combinations x {primary, extended}
preprocessing   canonical for every combination; additionally block-weighted
                and redundancy-reduced for the multi-block combinations
PCA input       all components (= no PCA, verified isometric), 2 PCs, 3 PCs,
                and the number of components reaching 90% of the variance
algorithm       k-means and Ward for k = 2..10, Gaussian mixtures (full and
                diagonal) for k = 2..10, HDBSCAN over a min_cluster_size x
                min_samples grid

The sensitivity preprocessing configurations are run on a reduced PCA-input
set ({all, 3 PCs}) to keep the grid tractable; this prioritisation is recorded
in clustering/grid_definition.csv rather than left implicit.

Usage:  python s4_cluster.py [--pilot] [--level primary|extended|both]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import cluster as cl
from vfp.config import OUT, RunConfig, ensure_out

ap = argparse.ArgumentParser()
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--level", default="both", choices=["primary", "extended", "both"])
ap.add_argument("--n-jobs", type=int, default=None)
args = ap.parse_args()

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
RANK = pd.read_csv(OUT / "pca" / "component_selection.csv").set_index("tag")

FULL_PCA_INPUTS = ["all", "pc2", "pc3", "pc90"]
SENS_PCA_INPUTS = ["all", "pc3"]
MAIN_CONFIG = "canonical"
SENS_CONFIGS = ["canonical_weighted", "reduced"]
HDBSCAN_GRID = [(m, s) for m in cfg.hdbscan_min_cluster_sizes
                for s in cfg.hdbscan_min_samples]


def build_tasks(levels) -> pd.DataFrame:
    rows = []
    for r in INV.itertuples():
        level = r.representation.split(":")[0]
        if level not in levels:
            continue
        if r.config == MAIN_CONFIG:
            inputs = FULL_PCA_INPUTS
        elif r.config in SENS_CONFIGS:
            inputs = SENS_PCA_INPUTS
        else:
            continue
        for pin in inputs:
            if pin == "pc2" and r.n_columns < 2:
                continue
            rows.append({"tag": r.tag, "representation": r.representation,
                         "level": level, "config": r.config, "pca_input": pin,
                         "p_total": r.n_columns})
    T = pd.DataFrame(rows)
    T["n_components"] = [
        {"all": RANK.loc[t, "p"], "pc2": 2, "pc3": 3,
         "pc90": RANK.loc[t, "n_for_90pct"]}[pin]
        for t, pin in zip(T.tag, T.pca_input)]
    T = T.drop_duplicates(subset=["tag", "n_components"]).reset_index(drop=True)
    T["job"] = T.tag + "__" + T.pca_input
    return T


def load_matrix(tag: str, n_components: int, p_total: int) -> np.ndarray:
    if n_components >= p_total:
        Z = pd.read_parquet(OUT / "preprocessing" / "matrices" / f"{tag}.parquet")
        return Z.to_numpy(dtype=float), Z.index
    S = pd.read_parquet(OUT / "pca" / "scores" / f"{tag}.parquet")
    return S.iloc[:, :n_components].to_numpy(dtype=float), S.index


def run_one(task: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    X, idx = load_matrix(task["tag"], int(task["n_components"]), int(task["p_total"]))
    t0 = time.time()
    M, labels = cl.sweep(X, cfg.k_range, cfg.seed, HDBSCAN_GRID)
    M["seconds"] = time.time() - t0
    for k, v in task.items():
        M[k] = v
    L = pd.DataFrame(labels, index=idx)
    L.index.name = "track_id"
    L.to_parquet(P("clustering", "labels", f"{task['job']}.parquet"))
    return M, pd.DataFrame()


TASKS = build_tasks(["primary", "extended"] if args.level == "both" else [args.level])
TASKS.to_csv(P("clustering", "grid_definition.csv"), index=False)
print(f"{len(TASKS)} clustering jobs "
      f"({len(cfg.k_range)} k-values x 4 partitional algorithms + "
      f"{len(HDBSCAN_GRID)} HDBSCAN settings each)")

if args.pilot:
    t = TASKS[TASKS.job == "primary__F1F2F3__canonical__pc3"]
    t = t.iloc[0] if len(t) else TASKS.iloc[0]
    print("pilot:", t.job)
    t0 = time.time()
    M, _ = run_one(t.to_dict())
    el = time.time() - t0
    print(M[["key", "n_clusters", "silhouette", "calinski_harabasz",
             "davies_bouldin", "bic", "noise_fraction"]].to_string(index=False))
    print(f"\npilot took {el:.1f} s -> full grid approx "
          f"{el * len(TASKS) / 60:.0f} min serial, "
          f"{el * len(TASKS) / 60 / max(1, cfg.n_jobs):.0f} min on {cfg.n_jobs} workers")
    sys.exit(0)

n_jobs = args.n_jobs or cfg.n_jobs
t0 = time.time()
res = Parallel(n_jobs=n_jobs, verbose=5, backend="loky")(
    delayed(run_one)(t) for t in TASKS.to_dict("records"))
MET = pd.concat([r[0] for r in res], ignore_index=True)
MET.to_csv(P("clustering", "cluster_metrics_all.csv"), index=False)
print(f"\n{len(MET)} fitted partitions in {(time.time()-t0)/60:.1f} min "
      f"-> clustering/cluster_metrics_all.csv")
