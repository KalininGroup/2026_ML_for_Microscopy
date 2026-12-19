"""Stage 6c - sensitivity of the partition to preprocessing, scaling and the
number of retained components.

These are comparisons between partitions that already exist, so nothing is
refitted.  For each representation and algorithm the partition obtained under
one choice is compared with the partition obtained under another, on the
trajectories both saw.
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

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
MET = MET[MET.silhouette.notna()]

CACHE: dict[str, pd.DataFrame] = {}


def labels(job: str, key: str) -> pd.Series:
    if job not in CACHE:
        CACHE[job] = pd.read_parquet(OUT / "clustering" / "labels" / f"{job}.parquet")
    return CACHE[job][key]


def best(rep: str, config: str, pin: str, algo: str):
    g = MET[(MET.representation == rep) & (MET.config == config)
            & (MET.pca_input == pin) & (MET.algorithm == algo)]
    if not len(g):
        return None
    return g.loc[g.silhouette.idxmax()]


ALGOS = ["kmeans", "ward", "gmm", "hdbscan"]
REPS = sorted(MET.representation.unique())


def compare(rep, algo, a_cfg, a_pin, b_cfg, b_pin, axis):
    ra, rb = best(rep, a_cfg, a_pin, algo), best(rep, b_cfg, b_pin, algo)
    if ra is None or rb is None:
        return None
    la, lb = labels(ra.job, ra.key), labels(rb.job, rb.key)
    common = la.index.intersection(lb.index)
    m = cl.compare_partitions(la.loc[common].to_numpy(), lb.loc[common].to_numpy())
    return {"representation": rep, "level": rep.split(":")[0], "algorithm": algo,
            "axis": axis, "setting_a": f"{a_cfg}/{a_pin}",
            "setting_b": f"{b_cfg}/{b_pin}", "k_a": int(ra.n_clusters),
            "k_b": int(rb.n_clusters), "silhouette_a": float(ra.silhouette),
            "silhouette_b": float(rb.silhouette), "n_common": len(common), **m}


rows = []
# --- scaling: standard vs robust
for rep in REPS:
    for algo in ALGOS:
        for pin in ["all", "pc3"]:
            r = compare(rep, algo, "canonical", pin, "robust", pin, "scaling")
            if r:
                rows.append(r)
# --- block weighting
for rep in REPS:
    for algo in ALGOS:
        for pin in ["all", "pc3"]:
            r = compare(rep, algo, "canonical", pin, "canonical_weighted", pin,
                        "block_weighting")
            if r:
                rows.append(r)
# --- redundancy reduction
for rep in REPS:
    for algo in ALGOS:
        for pin in ["all", "pc3"]:
            r = compare(rep, algo, "canonical", pin, "reduced", pin,
                        "redundancy_reduction")
            if r:
                rows.append(r)
# --- compositional treatment
for rep in REPS:
    for algo in ALGOS:
        for b in ["composition_raw", "composition_ilr"]:
            r = compare(rep, algo, "canonical", "pc3", b, "pc3", "composition")
            if r:
                rows.append(r)
# --- transformations on/off
for rep in REPS:
    for algo in ALGOS:
        r = compare(rep, algo, "canonical", "pc3", "untransformed", "pc3",
                    "transformations")
        if r:
            rows.append(r)
# --- number of components
for rep in REPS:
    for algo in ALGOS:
        for a, b in [("all", "pc90"), ("all", "pc3"), ("all", "pc2"),
                     ("pc90", "pc3"), ("pc3", "pc2")]:
            r = compare(rep, algo, "canonical", a, "canonical", b, "n_components")
            if r:
                rows.append(r)

S = pd.DataFrame(rows)
S.to_csv(P("stability", "preprocessing_sensitivity.csv"), index=False)

log("Sensitivity of the partition to analytical choices (ARI between the "
    "partitions obtained under the two settings; 1.0 = the choice does not "
    "matter):")
for axis, g in S.groupby("axis"):
    log(f"\n  {axis}: median ARI = {g.ari.median():.3f}, "
        f"range {g.ari.min():.3f}-{g.ari.max():.3f}, n = {len(g)}")
    sub = g.groupby("setting_b").ari.median().sort_values()
    for k, v in sub.items():
        log(f"      vs {k:28s} median ARI {v:.3f}")

log("\nby algorithm:")
for algo, g in S.groupby("algorithm"):
    log(f"  {algo:9s} median ARI {g.ari.median():.3f} over all axes")

log("\nleast robust combinations (lowest ARI):")
for t in S.nsmallest(12, "ari").itertuples():
    log(f"  {t.representation:20s} {t.algorithm:9s} {t.axis:22s} "
        f"{t.setting_a} vs {t.setting_b}: ARI={t.ari:.3f} "
        f"(k {t.k_a} vs {t.k_b})")

# per-representation summary for the report
piv = S.pivot_table(index="representation", columns="axis", values="ari",
                    aggfunc="median")
piv.to_csv(P("stability", "preprocessing_sensitivity_by_representation.csv"))
log("\nmedian ARI per representation and axis:")
log(piv.round(3).to_string())

with open(P("stability", "stage6c_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 6c complete")
