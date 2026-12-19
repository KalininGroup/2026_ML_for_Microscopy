"""Stage 6 - cluster stability.

Three perturbations, each refitting the entire chain (preprocessing, PCA,
clustering) inside the resample so that no information leaks from the full
dataset:

  seeds         repeated initialisation of the stochastic algorithms
  subsampling   random 80% subsets of trajectories
  well hold-out leave-one-well-out, the only resampling that respects the
                experimental grouping (trajectories from one well are not
                independent replicates)

Agreement is measured on the trajectories present in both partitions.
A co-association (consensus) matrix over the subsamples gives a per-cluster
stability score.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import cluster as cl, io, manifests, pca_tools as pt
from vfp.config import OUT, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


# ------------------------------------------------------- candidate selection
# Deterministic rule, fixed before looking at stability: for every
# representation under the canonical preprocessing and the two main PCA
# inputs, take each algorithm at its silhouette-selected k.
MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
cand = MET[(MET.config == "canonical") & MET.pca_input.isin(["all", "pc3"])
           & MET.silhouette.notna()]
rows = []
for (job, algo), g in cand.groupby(["job", "algorithm"]):
    r = g.loc[g.silhouette.idxmax()]
    rows.append({"job": job, "representation": r.representation, "level": r.level,
                 "pca_input": r.pca_input, "n_components": int(r.n_components),
                 "algorithm": algo, "key": r.key, "k": int(r.n_clusters),
                 "silhouette": r.silhouette})
CAND = pd.DataFrame(rows).sort_values(["representation", "pca_input", "algorithm"])
CAND.to_csv(P("stability", "stability_candidates.csv"), index=False)
log(f"stability candidates: {len(CAND)} (canonical preprocessing, "
    f"PCA inputs 'all' and 'pc3', every algorithm at its silhouette-selected k)")

HDB_PARAMS = {}
for r in CAND[CAND.algorithm == "hdbscan"].itertuples():
    parts = r.key.split("_")
    HDB_PARAMS[r.job] = (int(parts[1][3:]), int(parts[2][2:]))


def population(level: str) -> pd.Index:
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


def refit(level: str, combo: str, idx: pd.Index, n_components: int,
          algorithm: str, k: int, seed: int, job: str) -> pd.Series:
    """Refit preprocessing + PCA + clustering on ``idx`` only."""
    specs = manifests.combo_specs(combo, level)
    pp = Preprocessor(specs, PreprocessOptions())
    Z = pp.fit_transform(fs, idx)
    if n_components < Z.shape[1]:
        X = pt.scores(pt.fit_pca(Z, seed), Z, n_components).to_numpy()
    else:
        X = Z.to_numpy(dtype=float)
    if algorithm == "kmeans":
        res = cl.fit_kmeans(X, k, seed)
    elif algorithm == "ward":
        res = cl.fit_ward(X, k)
    elif algorithm == "gmm":
        res = cl.fit_gmm(X, k, "full", seed)
    else:
        mcs, ms = HDB_PARAMS.get(job, (100, 25))
        res = cl.fit_hdbscan(X, mcs, ms)
    return pd.Series(res.labels, index=Z.index)


BASE: dict[str, pd.Series] = {}
for r in CAND.itertuples():
    L = pd.read_parquet(OUT / "clustering" / "labels" / f"{r.job}.parquet")
    BASE[f"{r.job}|{r.key}"] = L[r.key]


def agreement(a: pd.Series, b: pd.Series) -> dict:
    common = a.index.intersection(b.index)
    return cl.compare_partitions(a.loc[common].to_numpy(), b.loc[common].to_numpy())


# ------------------------------------------------------------- 1. seeds
seed_rows = []
for r in CAND[CAND.algorithm.isin(["kmeans", "gmm"])].itertuples():
    combo = r.representation.split(":")[1]
    idx = population(r.level)
    labs = [refit(r.level, combo, idx, r.n_components, r.algorithm, r.k,
                  cfg.seed + i, r.job) for i in range(10)]
    aris = [cl.compare_partitions(labs[i].to_numpy(), labs[j].to_numpy())["ari"]
            for i in range(len(labs)) for j in range(i + 1, len(labs))]
    seed_rows.append({"job": r.job, "algorithm": r.algorithm, "k": r.k,
                      "n_seeds": len(labs), "mean_pairwise_ari": float(np.mean(aris)),
                      "min_pairwise_ari": float(np.min(aris)),
                      "sd_pairwise_ari": float(np.std(aris, ddof=1))})
SEED = pd.DataFrame(seed_rows)
SEED.to_csv(P("stability", "seed_stability.csv"), index=False)
log(f"seed stability: median mean-pairwise ARI = {SEED.mean_pairwise_ari.median():.3f}, "
    f"worst = {SEED.mean_pairwise_ari.min():.3f} "
    f"({SEED.loc[SEED.mean_pairwise_ari.idxmin(), 'job']})")


# ------------------------------------------------------- 2. subsampling
def subsample_job(r, n_rep: int):
    combo = r.representation.split(":")[1]
    idx = population(r.level)
    base = BASE[f"{r.job}|{r.key}"]
    rng = np.random.default_rng(cfg.seed)
    aris, coassoc_n, coassoc_s = [], None, None
    members = {}
    for i in range(n_rep):
        sub = pd.Index(rng.choice(idx, size=int(cfg.stability_subsample * len(idx)),
                                  replace=False))
        lab = refit(r.level, combo, idx.intersection(sub), r.n_components,
                    r.algorithm, r.k, cfg.seed, r.job)
        aris.append(agreement(base, lab)["ari"])
        members[i] = lab
    # per-cluster stability: for each base cluster, the mean Jaccard overlap
    # with the best-matching cluster of each subsample partition
    per_cluster = []
    for c in sorted({v for v in base.to_numpy() if v >= 0}):
        ids = set(base.index[base == c])
        best = []
        for lab in members.values():
            avail = ids & set(lab.index)
            if len(avail) < 5:
                continue
            j = 0.0
            for c2 in {v for v in lab.to_numpy() if v >= 0}:
                other = set(lab.index[lab == c2])
                inter = len(avail & other)
                if inter:
                    j = max(j, inter / len(avail | other))
            best.append(j)
        per_cluster.append({"job": r.job, "key": r.key, "cluster": int(c),
                            "n_base": len(ids),
                            "mean_jaccard": float(np.mean(best)) if best else np.nan,
                            "min_jaccard": float(np.min(best)) if best else np.nan})
    return ({"job": r.job, "algorithm": r.algorithm, "k": r.k, "n_repeats": n_rep,
             "mean_ari": float(np.mean(aris)), "sd_ari": float(np.std(aris, ddof=1)),
             "min_ari": float(np.min(aris))}, per_cluster)


res = Parallel(n_jobs=cfg.n_jobs, verbose=5)(
    delayed(subsample_job)(r, cfg.stability_n_repeats) for r in CAND.itertuples())
SUB = pd.DataFrame([x[0] for x in res])
SUB.to_csv(P("stability", "subsample_stability.csv"), index=False)
PC = pd.DataFrame([row for x in res for row in x[1]])
PC.to_csv(P("stability", "per_cluster_stability.csv"), index=False)
log(f"subsampling ({cfg.stability_n_repeats} x {int(100*cfg.stability_subsample)}%, "
    f"whole chain refitted): median ARI = {SUB.mean_ari.median():.3f}, "
    f"range {SUB.mean_ari.min():.3f}-{SUB.mean_ari.max():.3f}")
log(f"per-cluster Jaccard: {int((PC.mean_jaccard < 0.5).sum())} of {len(PC)} "
    f"clusters below 0.5 (unstable), "
    f"{int((PC.mean_jaccard >= 0.75).sum())} at or above 0.75")


# ---------------------------------------------------------- 3. well hold-out
wells = fs.meta["well_id"]


def holdout_job(r):
    combo = r.representation.split(":")[1]
    idx = population(r.level)
    base = BASE[f"{r.job}|{r.key}"]
    out = []
    for w in sorted(wells.unique()):
        keep = idx[wells.reindex(idx).to_numpy() != w]
        lab = refit(r.level, combo, keep, r.n_components, r.algorithm, r.k,
                    cfg.seed, r.job)
        a = agreement(base, lab)
        out.append({"job": r.job, "algorithm": r.algorithm, "held_out_well": w,
                    "n_fit": len(keep), **a})
    return out


hres = Parallel(n_jobs=cfg.n_jobs, verbose=5)(
    delayed(holdout_job)(r) for r in CAND.itertuples())
HO = pd.DataFrame([x for xs in hres for x in xs])
HO.to_csv(P("stability", "well_holdout_stability.csv"), index=False)
S = HO.groupby("job")["ari"].agg(["mean", "min", "std"]).reset_index()
S.to_csv(P("stability", "well_holdout_summary.csv"), index=False)
log(f"leave-one-well-out ({wells.nunique()} wells): median mean ARI = "
    f"{S['mean'].median():.3f}, worst single well-out ARI = {HO.ari.min():.3f} "
    f"(well {HO.loc[HO.ari.idxmin(), 'held_out_well']}, "
    f"{HO.loc[HO.ari.idxmin(), 'job']})")

ALLS = (SUB[["job", "mean_ari"]].rename(columns={"mean_ari": "subsample_ari"})
        .merge(S[["job", "mean"]].rename(columns={"mean": "well_holdout_ari"}), on="job",
               how="outer")
        .merge(SEED[["job", "mean_pairwise_ari"]].rename(
            columns={"mean_pairwise_ari": "seed_ari"}), on="job", how="outer")
        .merge(CAND[["job", "representation", "pca_input", "algorithm", "k",
                     "silhouette"]].drop_duplicates("job"), on="job", how="left"))
ALLS.to_csv(P("stability", "stability_summary.csv"), index=False)

with open(P("stability", "stage6_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 6 complete")
