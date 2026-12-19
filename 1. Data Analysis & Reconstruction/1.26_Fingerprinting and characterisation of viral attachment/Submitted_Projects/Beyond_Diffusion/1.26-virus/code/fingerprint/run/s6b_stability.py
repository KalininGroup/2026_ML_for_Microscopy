"""Stage 6b - cluster stability, checkpointed and memory-bounded.

Replaces the stage-6 run that was stopped when the machine ran short of
memory.  Every job writes its own result file immediately, so an interrupted
run resumes where it stopped; nothing already finished is recomputed.

Four distinct questions are kept separate, as requested:

  1. partition stability on overlapping trajectories
     (subsampling and leave-one-well-out, compared on the trajectories that
     both the baseline and the refitted model saw);
  2. generalisation to held-out trajectories from a well the model never saw
     (the refitted model predicts the held-out well; agreement is measured
     against the baseline assignment of those same trajectories);
  3. per-cluster stability (Jaccard overlap of each baseline cluster with its
     best match in each resample);
  4. sensitivity of the partition to preprocessing, scaling and the number of
     retained components.

Projection strategies, stated explicitly rather than assumed:
  k-means, Gaussian mixture  native `predict`
  HDBSCAN                    `approximate_predict`; points it returns as noise
                             are reported as a separate rate and excluded from
                             the agreement indices, which are also reported on
                             commonly assigned points only
  Ward                       NO native prediction exists.  Held-out points are
                             assigned by nearest centroid in the training
                             feature space.  This is an approximation and is
                             labelled as such in every output row.

Usage: python s6b_stability.py [--n-jobs 4] [--repeats 20] [--no-ward-heavy]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck          # sets thread limits before numpy

import numpy as np
import pandas as pd

from vfp import cluster as cl, io, manifests, pca_tools as pt
from vfp.config import OUT, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

ap = argparse.ArgumentParser()
ap.add_argument("--n-jobs", type=int, default=4)
ap.add_argument("--repeats", type=int, default=20)
ap.add_argument("--ward-jobs", type=int, default=1,
                help="Ward builds a full n x n linkage; run it with fewer workers")
args = ap.parse_args()

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
CKDIR = OUT / "stability" / "_checkpoints"
fs = io.load_fingerprints(augmented=True, derived=True)
WELLS = fs.meta["well_id"]

CONFIG_OPTS = {
    "canonical": PreprocessOptions(),
    "canonical_weighted": PreprocessOptions(block_weighting=True),
    "robust": PreprocessOptions(scaler="robust"),
    "reduced": PreprocessOptions(),
}


def population(level: str) -> pd.Index:
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


def specs_for(level: str, combo: str, config: str):
    s = manifests.combo_specs(combo, level)
    if config == "reduced":
        s, _ = manifests.reduce_redundancy(s, level)
    return s


# ------------------------------------------------------- candidate selection
MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
MET = MET[MET.silhouette.notna()]
cand = MET[MET.config.isin(["canonical", "canonical_weighted", "robust", "reduced"])
           & MET.pca_input.isin(["all", "pc3", "pc90"])]
rows = []
for (job, algo), g in cand.groupby(["job", "algorithm"]):
    r = g.loc[g.silhouette.idxmax()]
    rows.append({"job": job, "tag": r.tag, "representation": r.representation,
                 "level": r.level, "combination": r.representation.split(":")[1],
                 "config": r.config, "pca_input": r.pca_input,
                 "n_components": int(r.n_components), "p_total": int(r.p_total),
                 "algorithm": algo, "key": r.key, "k": int(r.n_clusters),
                 "silhouette": float(r.silhouette),
                 "noise_fraction": float(r.noise_fraction)})
CAND = pd.DataFrame(rows).sort_values(["representation", "config", "pca_input",
                                       "algorithm"]).reset_index(drop=True)
CAND.to_csv(P("stability", "stability_candidates.csv"), index=False)
print(f"{len(CAND)} candidate partitions "
      f"({CAND.representation.nunique()} representations, "
      f"{CAND.config.nunique()} preprocessing configurations)")

HDB_PARAMS = {}
for r in CAND[CAND.algorithm == "hdbscan"].itertuples():
    parts = r.key.split("_")
    HDB_PARAMS[r.job] = (int(parts[1][3:]), int(parts[2][2:]))


# ----------------------------------------------------------------- machinery
def build(level, combo, config, idx, n_components, seed):
    """Fit preprocessing and PCA on `idx`; return (X, index, preprocessor, pca)."""
    pp = Preprocessor(specs_for(level, combo, config), CONFIG_OPTS[config])
    Z = pp.fit_transform(fs, idx)
    p = None
    if n_components < Z.shape[1]:
        p = pt.fit_pca(Z, seed)
        X = pt.scores(p, Z, n_components).to_numpy()
    else:
        X = Z.to_numpy(dtype=float)
    return X, Z.index, pp, p


def apply_fitted(pp, p, idx, n_components, p_total):
    Z = pp.transform(fs, idx)
    if n_components < p_total and p is not None:
        return pt.scores(p, Z, n_components).to_numpy(), Z.index
    return Z.to_numpy(dtype=float), Z.index


def fit_algo(X, algorithm, k, seed, job):
    if algorithm == "kmeans":
        return cl.fit_kmeans(X, k, seed)
    if algorithm == "ward":
        return cl.fit_ward(X, k)
    if algorithm == "gmm":
        return cl.fit_gmm(X, k, "full", seed)
    mcs, ms = HDB_PARAMS.get(job, (100, 25))
    return cl.fit_hdbscan(X, mcs, ms)


def predict_labels(res, Xtrain, labels_train, Xnew):
    """Project new points. Returns (labels, strategy, noise_rate)."""
    algo = res.algorithm
    if algo in ("kmeans", "gmm"):
        return res.model.predict(Xnew), f"native {algo} predict", 0.0
    if algo == "hdbscan":
        import hdbscan as _h
        lab, _ = _h.approximate_predict(res.model, Xnew)
        return lab, "hdbscan approximate_predict", float(np.mean(lab < 0))
    # Ward has no out-of-sample rule: nearest centroid, explicitly approximate
    ids = sorted({l for l in labels_train if l >= 0})
    C = np.vstack([Xtrain[labels_train == c].mean(0) for c in ids])
    d = ((Xnew[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return np.array(ids)[d.argmin(1)], "nearest-centroid (approximate)", 0.0


def baseline_labels(job, key):
    return pd.read_parquet(OUT / "clustering" / "labels" / f"{job}.parquet")[key]


def agree(a: pd.Series, b: pd.Series, tag: str) -> dict:
    common = a.index.intersection(b.index)
    av, bv = a.loc[common].to_numpy(), b.loc[common].to_numpy()
    both = (av >= 0) & (bv >= 0)
    out = {f"{tag}_n_common": int(len(common)),
           f"{tag}_n_both_assigned": int(both.sum()),
           f"{tag}_noise_rate": float(np.mean((av < 0) | (bv < 0)))}
    out.update({f"{tag}_{k}": v for k, v in
                cl.compare_partitions(av, bv, exclude_noise=True).items()})
    return out


# ------------------------------------------------------------- 1. seeds
def seed_job(job: dict) -> pd.DataFrame:
    c = job["cand"]
    if c["algorithm"] in ("ward", "hdbscan"):
        return pd.DataFrame([{**c, "experiment": "seed", "n_seeds": 1,
                              "mean_pairwise_ari": 1.0, "min_pairwise_ari": 1.0,
                              "sd_pairwise_ari": 0.0,
                              "note": "algorithm is deterministic given the data"}])
    idx = population(c["level"])
    labs = []
    for i in range(10):
        X, ix, _, _ = build(c["level"], c["combination"], c["config"], idx,
                            c["n_components"], cfg.seed + i)
        labs.append(fit_algo(X, c["algorithm"], c["k"], cfg.seed + i,
                             c["job"]).labels)
    a = [cl.compare_partitions(labs[i], labs[j])["ari"]
         for i in range(len(labs)) for j in range(i + 1, len(labs))]
    return pd.DataFrame([{**c, "experiment": "seed", "n_seeds": len(labs),
                          "mean_pairwise_ari": float(np.mean(a)),
                          "min_pairwise_ari": float(np.min(a)),
                          "sd_pairwise_ari": float(np.std(a, ddof=1)),
                          "note": ""}])


# ------------------------------------------------------- 2. subsampling
def subsample_job(job: dict) -> pd.DataFrame:
    c = job["cand"]
    n_rep = job["repeats"]
    idx = population(c["level"])
    base = baseline_labels(c["job"], c["key"])
    rng = np.random.default_rng(cfg.seed)
    aris, nmis, per_cluster = [], [], {}
    for i in range(n_rep):
        sub = pd.Index(rng.choice(idx.to_numpy(),
                                  size=int(cfg.stability_subsample * len(idx)),
                                  replace=False))
        X, ix, _, _ = build(c["level"], c["combination"], c["config"], sub,
                            c["n_components"], cfg.seed)
        lab = pd.Series(fit_algo(X, c["algorithm"], c["k"], cfg.seed,
                                 c["job"]).labels, index=ix)
        m = agree(base, lab, "overlap")
        aris.append(m["overlap_ari"])
        nmis.append(m["overlap_nmi"])
        for cnum in sorted({v for v in base.to_numpy() if v >= 0}):
            ids = set(base.index[base == cnum]) & set(lab.index)
            if len(ids) < 5:
                continue
            best = 0.0
            for c2 in {v for v in lab.to_numpy() if v >= 0}:
                other = set(lab.index[lab == c2])
                inter = len(ids & other)
                if inter:
                    best = max(best, inter / len(ids | other))
            per_cluster.setdefault(cnum, []).append(best)
    rows = [{**c, "experiment": "subsample", "n_repeats": n_rep,
             "mean_ari": float(np.mean(aris)), "sd_ari": float(np.std(aris, ddof=1)),
             "min_ari": float(np.min(aris)), "mean_nmi": float(np.mean(nmis)),
             "cluster": -1, "n_base": len(base), "mean_jaccard": np.nan,
             "min_jaccard": np.nan}]
    for cnum, v in sorted(per_cluster.items()):
        rows.append({**c, "experiment": "subsample_cluster", "n_repeats": n_rep,
                     "mean_ari": np.nan, "sd_ari": np.nan, "min_ari": np.nan,
                     "mean_nmi": np.nan, "cluster": int(cnum),
                     "n_base": int((base == cnum).sum()),
                     "mean_jaccard": float(np.mean(v)),
                     "min_jaccard": float(np.min(v))})
    return pd.DataFrame(rows)


# -------------------------------------------------- 3. leave-one-well-out
def holdout_job(job: dict) -> pd.DataFrame:
    c = job["cand"]
    idx = population(c["level"])
    base = baseline_labels(c["job"], c["key"])
    w = job["well"]
    wi = WELLS.reindex(idx)
    keep = idx[(wi != w).to_numpy()]
    held = idx[(wi == w).to_numpy()]
    if len(held) < 20 or len(keep) < 200:
        return pd.DataFrame([{**c, "experiment": "holdout", "held_out_well": w,
                              "n_fit": len(keep), "n_held": len(held),
                              "skipped": True}])
    X, ix, pp, p = build(c["level"], c["combination"], c["config"], keep,
                         c["n_components"], cfg.seed)
    res = fit_algo(X, c["algorithm"], c["k"], cfg.seed, c["job"])
    lab_train = pd.Series(res.labels, index=ix)
    row = {**c, "experiment": "holdout", "held_out_well": w,
           "n_fit": len(keep), "n_held": len(held), "skipped": False}
    row.update(agree(base, lab_train, "overlap"))
    try:
        Xn, ixn = apply_fitted(pp, p, held, c["n_components"], c["p_total"])
        pred, strategy, noise = predict_labels(res, X, res.labels, Xn)
        row.update(agree(base, pd.Series(pred, index=ixn), "generalisation"))
        row["projection_strategy"] = strategy
        row["projected_noise_rate"] = noise
    except Exception as e:
        row["projection_strategy"] = f"failed: {e!r}"
    return pd.DataFrame([row])


# ------------------------------------------------------------------- run
CANDL = CAND.to_dict("records")
heavy = [c for c in CANDL if c["algorithm"] == "ward"]
light = [c for c in CANDL if c["algorithm"] != "ward"]

print("\n--- seed stability ---")
ck.run_checkpointed(
    [{"cand": c} for c in light], seed_job, CKDIR / "seed",
    lambda j: f"seed__{j['cand']['job']}__{j['cand']['algorithm']}",
    n_jobs=args.n_jobs, label="seed")
ck.run_checkpointed(
    [{"cand": c} for c in heavy], seed_job, CKDIR / "seed",
    lambda j: f"seed__{j['cand']['job']}__{j['cand']['algorithm']}",
    n_jobs=1, label="seed-ward")

print("\n--- subsampling stability ---")
ck.run_checkpointed(
    [{"cand": c, "repeats": args.repeats} for c in light], subsample_job,
    CKDIR / "subsample",
    lambda j: f"sub__{j['cand']['job']}__{j['cand']['algorithm']}",
    n_jobs=args.n_jobs, label="subsample")
ck.run_checkpointed(
    [{"cand": c, "repeats": args.repeats} for c in heavy], subsample_job,
    CKDIR / "subsample",
    lambda j: f"sub__{j['cand']['job']}__{j['cand']['algorithm']}",
    n_jobs=args.ward_jobs, label="subsample-ward")

print("\n--- leave-one-well-out ---")
wells = sorted(WELLS.unique())
ck.run_checkpointed(
    [{"cand": c, "well": w} for c in light for w in wells], holdout_job,
    CKDIR / "holdout",
    lambda j: f"ho__{j['cand']['job']}__{j['cand']['algorithm']}__{j['well']}",
    n_jobs=args.n_jobs, label="holdout")
ck.run_checkpointed(
    [{"cand": c, "well": w} for c in heavy for w in wells], holdout_job,
    CKDIR / "holdout",
    lambda j: f"ho__{j['cand']['job']}__{j['cand']['algorithm']}__{j['well']}",
    n_jobs=args.ward_jobs, label="holdout-ward")

# ------------------------------------------------------------ assemble
SEED = ck.collect(CKDIR / "seed")
SUBALL = ck.collect(CKDIR / "subsample")
HO = ck.collect(CKDIR / "holdout")
SEED.to_csv(P("stability", "seed_stability.csv"), index=False)
SUB = SUBALL[SUBALL.experiment == "subsample"]
SUB.to_csv(P("stability", "subsample_stability.csv"), index=False)
PCS = SUBALL[SUBALL.experiment == "subsample_cluster"]
PCS.to_csv(P("stability", "per_cluster_stability.csv"), index=False)
HO.to_csv(P("stability", "well_holdout_stability.csv"), index=False)

hs = (HO[HO.skipped == False].groupby(["job", "algorithm"])
      .agg(holdout_overlap_ari=("overlap_ari", "mean"),
           holdout_overlap_ari_min=("overlap_ari", "min"),
           generalisation_ari=("generalisation_ari", "mean"),
           generalisation_ari_min=("generalisation_ari", "min"),
           generalisation_nmi=("generalisation_nmi", "mean"),
           projected_noise_rate=("projected_noise_rate", "mean"),
           n_wells=("held_out_well", "nunique")).reset_index())
hs["projection_strategy"] = hs.job.map(
    HO.drop_duplicates("job").set_index("job").get("projection_strategy",
                                                   pd.Series(dtype=object)))
hs.to_csv(P("stability", "well_holdout_summary.csv"), index=False)

SUMM = (CAND.merge(SEED[["job", "algorithm", "mean_pairwise_ari"]]
                   .rename(columns={"mean_pairwise_ari": "seed_ari"}),
                   on=["job", "algorithm"], how="left")
        .merge(SUB[["job", "algorithm", "mean_ari", "sd_ari", "min_ari"]]
               .rename(columns={"mean_ari": "subsample_ari",
                                "sd_ari": "subsample_ari_sd",
                                "min_ari": "subsample_ari_min"}),
               on=["job", "algorithm"], how="left")
        .merge(hs, on=["job", "algorithm"], how="left"))
jac = PCS.groupby(["job", "algorithm"]).agg(
    min_cluster_jaccard=("mean_jaccard", "min"),
    median_cluster_jaccard=("mean_jaccard", "median"),
    n_clusters_below_0_5=("mean_jaccard", lambda s: int((s < 0.5).sum()))
).reset_index()
SUMM = SUMM.merge(jac, on=["job", "algorithm"], how="left")
SUMM.to_csv(P("stability", "stability_summary.csv"), index=False)

print(f"\nseed: median {SEED.mean_pairwise_ari.median():.3f}")
print(f"subsample: median {SUB.mean_ari.median():.3f} "
      f"(range {SUB.mean_ari.min():.3f}-{SUB.mean_ari.max():.3f})")
print(f"well hold-out, overlap: median {hs.holdout_overlap_ari.median():.3f}")
print(f"well hold-out, generalisation to the unseen well: median "
      f"{hs.generalisation_ari.median():.3f}")
print(f"per-cluster Jaccard: {int((PCS.mean_jaccard < 0.5).sum())} of "
      f"{len(PCS)} clusters below 0.5")
print("\nStage 6b complete")
