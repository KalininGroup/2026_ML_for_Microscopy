"""Stage 3 - global clustering on PCA90, with progressive biological outputs.

Execution order is Batch A (k-means) -> Batch B (GMM) -> Batch C (HDBSCAN).
Within each batch one fingerprint representation is completed at a time, and
its assignments, metrics, prevalence tables and figures are written
**immediately** - nothing waits for the full grid.

Grid (fixed; never silently expanded)
    k-means   7 representations x k=2..10            =  63
    GMM full  7 representations x k=2..10            =  63
    HDBSCAN   7 representations x 3 mcs x 2 ms       =  42
    total                                            = 168

Usage
    python run/f3_cluster.py --algorithm kmeans
    python run/f3_cluster.py --algorithm gmm
    python run/f3_cluster.py --algorithm hdbscan
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from vfpfull import bio, ckpt, figs
from vfpfull.clust import (fit_gmm, fit_hdbscan, fit_kmeans, internal_metrics,
                           screening_status, silhouette_sample_index)
from vfpfull.config import (COMBINATIONS, HDBSCAN_MCS_FRACTIONS,
                            HDBSCAN_MIN_SAMPLES, K_RANGE, OUT, P, SEED,
                            SIL_SAMPLE_N, ensure_out)

CK = OUT / "_checkpoints" / "cluster"
GRID_N = {"kmeans": 63, "gmm": 63, "hdbscan": 42}


def load():
    F = OUT / "features"
    X = pd.concat([pd.read_parquet(F / "F1_primary.parquet"),
                   pd.read_parquet(F / "F2_primary.parquet"),
                   pd.read_parquet(F / "F3_primary.parquet")], axis=1)
    SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
    META = pd.read_parquet(F / "trajectory_metadata.parquet")
    return X, SUP, META


def configs(algo, n_eligible):
    if algo in ("kmeans", "gmm"):
        return [dict(k=k) for k in K_RANGE]
    out = []
    for frac in HDBSCAN_MCS_FRACTIONS:
        mcs = max(5, int(round(frac * n_eligible)))
        for ms in HDBSCAN_MIN_SAMPLES:
            out.append(dict(min_cluster_size=mcs, min_samples=ms,
                            mcs_fraction=frac))
    return out


def key_of(rep, algo, cfg):
    if algo in ("kmeans", "gmm"):
        return f"{rep}__{algo}__k{cfg['k']}"
    return f"{rep}__hdbscan__mcs{cfg['min_cluster_size']}_ms{cfg['min_samples']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algorithm", required=True,
                    choices=["kmeans", "gmm", "hdbscan"])
    args = ap.parse_args()
    algo = args.algorithm

    ensure_out()
    LOG = OUT / "logs" / f"stage3_{algo}.txt"
    X, SUP, META = load()
    design = bio.well_design(META)
    design.to_csv(P("biological", "well_design.csv"))

    batch = {"kmeans": "A", "gmm": "B", "hdbscan": "C"}[algo]
    pr = ckpt.Progress(f"Stage 3/6 - Global clustering, Batch {batch} ({algo})",
                       GRID_N[algo], LOG)
    pr.note(f"grid: {GRID_N[algo]} configurations over {len(COMBINATIONS)} "
            f"representations; outputs stream to {OUT}")

    done_rows = []
    for rep in COMBINATIONS:
        tag = rep.replace("+", "")
        spath = OUT / "pca" / f"scores_{tag}.parquet"
        if not spath.exists():
            pr.note(f"SKIP {rep}: Stage 2 scores missing")
            continue
        S = pd.read_parquet(spath)
        meta_r = META.loc[S.index]
        sample = silhouette_sample_index(S.index, SIL_SAMPLE_N, SEED)
        cfgs = configs(algo, len(S))
        pr.note(f"--- {rep}: n={len(S):,}, {S.shape[1]} components, "
                f"{len(cfgs)} configurations")

        rep_rows = []
        for cfg in cfgs:
            key = key_of(rep, algo, cfg)
            lp = OUT / "clustering" / "labels" / f"{key}.parquet"
            mp = CK / f"{key}.parquet"
            t0 = time.time()
            if mp.exists() and lp.exists():
                m = pd.read_parquet(mp).iloc[0].to_dict()
                labels = pd.read_parquet(lp)["cluster"]
                pr.step(key, extra="cached")
                rep_rows.append(m)
                done_rows.append(m)
                continue
            try:
                if algo == "kmeans":
                    part = fit_kmeans(S, cfg["k"], SEED)
                elif algo == "gmm":
                    part = fit_gmm(S, cfg["k"], SEED)
                else:
                    part = fit_hdbscan(S, cfg["min_cluster_size"], cfg["min_samples"])
                labels = part.labels
                m = internal_metrics(S, part, sample, SEED)
            except Exception as exc:
                m = dict(error=f"{type(exc).__name__}: {exc}", n_clusters=0)
                labels = pd.Series(-1, index=S.index, name="cluster")
                pr.step(key, failed=True, extra=f"FAILED {type(exc).__name__}")
                pd.DataFrame([{**m, "model_id": key, "representation": rep,
                               "algorithm": algo}]).to_parquet(
                    ckpt.job_path(CK, key))
                continue

            status, reason = screening_status(m)
            m.update(model_id=key, representation=rep, algorithm=algo,
                     n_components=S.shape[1], pca_input="pca90",
                     seconds=time.time() - t0,
                     screening_status=status, screening_reason=reason,
                     **{f"param_{k}": v for k, v in cfg.items()})
            m["k"] = cfg.get("k", m["n_clusters"])

            labels.to_frame().to_parquet(lp)
            if algo == "gmm" and "proba" in part.extra:
                np.save(OUT / "clustering" / "models" / f"{key}_proba.npy",
                        part.extra["proba"].astype(np.float32))
                with open(OUT / "clustering" / "models" / f"{key}_gmm.pkl", "wb") as fh:
                    pickle.dump({k: v for k, v in part.extra.items()
                                 if k in ("weights", "bic", "aic")}, fh)
            if algo == "kmeans":
                np.save(OUT / "clustering" / "models" / f"{key}_centroids.npy",
                        part.extra["centroids"])
            if algo == "hdbscan":
                np.save(OUT / "clustering" / "models" / f"{key}_probabilities.npy",
                        part.extra["probabilities"].astype(np.float32))
                if part.extra.get("outlier_scores") is not None:
                    np.save(OUT / "clustering" / "models" / f"{key}_outlier.npy",
                            np.asarray(part.extra["outlier_scores"], np.float32))

            # ---- biological prevalence, immediately ----------------------
            prev = bio.prevalence_all(labels, meta_r)
            prev.insert(0, "model_id", key)
            prev.to_parquet(P("biological", "prevalence", f"{key}.parquet"))
            W = bio.well_vectors(labels, meta_r)
            W.to_csv(P("biological", "prevalence", f"{key}_well_vectors.csv"))
            Pw = bio.pairwise_well_distances(W, design)
            sep = bio.separation_ratio(Pw)
            d12 = bio.d1_d2_repeatability(W, design)
            d12.insert(0, "model_id", key)
            d12.to_csv(P("biological", "prevalence", f"{key}_d1_d2.csv"), index=False)
            m.update({f"bio_{k}": v for k, v in sep.items()})
            if len(d12):
                m["bio_d1d2_mean_centroid_distance"] = float(
                    d12.centroid_distance_D1_D2.mean())
                m["bio_d1d2_max_centroid_distance"] = float(
                    d12.centroid_distance_D1_D2.max())
            m["bio_between_well_sd_mean"] = float(W.std(axis=0, ddof=1).mean())

            pd.DataFrame([m]).to_parquet(ckpt.job_path(CK, key))
            rep_rows.append(m)
            done_rows.append(m)
            pr.step(key, extra=(f"{m['n_clusters']} clusters, "
                                f"sil {m.get('silhouette', float('nan')):.3f}, "
                                f"{status}, R={sep['R_overall']:.2f}"))

        # ---- per-representation figures, immediately --------------------
        if rep_rows:
            M = pd.DataFrame(rep_rows)
            M.to_csv(P("clustering", f"metrics_{tag}_{algo}.csv"), index=False)
            try:
                write_rep_figures(rep, tag, algo, M, S, X, SUP, META, design, pr)
            except Exception as exc:
                pr.note(f"figure generation failed for {rep}/{algo}: "
                        f"{type(exc).__name__}: {exc}")
            pr.note(f"{rep} ({algo}) complete -> "
                    f"{OUT/'clustering'}, {OUT/'biological'/'prevalence'}, "
                    f"{OUT/'figures'/'clustering'}")

    if done_rows:
        A = pd.DataFrame(done_rows)
        A.to_csv(P("clustering", f"metrics_{algo}.csv"), index=False)
        pr.note(f"\nBatch {batch} summary by screening status:\n"
                + A.screening_status.value_counts().to_string())
        cols = [c for c in ["model_id", "n_clusters", "silhouette",
                            "min_cluster_prevalence", "noise_fraction",
                            "bio_R_overall", "screening_status"] if c in A]
        pr.note("\ntop 12 by sampled silhouette:\n"
                + A.nlargest(12, "silhouette")[cols].round(3).to_string(index=False))
        update_master()
    pr.finish(str(OUT / "clustering"))


def write_rep_figures(rep, tag, algo, M, S, X, SUP, META, design, pr):
    FG = OUT / "figures"
    meta_r = META.loc[S.index]
    figs.metrics_vs_k(M, rep, algo, P("figures", "clustering",
                                      f"metrics_{tag}_{algo}.png"))
    # detailed figures for a manageable subset: best-silhouette plus k=3..5
    best = M.nlargest(1, "silhouette")
    chosen = pd.concat([best, M[M.k.isin([3, 4, 5])]]).drop_duplicates("model_id")
    for r in chosen.to_dict("records"):
        key = r["model_id"]
        lp = OUT / "clustering" / "labels" / f"{key}.parquet"
        if not lp.exists():
            continue
        lab = pd.read_parquet(lp)["cluster"]
        ttl = (f"{rep} | {algo} | k={r['n_clusters']} | n={len(lab):,} | "
               f"PCA90 ({S.shape[1]} comp) | sil={r.get('silhouette', np.nan):.3f}")
        figs.cluster_sizes(lab, ttl, P("figures", "clustering", f"{key}_sizes.png"))
        W = bio.well_vectors(lab, meta_r)
        figs.prevalence_by_well(W, design, ttl,
                                P("figures", "biological", f"{key}_by_well.png"))
        C = (pd.crosstab(meta_r.loc[lab.index, "cell_condition"],
                         lab.astype(object).where(lab != -1, bio.NOISE).astype(str),
                         normalize="index"))
        figs.prevalence_by_condition(C, ttl,
                                     P("figures", "biological", f"{key}_by_condition.png"))
        figs.prevalence_heatmap(C, ttl,
                                P("figures", "biological", f"{key}_heatmap.png"))
        figs.d1_vs_d2(W, design, ttl,
                      P("figures", "repeatability", f"{key}_d1_d2.png"))
        Pw = bio.pairwise_well_distances(W, design)
        figs.distance_summary(Pw, ttl,
                              P("figures", "repeatability", f"{key}_distances.png"))
        figs.state_composition(lab, meta_r, X, ttl,
                               P("figures", "interpretation", f"{key}_states.png"))
        figs.single_multi_composition(lab, meta_r, ttl,
                                      P("figures", "interpretation",
                                        f"{key}_single_multi.png"))
        figs.physical_profile(lab, X, ttl,
                              P("figures", "interpretation", f"{key}_physical.png"))


def update_master():
    """Rebuild the incremental master comparison table from all checkpoints."""
    A = ckpt.collect(CK, keep_index=False)
    if A.empty:
        return
    A = A.drop_duplicates("model_id")
    front = ["model_id", "representation", "algorithm", "pca_input",
             "n_components", "k", "n_clusters", "n_points", "n_assigned",
             "noise_fraction", "silhouette", "silhouette_method",
             "silhouette_sample_n", "silhouette_reliable",
             "calinski_harabasz", "davies_bouldin", "bic", "aic",
             "min_cluster_size", "max_cluster_size", "min_cluster_prevalence",
             "converged", "screening_status", "screening_reason"]
    cols = [c for c in front if c in A] + [c for c in A.columns if c not in front]
    A = A[cols].sort_values(["algorithm", "representation", "k"])
    A["labels_path"] = A.model_id.map(
        lambda k: str(Path("clustering/labels") / f"{k}.parquet"))
    A["prevalence_path"] = A.model_id.map(
        lambda k: str(Path("biological/prevalence") / f"{k}.parquet"))
    A.to_csv(P("clustering", "model_comparison_master.csv"), index=False)
    return A


if __name__ == "__main__":
    main()
