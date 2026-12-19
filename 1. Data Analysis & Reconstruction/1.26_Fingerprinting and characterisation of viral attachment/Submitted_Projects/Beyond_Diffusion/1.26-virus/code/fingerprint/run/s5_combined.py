"""Stage 5 - Approach B combined clustering, fingerprint comparison and the
F3 multi-state subpopulation.

Approach A (concatenate the preprocessed blocks, then one joint PCA) is
produced in stage 4.  Approach B reduces each fingerprint independently first
and concatenates the resulting scores, so that the number of dimensions each
fingerprint contributes is fixed by design rather than by its share of the
total variance.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import cluster as cl, io, manifests, pca_tools as pt
from vfp.config import OUT, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
RANK = pd.read_csv(OUT / "pca" / "component_selection.csv").set_index("tag")
HDBSCAN_GRID = [(m, s) for m in cfg.hdbscan_min_cluster_sizes
                for s in cfg.hdbscan_min_samples]
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


def population(level: str) -> pd.Index:
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


# ------------------------------------------------- 1. Approach B matrices
# Per-block component counts: a fixed small number (3) and the per-block 90%
# variance count.  Both are reported; neither is chosen to maximise a metric.
def approach_b(level: str, combo: str, rule: str, weighted: bool):
    idx = population(level)
    parts, meta = [], []
    for b in combo.split("+"):
        specs = manifests.primary(b) if level == "primary" else manifests.extended(b)
        pp = Preprocessor(specs, PreprocessOptions())
        Z = pp.fit_transform(fs, idx)
        p = pt.fit_pca(Z, cfg.seed)
        n = 3 if rule == "fixed3" else pt.n_components_for(p, 0.90)
        n = min(n, Z.shape[1])
        S = pt.scores(p, Z, n).add_prefix(f"{b}_")
        if weighted:
            S = S / np.sqrt(n)
        parts.append(S)
        meta.append({"block": b, "p_in": Z.shape[1], "n_components": n,
                     "variance_kept_pct": 100 * p.explained_variance_ratio_[:n].sum()})
    M = pd.concat(parts, axis=1)
    return M, pd.DataFrame(meta)


rows, bmeta = [], []
for level in ("primary", "extended"):
    for combo in [c for c in manifests.COMBINATIONS if "+" in c]:
        for rule in ("fixed3", "var90"):
            for weighted in (False, True):
                M, mt = approach_b(level, combo, rule, weighted)
                tag = (f"{level}__{combo.replace('+','')}__approachB_{rule}"
                       f"{'_weighted' if weighted else ''}")
                M.to_parquet(P("preprocessing", "matrices", f"{tag}.parquet"))
                mt.insert(0, "tag", tag)
                bmeta.append(mt)
                X = M.to_numpy(dtype=float)
                MET, labels = cl.sweep(X, cfg.k_range, cfg.seed, HDBSCAN_GRID)
                MET["tag"], MET["representation"] = tag, f"{level}:{combo}"
                MET["level"], MET["approach"] = level, "B"
                MET["config"] = f"approachB_{rule}" + ("_weighted" if weighted else "")
                MET["pca_input"] = rule
                MET["n_components"] = M.shape[1]
                MET["p_total"] = M.shape[1]
                MET["job"] = tag
                rows.append(MET)
                L = pd.DataFrame(labels, index=M.index)
                L.index.name = "track_id"
                L.to_parquet(P("clustering", "labels", f"{tag}.parquet"))
B = pd.concat(rows, ignore_index=True)
B.to_csv(P("clustering", "cluster_metrics_approachB.csv"), index=False)
pd.concat(bmeta, ignore_index=True).to_csv(
    P("clustering", "approachB_block_components.csv"), index=False)
log(f"Approach B: {B.job.nunique()} matrices, {len(B)} fitted partitions")


# ------------------------------------------- 2. F3 multi-state subpopulation
# Most F3 descriptors are structurally degenerate for single-state
# trajectories (no transitions, longest_run_fraction == 1).  The general F3
# clustering therefore mostly separates single- from multi-state tracks; the
# subpopulation analysis asks what structure exists among trajectories that
# actually switch.
nstates = (fs.F2[[f"time_frac_{s}" for s in ["immobile", "confined", "free", "directed"]]]
           > 0).sum(axis=1)
multi = fs.index[nstates >= 2]
log(f"multi-state subpopulation: {len(multi)} of {len(fs.index)} trajectories "
    f"({100*len(multi)/len(fs.index):.2f}%)")

sub_rows = []
for level in ("primary", "extended"):
    idx = multi.intersection(population(level))
    for combo in ["F3", "F1+F2+F3"]:
        specs = manifests.combo_specs(combo, level)
        pp = Preprocessor(specs, PreprocessOptions())
        Z = pp.fit_transform(fs, idx)          # refitted on the subpopulation
        p = pt.fit_pca(Z, cfg.seed)
        joblib.dump(pp, P("models", "preprocessors",
                          f"{level}__{combo.replace('+','')}__multistate.joblib"))
        for pin, n in [("all", Z.shape[1]), ("pc3", 3),
                       ("pc90", pt.n_components_for(p, 0.90))]:
            X = (Z.to_numpy(dtype=float) if n >= Z.shape[1]
                 else pt.scores(p, Z, n).to_numpy())
            tag = f"{level}__{combo.replace('+','')}__multistate__{pin}"
            MET, labels = cl.sweep(X, cfg.k_range, cfg.seed, HDBSCAN_GRID)
            MET["tag"], MET["representation"] = tag, f"{level}:{combo}"
            MET["level"], MET["population"] = level, "multistate"
            MET["config"], MET["pca_input"] = "multistate", pin
            MET["n_components"], MET["p_total"] = n, Z.shape[1]
            MET["job"] = tag
            sub_rows.append(MET)
            L = pd.DataFrame(labels, index=Z.index)
            L.index.name = "track_id"
            L.to_parquet(P("clustering", "labels", f"{tag}.parquet"))
        pt.variance_table(p).to_csv(
            P("pca", "variance", f"{level}__{combo.replace('+','')}__multistate.csv"),
            index=False)
        log(f"  [{level}:{combo}] n={len(idx)}, p={Z.shape[1]}, "
            f"PC1={100*p.explained_variance_ratio_[0]:.1f}%, "
            f"90% at {pt.n_components_for(p, 0.90)} PCs")
SUB = pd.concat(sub_rows, ignore_index=True)
SUB.to_csv(P("clustering", "cluster_metrics_multistate.csv"), index=False)


# ------------------------------------------------- 3. partition comparison
ALL = pd.read_csv(OUT / "clustering" / "cluster_metrics_all.csv")
MET_ALL = pd.concat([ALL.assign(approach="A"), B], ignore_index=True)
MET_ALL.to_csv(P("clustering", "cluster_metrics_combined.csv"), index=False)

# reference partitions that must NOT be clustering inputs, used only to ask
# how much of the recovered structure is already encoded in them
ref = pd.DataFrame({
    "dominant_state": fs.F2["dominant_state"],
    "n_states_present": nstates,
    "is_multistate": (nstates >= 2).astype(int),
    "cell_line": fs.meta["cell_line"],
    "variant": fs.meta["variant"],
    "condition": fs.meta["condition"],
    "well_id": fs.meta["well_id"],
}, index=fs.index)
ref.to_parquet(P("comparison", "reference_partitions.parquet"))


def codes(s: pd.Series) -> np.ndarray:
    return pd.Categorical(s).codes


# For each (representation, config, pca_input) take k-means and Ward at the
# k selected by silhouette, plus the best HDBSCAN, as the comparison set.
def representative_partitions(MET: pd.DataFrame) -> pd.DataFrame:
    out = []
    for job, g in MET.groupby("job"):
        for algo in ["kmeans", "ward", "gmm", "hdbscan"]:
            h = g[(g.algorithm == algo) & g.silhouette.notna()]
            if not len(h):
                continue
            r = h.loc[h.silhouette.idxmax()]
            out.append({"job": job, "algorithm": algo, "key": r.key,
                        "n_clusters": r.n_clusters, "silhouette": r.silhouette,
                        "representation": r.representation, "config": r.config,
                        "pca_input": r.pca_input})
    return pd.DataFrame(out)


REP = representative_partitions(MET_ALL)
REP.to_csv(P("comparison", "representative_partitions.csv"), index=False)

label_cache: dict[str, pd.DataFrame] = {}


def get_labels(job: str) -> pd.DataFrame:
    if job not in label_cache:
        label_cache[job] = pd.read_parquet(
            OUT / "clustering" / "labels" / f"{job}.parquet")
    return label_cache[job]


# 3a. agreement with the (non-input) reference partitions
agree = []
for r in REP.itertuples():
    lab = get_labels(r.job)[r.key]
    for name in ref.columns:
        v = ref[name].reindex(lab.index)
        agree.append({"job": r.job, "algorithm": r.algorithm, "key": r.key,
                      "representation": r.representation, "config": r.config,
                      "pca_input": r.pca_input, "reference": name,
                      **cl.compare_partitions(lab.to_numpy(), codes(v))})
AG = pd.DataFrame(agree)
AG.to_csv(P("comparison", "agreement_with_reference_partitions.csv"), index=False)
top = AG[AG.reference == "dominant_state"].sort_values("ari", ascending=False)
log("agreement with the DC-MSS dominant state (never a clustering input, but "
    "the occupancies are):")
for t in top.head(6).itertuples():
    log(f"    ARI={t.ari:.3f} NMI={t.nmi:.3f}  {t.job} [{t.key}]")
log(f"    median ARI over all representative partitions = {top.ari.median():.3f}")
for name in ["cell_line", "variant", "condition", "well_id"]:
    s = AG[AG.reference == name]
    log(f"agreement with {name}: median ARI={s.ari.median():.4f}, "
        f"max ARI={s.ari.max():.4f}, max NMI={s.nmi.max():.4f}")

# 3b. cross-fingerprint and cross-approach agreement
pairs = []
sel = REP[(REP.algorithm == "kmeans") & (REP.pca_input.isin(["all", "pc3", "fixed3"]))]
for i, a in enumerate(sel.itertuples()):
    for b_ in list(sel.itertuples())[i + 1:]:
        la = get_labels(a.job)[a.key]
        lb = get_labels(b_.job)[b_.key]
        common = la.index.intersection(lb.index)
        pairs.append({"job_a": a.job, "job_b": b_.job,
                      "rep_a": a.representation, "rep_b": b_.representation,
                      "k_a": a.n_clusters, "k_b": b_.n_clusters,
                      "n_common": len(common),
                      **cl.compare_partitions(la.loc[common].to_numpy(),
                                              lb.loc[common].to_numpy())})
CP = pd.DataFrame(pairs)
CP.to_csv(P("comparison", "cross_representation_agreement.csv"), index=False)

same_rep = CP[CP.rep_a == CP.rep_b]
diff_rep = CP[CP.rep_a != CP.rep_b]
log(f"cross-representation agreement (k-means): within the same representation "
    f"median ARI={same_rep.ari.median():.3f}; across representations "
    f"median ARI={diff_rep.ari.median():.3f}")

# 3c. independent-fingerprint overlap matrices
for level in ("primary", "extended"):
    jobs = {b: f"{level}__{b}__canonical__pc3" for b in ["F1", "F2", "F3"]}
    for a, b_ in [("F1", "F2"), ("F1", "F3"), ("F2", "F3")]:
        pa, pb = REP[REP.job == jobs[a]], REP[REP.job == jobs[b_]]
        pa = pa[pa.algorithm == "kmeans"]
        pb = pb[pb.algorithm == "kmeans"]
        if not len(pa) or not len(pb):
            continue
        la = get_labels(jobs[a])[pa.key.iat[0]]
        lb = get_labels(jobs[b_])[pb.key.iat[0]]
        common = la.index.intersection(lb.index)
        cl.overlap_matrix(la.loc[common].to_numpy(), lb.loc[common].to_numpy(),
                          a, b_).to_csv(
            P("comparison", f"overlap_{level}_{a}_vs_{b_}.csv"))

with open(P("clustering", "stage5_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 5 complete")
