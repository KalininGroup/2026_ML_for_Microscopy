"""Stage 4d - how much structure survives without the categorical inputs?

Stage 4c showed that the leading F2, F3 and F2+F3 partitions reproduce
`occupied_state_set` - which of the four DC-MSS states a trajectory visits -
with ARI up to 0.96.  That category is not discovered by the clustering: it is
built into the input, by the one-hot boundary states and by the structural
zeros of the occupancy composition.

This stage removes the explicit categorical columns and reruns the grid, so
that the continuous structure can be judged on its own.  Two variants:

  continuous      the one-hot first_state / final_state columns are dropped
  continuous_ms   as above, restricted to the multi-state trajectories, where
                  the occupancy composition has no structural zeros in the
                  visited states and the temporal descriptors are defined

Neither variant replaces the manifest.  They are diagnostics that answer
"what is left when the labels are not handed to the algorithm".
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import cluster as cl, io, manifests
from vfp.config import OUT, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
HDBSCAN_GRID = [(m, s) for m in cfg.hdbscan_min_cluster_sizes
                for s in cfg.hdbscan_min_samples]
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


states = ["immobile", "confined", "free", "directed"]
occ = fs.F2[[f"time_frac_{s}" for s in states]]
nstates = (occ > 0).sum(axis=1)
structure = pd.read_parquet(OUT / "comparison" / "encoded_categorical_structure.parquet")


def population(level: str) -> pd.Index:
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


rows = []
for level in ("primary", "extended"):
    base_idx = population(level)
    for combo in manifests.COMBINATIONS:
        specs = [s for s in manifests.combo_specs(combo, level)
                 if s.role != "categorical"]
        if not specs:
            continue
        for variant, idx in [("continuous", base_idx),
                             ("continuous_ms", base_idx.intersection(
                                 fs.index[nstates >= 2]))]:
            if len(idx) < 200:
                continue
            pp = Preprocessor(specs, PreprocessOptions())
            Z = pp.fit_transform(fs, idx)
            tag = f"{level}__{combo.replace('+','')}__{variant}"
            Z.to_parquet(P("preprocessing", "matrices", f"{tag}.parquet"))
            from vfp import pca_tools as pt
            p = pt.fit_pca(Z, cfg.seed)
            for pin, n in [("pc3", min(3, Z.shape[1])), ("all", Z.shape[1])]:
                X = (Z.to_numpy(dtype=float) if n >= Z.shape[1]
                     else pt.scores(p, Z, n).to_numpy())
                job = f"{tag}__{pin}"
                MET, labels = cl.sweep(X, cfg.k_range, cfg.seed, HDBSCAN_GRID)
                MET["job"], MET["tag"] = job, tag
                MET["representation"], MET["level"] = f"{level}:{combo}", level
                MET["config"], MET["pca_input"] = variant, pin
                MET["n_components"], MET["p_total"] = n, Z.shape[1]
                rows.append(MET)
                L = pd.DataFrame(labels, index=Z.index)
                L.index.name = "track_id"
                L.to_parquet(P("clustering", "labels", f"{job}.parquet"))
C = pd.concat(rows, ignore_index=True)
C.to_csv(P("clustering", "cluster_metrics_continuous.csv"), index=False)
log(f"{C.job.nunique()} continuous-only jobs, {len(C)} partitions")

# agreement with the categorical structure, now that it is not an input
agree = []
for job, g in C.groupby("job"):
    g = g[(g.algorithm == "kmeans") & g.silhouette.notna()]
    if not len(g):
        continue
    best = g.loc[g.silhouette.idxmax()]
    lab = pd.read_parquet(OUT / "clustering" / "labels" / f"{job}.parquet")[best.key]
    row = {"job": job, "representation": best.representation,
           "config": best.config, "pca_input": best.pca_input,
           "key": best.key, "k": int(best.n_clusters),
           "silhouette": float(best.silhouette)}
    for name in structure.columns:
        v = pd.Categorical(structure[name].reindex(lab.index)).codes
        row[f"ari_{name}"] = cl.compare_partitions(lab.to_numpy(), v)["ari"]
    agree.append(row)
A = pd.DataFrame(agree)
A.to_csv(P("comparison", "continuous_only_agreement.csv"), index=False)

log("\nk-means on 3 PCs, categorical columns removed "
    "(ARI against structures that are no longer inputs):")
for t in A[(A.pca_input == "pc3") & (A.config == "continuous")].sort_values(
        "representation").itertuples():
    log(f"  {t.representation:20s} k={t.k:2d} sil={t.silhouette:.3f}  "
        f"occupied_set={t.ari_occupied_state_set:.3f}  "
        f"dominant={t.ari_dominant_state:.3f}  "
        f"first_final={t.ari_first_final_state:.3f}")

log("\nsame, restricted to multi-state trajectories "
    "(whole chain refitted on the subpopulation):")
for t in A[(A.pca_input == "pc3") & (A.config == "continuous_ms")].sort_values(
        "representation").itertuples():
    log(f"  {t.representation:20s} k={t.k:2d} sil={t.silhouette:.3f}  "
        f"occupied_set={t.ari_occupied_state_set:.3f}  "
        f"dominant={t.ari_dominant_state:.3f}")

# how much does removing the categorical columns cost in silhouette?
FULL = pd.read_csv(OUT / "clustering" / "cluster_metrics_all.csv")
cmp_rows = []
for rep in sorted(A.representation.unique()):
    f = FULL[(FULL.representation == rep) & (FULL.config == "canonical")
             & (FULL.pca_input == "pc3") & (FULL.algorithm == "kmeans")
             & FULL.silhouette.notna()]
    c = A[(A.representation == rep) & (A.config == "continuous")
          & (A.pca_input == "pc3")]
    if not len(f) or not len(c):
        continue
    fb = f.loc[f.silhouette.idxmax()]
    cmp_rows.append({"representation": rep,
                     "silhouette_with_categoricals": float(fb.silhouette),
                     "k_with": int(fb.n_clusters),
                     "silhouette_continuous_only": float(c.silhouette.iat[0]),
                     "k_continuous": int(c.k.iat[0]),
                     "ari_occupied_with": np.nan,
                     "ari_occupied_continuous": float(c.ari_occupied_state_set.iat[0])})
CMP = pd.DataFrame(cmp_rows)
cat4c = pd.read_csv(OUT / "comparison" / "agreement_with_encoded_structure.csv")
cat4c = cat4c[(cat4c.pca_input == "pc3") & (cat4c.structure == "occupied_state_set")]
CMP["ari_occupied_with"] = CMP.representation.map(
    cat4c.set_index("representation")["ari"])
CMP.to_csv(P("comparison", "categorical_removal_effect.csv"), index=False)
log("\neffect of removing the categorical columns (k-means, 3 PCs):")
for t in CMP.itertuples():
    log(f"  {t.representation:20s} silhouette {t.silhouette_with_categoricals:.3f} "
        f"-> {t.silhouette_continuous_only:.3f};  ARI with occupied_state_set "
        f"{t.ari_occupied_with:.3f} -> {t.ari_occupied_continuous:.3f}")

with open(P("clustering", "stage4d_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 4d complete")
