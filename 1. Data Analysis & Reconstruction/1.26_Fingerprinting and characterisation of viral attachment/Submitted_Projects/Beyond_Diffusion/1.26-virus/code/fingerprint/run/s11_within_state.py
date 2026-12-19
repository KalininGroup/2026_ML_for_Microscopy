"""Stage 11 - clustering within fixed DC-MSS state structure.

The full-population result (stages 4c/4d) is that F2 and F3 partitions largely
re-express which states a trajectory occupies.  That does not make those
fingerprints useless; it means the informative question has to be asked with
the state structure held fixed:

  * does F1 separate behaviours WITHIN a single DC-MSS dominant state?
  * do F2 and F3 separate trajectories that occupy the SAME set of states?
  * do they separate trajectories with the same occupancies but a different
    temporal ordering?

Every subgroup analysis refits the whole chain (preprocessing, scaling, PCA,
clustering) inside the subgroup, so no information from the full population
leaks in, and constant columns inside a subgroup are dropped automatically.

Subgroups are analysed only above an explicit size threshold; the ones that
fall below it are reported as untested rather than silently omitted.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from vfp import cluster as cl, io, manifests, pca_tools as pt
from vfp.config import OUT, STATES, RunConfig, ensure_out
from vfp.preprocess import Preprocessor, PreprocessOptions

MIN_SUBGROUP_N = 200          # below this a subgroup is reported as untested
K_RANGE = tuple(range(2, 9))

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
fs = io.load_fingerprints(augmented=True, derived=True)
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


occ = fs.F2[[f"time_frac_{s}" for s in STATES]]
nstates = (occ > 0).sum(axis=1)
dominant = fs.F2["dominant_state"].astype(str)
state_set = occ.gt(0).apply(lambda r: "+".join(s for s, v in zip(STATES, r) if v),
                            axis=1)
first_final = fs.F3["first_state"].astype(str) + "->" + fs.F3["final_state"].astype(str)

STRUCT = pd.DataFrame({"dominant_state": dominant, "occupied_state_set": state_set,
                       "first_final_state": first_final,
                       "n_states": nstates}, index=fs.index)
STRUCT.to_parquet(P("comparison", "state_structure.parquet"))

QC_COVS = ["n_spots", "duration_s", "frame_interval_s", "gap_fraction",
           "n_lag1_pairs", "msd_logfit_r2"]


def population(level: str) -> pd.Index:
    return pd.Index(pd.read_csv(
        OUT / "preprocessing" / f"population_{level}_full.csv")["track_id"])


# ----------------------------------------------------- subgroup definitions
subgroups = []
for s in STATES:
    subgroups.append({"family": "dominant_state", "value": s,
                      "mask": (dominant == s)})
for v, n in state_set.value_counts().items():
    subgroups.append({"family": "occupied_state_set", "value": v,
                      "mask": (state_set == v)})
for v, n in first_final.value_counts().head(8).items():
    subgroups.append({"family": "first_final_state", "value": v,
                      "mask": (first_final == v)})

INV = pd.DataFrame([{"family": g["family"], "value": g["value"],
                     "n": int(g["mask"].sum()),
                     "analysed": bool(g["mask"].sum() >= MIN_SUBGROUP_N)}
                    for g in subgroups]).drop_duplicates(["family", "value"])
INV.to_csv(P("interpretation", "subgroup_inventory.csv"), index=False)
log(f"subgroup inventory (threshold n >= {MIN_SUBGROUP_N}):")
for fam, g in INV.groupby("family"):
    log(f"  {fam}:")
    for t in g.sort_values("n", ascending=False).itertuples():
        log(f"      {t.value:28s} n={t.n:5d}  "
            f"{'analysed' if t.analysed else 'NOT ANALYSED (too small)'}")


# --------------------------------------------------------------- the jobs
def subgroup_job(job: dict) -> pd.DataFrame:
    fam, val, level, combo = (job["family"], job["value"], job["level"],
                              job["combination"])
    mask = STRUCT[fam].astype(str) == val if fam != "n_states" else None
    idx = population(level).intersection(fs.index[mask])
    if len(idx) < MIN_SUBGROUP_N:
        return pd.DataFrame()
    specs = manifests.combo_specs(combo, level)
    pp = Preprocessor(specs, PreprocessOptions())
    Z = pp.fit_transform(fs, idx)
    if Z.shape[1] < 2 or len(Z) < MIN_SUBGROUP_N:
        return pd.DataFrame()
    p = pt.fit_pca(Z, cfg.seed)
    out = []
    for pin, n in [("all", Z.shape[1]), ("pc3", min(3, Z.shape[1]))]:
        X = (Z.to_numpy(dtype=float) if n >= Z.shape[1]
             else pt.scores(p, Z, n).to_numpy())
        grid = [(m, s) for m in (25, 50, 100) for s in (5, 25)]
        M, labels = cl.sweep(X, K_RANGE, cfg.seed, grid)
        M["family"], M["subgroup"], M["n_subgroup"] = fam, val, len(Z)
        M["level"], M["combination"] = level, combo
        M["representation"] = f"{level}:{combo}"
        M["pca_input"], M["n_components"] = pin, n
        M["p_total"] = Z.shape[1]
        M["dropped_constant_in_subgroup"] = ";".join(pp.dropped_constant_)
        M["pc1_pct"] = 100 * p.explained_variance_ratio_[0]
        M["n_for_90pct"] = pt.n_components_for(p, 0.90)
        job_id = f"{level}__{combo.replace('+','')}__{fam}__{val}__{pin}"
        M["job"] = job_id
        # what does the within-subgroup partition track?
        best = M[(M.algorithm == "kmeans") & M.silhouette.notna()]
        if len(best):
            b = best.loc[best.silhouette.idxmax()]
            lab = pd.Series(labels[b.key], index=Z.index)
            extra = {}
            for other in ["dominant_state", "occupied_state_set",
                          "first_final_state"]:
                if other == fam:
                    continue
                v = pd.Categorical(STRUCT[other].reindex(lab.index)).codes
                extra[f"ari_{other}"] = cl.compare_partitions(
                    lab.to_numpy(), v)["ari"]
            for q in QC_COVS:
                vv = fs.QC[q].reindex(lab.index).replace([np.inf, -np.inf], np.nan)
                groups = [vv[lab == c].dropna().to_numpy()
                          for c in sorted(set(lab)) if c >= 0]
                groups = [g for g in groups if len(g) > 1]
                if len(groups) >= 2:
                    H, _ = kruskal(*groups)
                    nn = sum(len(g) for g in groups)
                    extra[f"eps2_{q}"] = float(
                        (H - len(groups) + 1) / (nn - len(groups)))
            for k, v in extra.items():
                M[k] = v
            pd.DataFrame({"cluster": lab}).to_parquet(
                P("clustering", "labels_subgroup", f"{job_id}.parquet"))
        out.append(M)
    return pd.concat(out, ignore_index=True)


jobs = []
for g in INV[INV.analysed].itertuples():
    for level in ("primary", "extended"):
        combos = (["F1"] if g.family == "dominant_state"
                  else ["F1", "F2", "F3", "F1+F2+F3"])
        if g.family == "dominant_state":
            combos = ["F1", "F2", "F3", "F1+F2+F3"]
        for combo in combos:
            jobs.append({"family": g.family, "value": g.value,
                         "level": level, "combination": combo})

R = ck.run_checkpointed(
    jobs, subgroup_job, OUT / "interpretation" / "_checkpoints_subgroup",
    lambda j: f"{j['level']}__{j['combination'].replace('+','')}__"
              f"{j['family']}__{j['value']}",
    n_jobs=4, label="subgroup")
if len(R) and "empty_result" in R.columns:
    R = R[R.empty_result.isna()].drop(columns=["empty_result", "job_key"],
                                      errors="ignore")
if len(R) and "algorithm" in R.columns:
    R = R[R.algorithm.notna()]
R.to_csv(P("interpretation", "within_state_clustering.csv"), index=False)

# ------------------------------------------------------------- reporting
if len(R) and "algorithm" in R.columns:
    km = R[(R.algorithm == "kmeans") & R.silhouette.notna()]
    best = km.loc[km.groupby(["family", "subgroup", "representation",
                              "pca_input"]).silhouette.idxmax()]

    log("\n=== F1 within each DC-MSS dominant state (k-means, 3 PCs) ===")
    sel = best[(best.family == "dominant_state") & (best.pca_input == "pc3")
               & best.combination.eq("F1")]
    for t in sel.sort_values(["subgroup", "level"]).itertuples():
        log(f"  {t.subgroup:9s} {t.level:9s} n={int(t.n_subgroup):5d} "
            f"k={int(t.n_clusters)} sil={t.silhouette:.3f} "
            f"PC1={t.pc1_pct:.1f}% 90%@{int(t.n_for_90pct)}PCs")

    log("\n=== all fingerprints within each dominant state (k-means, 3 PCs) ===")
    sel = best[(best.family == "dominant_state") & (best.pca_input == "pc3")]
    piv = sel.pivot_table(index=["subgroup", "level"], columns="combination",
                          values="silhouette")
    log(piv.round(3).to_string())

    log("\n=== within a fixed occupied-state set (k-means, 3 PCs) ===")
    sel = best[(best.family == "occupied_state_set") & (best.pca_input == "pc3")]
    for t in sel.sort_values(["n_subgroup", "representation"],
                             ascending=[False, True]).itertuples():
        log(f"  {t.subgroup:24s} {t.representation:20s} n={int(t.n_subgroup):5d} "
            f"k={int(t.n_clusters)} sil={t.silhouette:.3f}")

    log("\n=== what the within-subgroup partitions still track ===")
    cols = [c for c in best.columns if c.startswith("ari_")]
    if cols:
        log(best.groupby(["family", "combination"])[cols].median().round(3)
            .to_string())

    log("\n=== technical association inside subgroups (Kruskal epsilon^2) ===")
    ecols = [c for c in best.columns if c.startswith("eps2_")]
    if ecols:
        log(best.groupby(["family", "combination"])[ecols].median().round(3)
            .to_string())

    log("\n=== primary vs extended inside subgroups ===")
    cmpp = best[best.pca_input == "pc3"].pivot_table(
        index=["family", "subgroup", "combination"], columns="level",
        values="silhouette")
    if {"primary", "extended"}.issubset(cmpp.columns):
        cmpp["extended_minus_primary"] = cmpp["extended"] - cmpp["primary"]
        log(f"  extended improves silhouette in "
            f"{int((cmpp.extended_minus_primary > 0).sum())} of {len(cmpp)} "
            f"subgroup/fingerprint combinations; median change "
            f"{cmpp.extended_minus_primary.median():+.3f}")
        cmpp.round(3).to_csv(P("interpretation", "subgroup_primary_vs_extended.csv"))

with open(P("interpretation", "stage11_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 11 complete")
