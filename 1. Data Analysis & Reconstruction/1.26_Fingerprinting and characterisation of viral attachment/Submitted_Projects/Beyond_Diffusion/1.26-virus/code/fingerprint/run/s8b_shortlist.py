"""Stage 8b - the model comparison table and a shortlist of candidates.

The earlier rule (canonical preprocessing, all or three components, stability
thresholds, then rank by silhouette) is kept as ONE reproducible screen, but
it is no longer the only route onto the shortlist.  Silhouette is a poor sole
criterion here because stages 4c/4d showed that state-derived categorical
structure inflates it.

Candidates are therefore selected through several explicit lenses, each
answering a different scientific question, and every lens contributes to a
shortlist that is reported with its trade-offs rather than reduced to a
winner.  Configurations outside the canonical screen - robust scaling, block
weighting, redundancy reduction, Approach B, other component counts - are
preserved and reported.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import checkpoint as ck

import numpy as np
import pandas as pd

from vfp import manifests
from vfp.config import OUT, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path
LOG: list[str] = []


def log(m):
    print(m)
    LOG.append(m)


def read(rel, **kw):
    p = OUT / rel
    return pd.read_csv(p, **kw) if p.exists() else pd.DataFrame()


MET = read("clustering/cluster_metrics_combined.csv")
MET = MET[MET.silhouette.notna()].copy()
STAB = read("stability/stability_summary.csv")
PCS = read("stability/per_cluster_stability.csv")
SENS = read("stability/preprocessing_sensitivity.csv")
CONF = read("interpretation/technical_confounding_full.csv")
CAT4C = read("comparison/agreement_with_encoded_structure.csv")
AG = read("comparison/agreement_with_reference_partitions.csv")
VAR = read("pca/explained_variance_all.csv")
INV = read("preprocessing/matrix_inventory.csv")
NN = read("clustering/nearest_neighbour_distances.csv")

MET["approach"] = np.where(MET.config.astype(str).str.startswith("approachB"),
                           "B", "A")
MET["level"] = MET.representation.str.split(":").str[0]
MET["combination"] = MET.representation.str.split(":").str[1]

# best partition per (job, algorithm)
rows = []
for (job, algo), g in MET.groupby(["job", "algorithm"]):
    rows.append(g.loc[g.silhouette.idxmax()])
T = pd.DataFrame(rows).reset_index(drop=True)
T["min_cluster_fraction"] = T.min_cluster_size / T.n_clustered

# --------------------------------------------------------------- annotate
if len(STAB):
    keep = [c for c in ["job", "algorithm", "seed_ari", "subsample_ari",
                        "subsample_ari_sd", "subsample_ari_min",
                        "holdout_overlap_ari", "generalisation_ari",
                        "generalisation_ari_min", "projection_strategy",
                        "projected_noise_rate", "min_cluster_jaccard",
                        "median_cluster_jaccard", "n_clusters_below_0_5"]
            if c in STAB.columns]
    T = T.merge(STAB[keep], on=["job", "algorithm"], how="left")

if len(AG):
    w = AG.pivot_table(index=["job", "key"], columns="reference",
                       values="ari").add_prefix("ari_")
    T = T.merge(w, left_on=["job", "key"], right_index=True, how="left")

if len(CAT4C):
    w2 = CAT4C.pivot_table(index=["representation", "pca_input"],
                           columns="structure", values="ari").add_prefix("struct_")
    T = T.merge(w2, left_on=["representation", "pca_input"], right_index=True,
                how="left")

if len(CONF):
    T["model_key"] = T.job + "__" + T.key
    pv = CONF[CONF.analysis == "prevalence"]
    if len(pv):
        w3 = pv[pv.grouping == "well_id"].set_index("model")[
            ["cramers_v", "max_prevalence_range"]].rename(
            columns={"cramers_v": "well_prevalence_cramers_v",
                     "max_prevalence_range": "well_prevalence_range"})
        T = T.merge(w3, left_on="model_key", right_index=True, how="left")
    pr = CONF[CONF.analysis == "predictability"]
    if len(pr):
        w4 = pr.set_index("model")[["balanced_accuracy",
                                    "baseline_balanced_accuracy"]].rename(
            columns={"balanced_accuracy": "technical_predictability",
                     "baseline_balanced_accuracy": "technical_baseline"})
        T = T.merge(w4, left_on="model_key", right_index=True, how="left")
    cv = CONF[CONF.analysis == "covariate"]
    if len(cv):
        w5 = (cv[cv.covariate == "duration_s"].set_index("model")
              ["epsilon_squared"].rename("eps2_duration"))
        T = T.merge(w5, left_on="model_key", right_index=True, how="left")

if len(VAR):
    cum = VAR.set_index(["tag", "component"])["cumulative_ratio"]
    T["explained_variance_pct"] = [
        100 * cum.get((t, f"PC{int(n)}"), np.nan) if pd.notna(n) and n >= 1
        else np.nan for t, n in zip(T.tag, T.n_components)]

if len(NN):
    T = T.merge(NN[["representation", "median_nn_over_sd"]],
                on="representation", how="left")

nconc = {f"{lvl}:{c}": len(manifests.combo_specs(c, lvl))
         for lvl in ("primary", "extended") for c in manifests.COMBINATIONS}
T["n_conceptual_descriptors"] = T.representation.map(nconc)

DESC = {"F1": "coordinate-only physical dynamics (no DC-MSS information)",
        "F2": "DC-MSS state composition and state-resolved mobility",
        "F3": "temporal organisation of the state sequence"}
T["physical_interpretation"] = [
    "; ".join(DESC[b] for b in c.split("+")) for c in T.combination]
T["uses_dcmss_labels"] = ~T.combination.eq("F1")

T.to_csv(P("interpretation", "model_comparison_full.csv"), index=False)
log(f"full comparison table: {len(T)} partitions "
    f"({T.representation.nunique()} representations x {T.config.nunique()} "
    f"preprocessing configurations x {T.algorithm.nunique()} algorithms)")

# ------------------------------------------------------------ the lenses
def has(col):
    return col in T.columns and T[col].notna().any()


def pick(df, n, by, ascending=False, why=""):
    if not len(df):
        return pd.DataFrame()
    d = df.sort_values(by, ascending=ascending).head(n).copy()
    d["lens"] = why
    return d


stable = T
if has("subsample_ari"):
    stable = T[T.subsample_ari >= 0.75]
if has("generalisation_ari"):
    stable = stable[stable.generalisation_ari.fillna(0) >= 0.60]

lenses = []

# (1) the original reproducible screen, retained
scr = T[(T.config == "canonical") & T.pca_input.isin(["all", "pc3"])]
if has("subsample_ari"):
    scr = scr[(scr.subsample_ari >= 0.75) &
              (scr.generalisation_ari.fillna(0) >= 0.60)]
scr = scr[scr.min_cluster_fraction >= 0.01]
if has("ari_well_id"):
    scr = scr[scr.ari_well_id.fillna(0) < 0.05]
lenses.append(pick(scr, 3, "silhouette", False,
                   "A. original screen (canonical, stable, >=1% clusters, "
                   "ranked by silhouette)"))

# (2) label-independent structure: F1 only
lenses.append(pick(stable[stable.combination == "F1"], 3,
                   ["subsample_ari", "silhouette"], False,
                   "B. label-independent (F1 only: no DC-MSS input)"))

# (3) most stable overall
if has("generalisation_ari"):
    lenses.append(pick(T[T.generalisation_ari.notna()], 3,
                       ["generalisation_ari", "subsample_ari"], False,
                       "C. best generalisation to an unseen well"))

# (4) adds most beyond the DC-MSS labelling
if has("struct_occupied_state_set"):
    cand = stable[stable.struct_occupied_state_set.notna()]
    lenses.append(pick(cand, 3, "struct_occupied_state_set", True,
                       "D. least redundant with the DC-MSS occupied-state set"))

# (5) density-based with acceptable noise
hd = stable[(stable.algorithm == "hdbscan") & (stable.noise_fraction < 0.15)]
lenses.append(pick(hd, 2, ["subsample_ari", "silhouette"], False,
                   "E. density-based, noise below 15%"))

# (6) parsimony
par = stable[stable.n_components <= 3]
lenses.append(pick(par, 2, ["subsample_ari", "silhouette"], False,
                   "F. most parsimonious (<=3 components)"))

# (7) configurations outside the canonical screen, preserved deliberately
for cfgname, why in [("robust", "G. robust (median/IQR) scaling"),
                     ("canonical_weighted", "H. block-weighted fingerprints"),
                     ("reduced", "I. redundancy-reduced manifest")]:
    lenses.append(pick(T[T.config == cfgname], 2,
                       ["subsample_ari", "silhouette"], False, why))
lenses.append(pick(T[T.approach == "B"], 2, ["subsample_ari", "silhouette"],
                   False, "J. Approach B (independent PCA, then concatenation)"))
lenses.append(pick(T[T.pca_input == "pc90"], 2, ["subsample_ari", "silhouette"],
                   False, "K. 90% variance component count"))

# (8) rare clusters: kept for investigation, not accepted automatically
rare = T[(T.min_cluster_fraction < 0.01) & (T.min_cluster_fraction > 0)]
if len(PCS) and len(rare):
    small = PCS[PCS.n_base < 0.01 * PCS.groupby("job").n_base.transform("sum")]
    stable_small = small[small.mean_jaccard >= 0.5]
    keep = set(zip(stable_small.job, stable_small.algorithm))
    rare = rare[[(j, a) in keep for j, a in zip(rare.job, rare.algorithm)]]
    stable_small.to_csv(P("interpretation", "rare_but_stable_clusters.csv"),
                        index=False)
lenses.append(pick(rare, 3, ["subsample_ari", "silhouette"], False,
                   "L. contains a rare cluster (<1%) - for investigation, "
                   "not automatically accepted"))

SHORT = pd.concat([l for l in lenses if len(l)], ignore_index=True)
SHORT = SHORT.drop_duplicates(subset=["job", "key", "lens"])
SHORT.to_csv(P("interpretation", "model_shortlist.csv"), index=False)
log(f"\nshortlist: {len(SHORT)} entries across "
    f"{SHORT.lens.nunique()} selection lenses, "
    f"{SHORT[['job','key']].drop_duplicates().shape[0]} distinct partitions")

cols = ["lens", "representation", "config", "pca_input", "n_components",
        "algorithm", "n_clusters", "noise_fraction", "min_cluster_fraction",
        "silhouette", "subsample_ari", "generalisation_ari",
        "struct_occupied_state_set", "ari_well_id", "technical_predictability"]
cols = [c for c in cols if c in SHORT.columns]
log("\n" + SHORT[cols].to_string(index=False))

# -------------------------------------------------- a readable markdown table
def fmt(v, n=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{n}f}" if isinstance(v, float) else str(v)


lines = ["| lens | representation | preprocessing | PCA input | k | algorithm "
         "| silhouette | subsample ARI | generalisation ARI | ARI with "
         "occupied-state set | smallest cluster | noise |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for t in SHORT.itertuples():
    lines.append(
        f"| {t.lens} | {t.representation} | {t.config} | {t.pca_input} "
        f"({int(t.n_components)}) | {int(t.n_clusters)} | {t.algorithm} "
        f"| {fmt(t.silhouette)} | {fmt(getattr(t,'subsample_ari',np.nan))} "
        f"| {fmt(getattr(t,'generalisation_ari',np.nan))} "
        f"| {fmt(getattr(t,'struct_occupied_state_set',np.nan))} "
        f"| {fmt(100*t.min_cluster_fraction,1)}% | {fmt(t.noise_fraction)} |")
(P("interpretation", "model_shortlist.md")).write_text(
    "\n".join(lines), encoding="utf-8")

with open(P("interpretation", "stage8b_log.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(LOG) + "\n")
print("\nStage 8b complete")
