"""Stage 8 - the final model-selection comparison table.

One row per promising configuration, with the fields requested in section 31
of the brief: representation, descriptor and column counts, eligible
trajectories, transformations, scaling, weighting, PCA approach, components,
explained variance, algorithm, k, noise fraction, quality metrics, stability
metrics, physical interpretation, technical dependencies and limitations.

Candidate rows are not restricted to the automatically selected best model:
the table deliberately keeps the leading configuration for every fingerprint
and every approach so that the trade-offs are visible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vfp import manifests
from vfp.config import OUT, RunConfig, ensure_out

cfg = RunConfig()
ensure_out(cfg)
P = cfg.path

MET = pd.read_csv(OUT / "clustering" / "cluster_metrics_combined.csv")
INV = pd.read_csv(OUT / "preprocessing" / "matrix_inventory.csv")
RANK = pd.read_csv(OUT / "pca" / "component_selection.csv")
STAB = pd.read_csv(OUT / "stability" / "stability_summary.csv")
AG = pd.read_csv(OUT / "comparison" / "agreement_with_reference_partitions.csv")
DISC = pd.read_csv(OUT / "clustering" / "discreteness_diagnostics.csv")
CONF = {}
for level in ("primary", "extended"):
    f = OUT / "interpretation" / f"technical_confounding_{level}.csv"
    if f.exists():
        CONF[level] = pd.read_csv(f)

VAR = pd.read_csv(OUT / "pca" / "explained_variance_all.csv")
cumvar = VAR.set_index(["tag", "component"])["cumulative_ratio"]

n_concepts = {f"{lvl}:{c}": len(manifests.combo_specs(c, lvl))
              for lvl in ("primary", "extended") for c in manifests.COMBINATIONS}

ref_wide = (AG.pivot_table(index=["job", "key"], columns="reference", values="ari")
            .add_prefix("ari_"))

INTERP = {
    "F1": "coordinate-only dynamics: mobility magnitude, spatial extent, "
          "scaling exponent and directional persistence",
    "F2": "DC-MSS state composition and state-resolved mobility",
    "F3": "temporal organisation: switching, persistence, boundary states and "
          "early-versus-late mobility change",
}


def interpretation(rep: str) -> str:
    combo = rep.split(":")[1]
    return "; ".join(INTERP[b] for b in combo.split("+"))


def dependencies(rep: str, level: str) -> str:
    out = []
    combo = rep.split(":")[1]
    if "F1" in combo:
        out.append("mobility descriptors are duration-associated "
                   "(Spearman D_effective_100ms vs duration = -0.51)")
    if "F2" in combo:
        out.append("depends on the DC-MSS 'All' reclassification threshold and on "
                   "segment D, which was supplied in frame units and recomputed")
    if "F3" in combo:
        out.append("81.8% of trajectories are single-state, so most temporal "
                   "descriptors are structurally degenerate; the primary temporal "
                   "descriptor has downsampling RMSE/IQR 0.88")
    if level == "extended":
        out.append("extended manifest costs 554 trajectories to complete-case exclusion")
    return "; ".join(out)


def limitations(row) -> str:
    out = []
    if row.get("pct_distinct", 100) < 80:
        out.append(f"only {row['pct_distinct']:.0f}% of rows are distinct, so "
                   f"silhouette and CH are inflated by coincident points")
    if row.get("noise_fraction", 0) > 0.10:
        out.append(f"{100*row['noise_fraction']:.0f}% of trajectories unassigned")
    if pd.notna(row.get("min_cluster_fraction")) and row["min_cluster_fraction"] < 0.02:
        out.append(f"smallest cluster is {100*row['min_cluster_fraction']:.1f}% of the "
                   f"sample")
    if pd.notna(row.get("subsample_ari")) and row["subsample_ari"] < 0.75:
        out.append(f"subsample ARI {row['subsample_ari']:.2f} - partition not reproducible")
    if pd.notna(row.get("well_holdout_ari")) and row["well_holdout_ari"] < 0.70:
        out.append(f"leave-one-well-out ARI {row['well_holdout_ari']:.2f}")
    if pd.notna(row.get("ari_dominant_state")) and row["ari_dominant_state"] > 0.60:
        out.append(f"largely reproduces the DC-MSS dominant state "
                   f"(ARI {row['ari_dominant_state']:.2f}) rather than adding structure")
    if not out:
        out.append("no automatic flag raised; see report section on limitations")
    return "; ".join(out)


# ------------------------------------------------------------- candidate rows
cand = MET[MET.silhouette.notna()].copy()
cand["approach"] = np.where(cand.config.astype(str).str.startswith("approachB"),
                            "B", "A")
rows = []
for (rep, config, pin, algo), g in cand.groupby(
        ["representation", "config", "pca_input", "algorithm"]):
    r = g.loc[g.silhouette.idxmax()]
    rows.append(r)
C = pd.DataFrame(rows).reset_index(drop=True)

# keep, per representation and approach, the best configuration per algorithm
C = C.merge(STAB[["job", "subsample_ari", "well_holdout_ari", "seed_ari"]],
            on="job", how="left")
C = C.merge(ref_wide, left_on=["job", "key"], right_index=True, how="left")
C = C.merge(DISC[["representation", "pct_distinct"]], on="representation", how="left")
C = C.merge(INV[["tag", "n_columns", "dropped_constant"]], on="tag", how="left")

C["level"] = C.representation.str.split(":").str[0]
C["n_conceptual_descriptors"] = C.representation.map(n_concepts)
C["min_cluster_fraction"] = C.min_cluster_size / C.n_clustered
C["explained_variance_pct"] = [
    100 * cumvar.get((t, f"PC{int(n)}"), np.nan)
    if pd.notna(n) and int(n) >= 1 else np.nan
    for t, n in zip(C.tag, C.n_components)]
C["transformations"] = np.where(C.config.astype(str) == "untransformed", "none",
                                "log / log1p / sqrt-Hellinger / identity per manifest")
C["scaling"] = np.where(C.config.astype(str) == "robust",
                        "median / IQR", "mean / SD (z-score)")
C["block_weighting"] = np.select(
    [C.config.astype(str).str.contains("weighted")],
    ["1/sqrt(p_i) over encoded columns per block"], "none")
C["pca_approach"] = np.select(
    [C.approach == "B", C.pca_input == "all"],
    ["independent PCA per block, then concatenation",
     "no reduction (all components; verified isometric to the raw matrix)"],
    "joint PCA on the concatenated blocks")
C["physical_interpretation"] = C.representation.map(interpretation)
C["technical_dependencies"] = [dependencies(r, l)
                               for r, l in zip(C.representation, C.level)]
C["important_limitations"] = [limitations(r) for _, r in C.iterrows()]

COLS = ["representation", "level", "approach", "config", "n_conceptual_descriptors",
        "n_columns", "n_points", "n_clustered", "transformations", "scaling",
        "block_weighting", "pca_approach", "pca_input", "n_components",
        "explained_variance_pct", "algorithm", "key", "n_clusters",
        "noise_fraction", "min_cluster_fraction", "silhouette",
        "calinski_harabasz", "davies_bouldin", "bic", "pct_distinct",
        "subsample_ari", "well_holdout_ari", "seed_ari",
        "ari_dominant_state", "ari_is_multistate", "ari_condition", "ari_well_id",
        "physical_interpretation", "technical_dependencies", "important_limitations"]
COLS = [c for c in COLS if c in C.columns]
FULL = C[COLS].sort_values(["level", "representation", "approach", "algorithm"])
FULL.to_csv(P("interpretation", "model_selection_summary_full.csv"), index=False)

# A concise table: for each representation x approach, the single best-ranked
# algorithm by a composite of stability and quality (reported, not used alone).
C["composite"] = (C.subsample_ari.fillna(0) * 0.4 +
                  C.well_holdout_ari.fillna(0) * 0.4 +
                  C.silhouette.fillna(0) * 0.2)
best = (C.sort_values("composite", ascending=False)
        .groupby(["representation", "approach"], as_index=False).head(1))
best[COLS + ["composite"]].sort_values(
    ["level", "representation", "approach"]).to_csv(
    P("interpretation", "model_selection_summary_concise.csv"), index=False)

print(f"full table: {len(FULL)} rows -> interpretation/model_selection_summary_full.csv")
print(f"concise table: {len(best)} rows -> "
      f"interpretation/model_selection_summary_concise.csv")
print("\nconcise table preview:")
cols = ["representation", "approach", "algorithm", "n_clusters", "silhouette",
        "subsample_ari", "well_holdout_ari", "ari_dominant_state", "pct_distinct"]
cols = [c for c in cols if c in best.columns]
print(best[cols].sort_values(["representation", "approach"]).to_string(index=False))
