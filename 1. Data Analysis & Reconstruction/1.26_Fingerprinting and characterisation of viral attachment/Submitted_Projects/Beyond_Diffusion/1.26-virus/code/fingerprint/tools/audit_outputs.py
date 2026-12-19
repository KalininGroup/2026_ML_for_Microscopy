"""Audit which per-model outputs exist, for every completed configuration."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from vfpfull.config import OUT

M = pd.read_csv(OUT / "clustering" / "model_comparison_master.csv")
rows = []
for r in M.to_dict("records"):
    k = r["model_id"]
    algo = r["algorithm"]
    model_art = {
        "kmeans": f"{k}_centroids.npy",
        "gmm": f"{k}_gmm.pkl",
        "hdbscan": f"{k}_probabilities.npy"}[algo]
    rows.append(dict(
        model_id=k, representation=r["representation"], algorithm=algo,
        k=r.get("k"), screening_status=r.get("screening_status"),
        labels=(OUT / "clustering" / "labels" / f"{k}.parquet").exists(),
        fitted_model=(OUT / "clustering" / "models" / model_art).exists(),
        metrics=(OUT / "_checkpoints" / "cluster" / f"{k}.parquet").exists(),
        prevalence_table=(OUT / "biological" / "prevalence" / f"{k}.parquet").exists(),
        well_vectors=(OUT / "biological" / "prevalence" / f"{k}_well_vectors.csv").exists(),
        d1_d2_table=(OUT / "biological" / "prevalence" / f"{k}_d1_d2.csv").exists(),
        fig_sizes=(OUT / "figures" / "clustering" / f"{k}_sizes.png").exists(),
        fig_by_well=(OUT / "figures" / "biological" / f"{k}_by_well.png").exists(),
        fig_by_condition=(OUT / "figures" / "biological" / f"{k}_by_condition.png").exists(),
        fig_heatmap=(OUT / "figures" / "biological" / f"{k}_heatmap.png").exists(),
        fig_d1_d2=(OUT / "figures" / "repeatability" / f"{k}_d1_d2.png").exists(),
        fig_distances=(OUT / "figures" / "repeatability" / f"{k}_distances.png").exists(),
        fig_states=(OUT / "figures" / "interpretation" / f"{k}_states.png").exists(),
        fig_single_multi=(OUT / "figures" / "interpretation" / f"{k}_single_multi.png").exists(),
        fig_physical=(OUT / "figures" / "interpretation" / f"{k}_physical.png").exists(),
    ))
A = pd.DataFrame(rows)
A.to_csv(OUT / "logs" / "output_audit.csv", index=False)

cols = [c for c in A.columns if A[c].dtype == bool]
print(f"{len(A)} global configurations\n")
print("PRESENT per artefact, by algorithm (count / total):\n")
tab = A.groupby("algorithm")[cols].sum()
tot = A.groupby("algorithm").size()
out = tab.astype(str) + " / " + tot.astype(str)
print(out.T.to_string())
print("\nmissing anything:", int((~A[cols].all(axis=1)).sum()))
