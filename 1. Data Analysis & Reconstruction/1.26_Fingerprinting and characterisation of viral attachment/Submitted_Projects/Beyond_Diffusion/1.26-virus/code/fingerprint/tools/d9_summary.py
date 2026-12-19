"""Summaries of the acquisition-aware model metrics for the write-up."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from dayfx.config import OUT

T = OUT / "tables"
C = pd.read_csv(T / "ALL_MODELS_with_acquisition_metrics.csv")
R = pd.read_csv(T / "t9_acquisition_aware_distances.csv")

pc = [c for c in C.columns if c.startswith("pareto_")]

print("=== by representation (global models only), median")
g = C[C.analysis == "global"]
print(g.groupby("representation")[pc].median().round(4).to_string())

print("\n=== by algorithm (global), median")
print(g.groupby("algorithm")[pc].median().round(4).to_string())

print("\n=== least acquisition-sensitive global models (ratio closest to 1)")
g2 = g.assign(acq_dev=(g.pareto_acquisition_sensitivity_ratio - 1).abs())
cols = ["model_id", "silhouette", "pareto_clean_repeatability_js",
        "pareto_clean_repeatability_ratio", "pareto_acquisition_sensitivity_ratio",
        "pareto_virus_separation_js", "pareto_virus_separation_over_repeat"]
print(g2.nsmallest(12, "acq_dev")[cols].round(4).to_string(index=False))

print("\n=== best virus separation per unit of clean repeatability (global)")
print(g.nlargest(12, "pareto_virus_separation_over_repeat")[cols].round(4).to_string(index=False))

print("\n=== best clean repeatability ratio (global)")
print(g.nsmallest(12, "pareto_clean_repeatability_ratio")[cols].round(4).to_string(index=False))

print("\n=== multi-state models, same axes (median by representation)")
m = C[C.analysis == "multi_state"]
print(m.groupby("representation")[pc].median().round(4).to_string())

print("\n=== between-condition distances at comparable settings (median over models)")
B = R[(R.scope == "between_condition") & (R.comparison == "between_condition")]
bb = (B[B.sufficient_support]
      .groupby("condition")
      .agg(n_models=("model_id", "nunique"),
           shared=("shared_settings", "first"),
           movies_A=("n_movies_A", "median"), movies_B=("n_movies_B", "median"),
           js_movie=("js_movie_between", "median"),
           js_within=("js_movie_within_well", "median"),
           ratio=("ratio_movie_between_over_within", "median"),
           js_well_centroid=("js_well_centroid", "median")).round(4))
print(bb.sort_values("ratio", ascending=False).to_string())

print("\n=== condition pairs with NO shared setting (not comparable)")
nb = B[B.fully_confounded_with_setting].condition.value_counts()
print(nb.to_string() if len(nb) else "  none")

print("\n=== insufficient-support counts by comparison")
print(R.groupby("comparison").sufficient_support.agg(
    n="size", n_sufficient="sum").assign(
    n_insufficient=lambda d: d.n - d.n_sufficient).to_string())
