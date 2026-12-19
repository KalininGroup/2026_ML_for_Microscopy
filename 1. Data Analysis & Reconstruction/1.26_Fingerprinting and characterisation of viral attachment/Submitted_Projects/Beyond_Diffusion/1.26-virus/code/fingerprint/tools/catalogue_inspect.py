"""Inspect parquet columns and availability tables for the feature catalogue."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

CLEAN = Path(r"C:\PROJECT_ROOT\cleaned_data")
SCREEN = CLEAN / "feature_screen_all_5000_42"
RELY = CLEAN / "feature_corrections_reliability_v1"
DOWN = CLEAN / "feature_temporal_downsampling_v1"

out = []
P = out.append

for b in ["F1", "F2", "F3"]:
    base = pd.read_parquet(SCREEN / f"{b}.parquet")
    aug = pd.read_parquet(RELY / f"{b}_augmented.parquet")
    add = pd.read_parquet(RELY / f"{b}_additions.parquet")
    P(f"=== {b}: base {base.shape[1]} cols, additions {add.shape[1]}, augmented {aug.shape[1]}")
    P(f"BASE COLS {b}: {list(base.columns)}")
    P(f"ADD COLS {b}: {list(add.columns)}")
    extra = [c for c in aug.columns if c not in base.columns]
    P(f"AUG-ONLY {b}: {extra}")
    P(f"renamed_v2 {b}: {[c for c in aug.columns if c.endswith('_v2')]}")
    P(f"dtypes {b}: {dict(base.dtypes.astype(str))}")
    P("")

av = pd.read_csv(SCREEN / "availability_overall.csv")
P(f"availability_overall rows={len(av)} cols={list(av.columns)}")
P(str(av.block.value_counts().to_dict()))
rev = pd.read_csv(SCREEN / "feature_review_catalogue.csv")
P(f"review rows={len(rev)} cols={list(rev.columns)}")
adav = pd.read_csv(RELY / "additions_availability.csv")
P(f"additions_availability rows={len(adav)} cols={list(adav.columns)}")
P(str(adav.block.value_counts().to_dict()))
P("additions_availability features: " + str(adav.feature.tolist()))
mr = pd.read_csv(SCREEN / "missing_reason_summary.csv")
P(f"missing_reason_summary rows={len(mr)} cols={list(mr.columns)}")
P("reasons: " + str(sorted(mr.reason.unique())))

rs = pd.read_csv(RELY / "reliability_summary.csv")
P(f"reliability_summary rows={len(rs)} cols={list(rs.columns)}")
P("experiments: " + str(rs.experiment.unique().tolist()))
P("strata: " + str(rs.stratum.unique().tolist()))
P("levels gaps: " + str(sorted(rs[rs.experiment == 'gaps'].level.unique().tolist())))
P("levels length: " + str(sorted(rs[rs.experiment == 'length'].level.unique().tolist())))
P("patterns: " + str(rs.pattern.unique().tolist()))
P("n features in reliability: " + str(rs.feature.nunique()))
P("reliability features: " + str(sorted(rs.feature.unique().tolist())))

ds = pd.read_csv(DOWN / "downsampling_summary.csv")
P(f"downsampling_summary rows={len(ds)} cols={list(ds.columns)}")
P("populations " + str(ds.population.unique().tolist()))
P("source_exp " + str(ds.source_experiment.unique().tolist()))
P("strata " + str(ds.stratum.unique().tolist()))
P("factors " + str(sorted(ds.factor.unique().tolist())))
P("n features downsampling: " + str(ds.feature.nunique()))
P("downsampling features: " + str(sorted(ds.feature.unique().tolist())))

Path(sys.argv[1]).write_text("\n".join(str(x) for x in out), encoding="utf-8")
print("written", sys.argv[1])
