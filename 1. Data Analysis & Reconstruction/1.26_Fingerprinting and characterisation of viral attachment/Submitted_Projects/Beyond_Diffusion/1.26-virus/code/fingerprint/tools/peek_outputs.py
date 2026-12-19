"""Inspect the shapes/columns of every saved feature-analysis output."""
import pandas as pd, numpy as np
from pathlib import Path

pd.set_option("display.width", 220, "display.max_columns", 50)
ROOT = Path(r"C:\PROJECT_ROOT\cleaned_data")
SCREEN = ROOT / "feature_screen_all_5000_42"
RELY = ROOT / "feature_corrections_reliability_v1"
DOWN = ROOT / "feature_temporal_downsampling_v1"

print("=" * 90)
print("SCREENING TABLES")
for n in ["F1", "F2", "F3", "QC", "sample_tracks", "sample_metadata", "missing_reasons"]:
    d = pd.read_parquet(SCREEN / f"{n}.parquet")
    print(f"\n--- {n}: shape={d.shape}  index={d.index.name}")
    if n in ("F1", "F2", "F3"):
        print("   cols:", list(d.columns))

print("\n" + "=" * 90)
print("RELIABILITY / CORRECTION TABLES")
for n in ["F1_additions", "F2_additions", "F3_additions", "QC_additions",
          "F1_augmented", "F2_augmented", "F3_augmented", "QC_augmented"]:
    d = pd.read_parquet(RELY / f"{n}.parquet")
    print(f"\n--- {n}: shape={d.shape}")
    if n.endswith("_additions"):
        print("   cols:", list(d.columns))

for n in ["segment_D_corrected", "reliability_reference_features", "reliability_trial_features"]:
    d = pd.read_parquet(RELY / f"{n}.parquet")
    print(f"\n--- {n}: shape={d.shape}")
    print("   cols:", list(d.columns)[:40], "..." if d.shape[1] > 40 else "")

print("\n" + "=" * 90)
print("DOWNSAMPLING TABLES")
for n in ["downsampling_trials", "downsampling_matched_baselines", "downsampling_joint_errors"]:
    d = pd.read_parquet(DOWN / f"{n}.parquet")
    print(f"\n--- {n}: shape={d.shape}")
    print("   cols:", list(d.columns)[:30], "...")

print("\n" + "=" * 90)
print("CSV SUMMARIES (head)")
for p, n in [(SCREEN, "availability_overall"), (SCREEN, "feature_review_catalogue"),
             (RELY, "additions_availability"), (RELY, "corrected_D_summary"),
             (RELY, "reference_sampling_coverage"), (DOWN, "downsampling_coverage")]:
    d = pd.read_csv(p / f"{n}.csv")
    print(f"\n--- {n}: shape={d.shape}  cols={list(d.columns)}")
    print(d.head(6).to_string())
