"""Join availability / correlation / reliability / downsampling evidence per descriptor."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

CLEAN = Path(r"C:\PROJECT_ROOT\cleaned_data")
SCREEN = CLEAN / "feature_screen_all_5000_42"
RELY = CLEAN / "feature_corrections_reliability_v1"
DOWN = CLEAN / "feature_temporal_downsampling_v1"

rev = pd.read_csv(SCREEN / "feature_review_catalogue.csv")
adav = pd.read_csv(RELY / "additions_availability.csv")
mr = pd.read_csv(SCREEN / "missing_reason_summary.csv")
rs = pd.read_csv(RELY / "reliability_summary.csv")
ds = pd.read_csv(DOWN / "downsampling_summary.csv")

# dominant missing reason per key
dom = (mr.sort_values("N_missing", ascending=False)
         .groupby("key", as_index=False).first()[["key", "reason", "N_missing"]])
dom.columns = ["key", "dominant_missing_reason", "dominant_missing_N"]

gap = rs[(rs.experiment == "gaps") & (rs.state == "all") &
         (rs.level == 0.20) & (rs.stratum == "80\u2013199")]
gap_m = gap.groupby("feature").RMSE_over_IQR.mean().rename("gap_rmse_over_iqr")
gap_avail = gap.groupby("feature").trial_available_pct.mean().rename("gap_trial_avail")
gap_rel = gap.groupby("feature").median_abs_relative_pct.mean().rename("gap_medrel")
gap_bias = gap.groupby("feature").bias.mean().rename("gap_bias")

sho = rs[(rs.experiment == "length") & (rs.state == "all") &
         (rs.stratum == "200") & (rs.level == 50)]
sho_m = sho.set_index("feature").RMSE_over_IQR.rename("shortening_rmse_over_iqr")
sho_avail = sho.set_index("feature").trial_available_pct.rename("short_trial_avail")
sho_rel = sho.set_index("feature").median_abs_relative_pct.rename("short_medrel")

dsx = ds[(ds.population == "all_attempts") & (ds.source_experiment == "length") &
         (ds.stratum == "200") & (ds.state == "all") & (ds.factor == 2)]
ds_m = dsx.set_index("feature").RMSE_over_IQR.rename("downsampling_rmse_over_iqr")
ds_avail = dsx.set_index("feature").trial_available_pct.rename("down_trial_avail")
ds_rel = dsx.set_index("feature").median_abs_relative_pct.rename("down_medrel")

print("gap rows", len(gap), "shorten rows", len(sho), "down rows", len(dsx))

rel = pd.concat([gap_m, gap_avail, gap_rel, gap_bias, sho_m, sho_avail, sho_rel,
                 ds_m, ds_avail, ds_rel], axis=1)
rel.index.name = "rel_feature"
rel.to_csv(Path(sys.argv[1]) / "_evidence_reliability.csv")

base = rev[["block", "feature", "key", "dtype", "Available_pct", "n_unique",
            "constant_or_empty", "tier", "N_high_corr_partners", "max_abs_qc_rho"]].copy()
base = base.merge(dom, on="key", how="left")
base["origin"] = "base_screening"
add = adav.rename(columns={"available_pct": "Available_pct"}).copy()
add["origin"] = "correction_addition"
allf = pd.concat([base, add], ignore_index=True)


def relname(block, origin, feature):
    if block == "F3" and origin == "correction_addition":
        return "temporal__" + feature
    if block == "F3" and feature in ("local_D_sd", "local_D_slope_per_s"):
        return "temporal__" + feature
    if block == "F1":
        return feature
    return None


allf["rel_feature"] = [relname(b, o, f) for b, o, f in
                       zip(allf.block, allf.origin, allf.feature)]
allf = allf.merge(rel, on="rel_feature", how="left")
allf.to_csv(Path(sys.argv[1]) / "_evidence_all.csv", index=False)
print(len(allf), "rows")
print("with reliability:", allf.gap_rmse_over_iqr.notna().sum())
print("with downsampling:", allf.downsampling_rmse_over_iqr.notna().sum())
missing_rel = allf[allf.rel_feature.notna() & allf.gap_rmse_over_iqr.isna()]
print("rel_feature set but no gap value:", missing_rel.feature.tolist())
# which reliability features are not matched
print("unmatched reliability names:",
      sorted(set(rel.index) - set(allf.rel_feature.dropna())))
