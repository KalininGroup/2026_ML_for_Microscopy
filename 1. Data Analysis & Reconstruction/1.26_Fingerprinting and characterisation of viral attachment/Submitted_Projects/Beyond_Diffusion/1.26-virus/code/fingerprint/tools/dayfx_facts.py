"""Pulls the exact numbers quoted in the D1/D2 report, so nothing is estimated."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from dayfx.config import OUT

T = OUT / "tables"
DEN = pd.read_csv(T / "t2_detection_density.csv")
FOV = pd.read_csv(T / "t1_field_of_view.csv")
DEN = DEN.merge(FOV[["movie_id", "roi_um"]], on="movie_id")
DEN["tracks_per_1000_detections"] = 1000 * DEN.n_tracks / DEN.n_spots
DEN["roi_group"] = np.where(DEN.roi_um > 150, "large_196um", "small_142um")

print("=== fragmentation by well and ROI (movie medians)")
print(DEN.groupby(["well_id", "roi_group"])
      .agg(n_movies=("movie_id", "size"),
           tracks_per_1000_det=("tracks_per_1000_detections", "median"),
           spots_per_track=("spots_per_track_median", "median"),
           density=("density_per_1000um2_median", "median")).round(3).to_string())

print("\n=== per-movie values, W2 both days")
w2 = DEN[DEN.well_id.isin(["Calu3_D1_W2", "Calu3_D2_W2"])]
print(w2[["movie_id", "roi_group", "n_tracks", "n_spots",
          "spots_per_track_median", "tracks_per_1000_detections",
          "density_per_1000um2_median"]].round(3).to_string(index=False))

print("\n=== D1_W2 large vs small ROI movies")
d1w2 = DEN[DEN.well_id == "Calu3_D1_W2"]
print(d1w2.groupby("roi_group")[["n_tracks", "spots_per_track_median",
                                 "tracks_per_1000_detections",
                                 "density_per_1000um2_median"]]
      .agg(["median", "sum"]).round(3).to_string())

print("\n=== track totals by ROI within D1 wells")
pop = pd.read_csv(T / "t2_population_by_movie.csv").merge(
    DEN[["movie_id", "roi_group"]], on="movie_id")
print(pop.groupby(["well_id", "roi_group"])
      .agg(n_movies=("movie_id", "size"), n_original=("n_original", "sum"),
           n_retained=("n_retained", "sum"),
           retained_pct=("retained_pct_original", "median")).to_string())

print("\n=== state prevalence point-weighted, class_final")
CL = pd.read_csv(T / "t5_state_prevalence_by_well.csv")
print(CL[(CL.weighting == "points") & (CL.classification == "class_final")]
      .round(4).to_string(index=False))

print("\n=== movie JS by pair type (DC-MSS occupancy profiles)")
PJ = pd.read_csv(T / "t5_movie_js_distances.csv")
print(PJ.groupby("comparison").js.agg(["count", "median", "mean"]).round(4).to_string())

print("\n=== key matched comparisons, reliable only")
R = pd.read_csv(T / "t6_matched_comparisons.csv")
keep = ["A_all_wuhan_calu3", "B_W2_only", "C_t0_only", "D_common_frame_interval",
        "D2_W2_common_interval", "E_gapfree_common_interval",
        "F_matched_duration", "G_matched_snr", "G2_matched_contrast",
        "S2_normal_intensity_only", "S3_low_intensity_only",
        "S4_matched_snr_contrast", "S5_common_interval_normal_intensity",
        "S6_W2_common_interval_normal_intensity"]
piv = (R[R.comparison_id.isin(keep)]
       .pivot(index="comparison_id", columns="reference",
              values="ratio_between_day_over_within_well")
       .reindex(keep).round(3))
piv["reliable"] = R.drop_duplicates("comparison_id").set_index(
    "comparison_id").reindex(keep)["reliable"]
piv["n_traj"] = R.drop_duplicates("comparison_id").set_index(
    "comparison_id").reindex(keep)["n_traj"]
print(piv.to_string())

print("\n=== multi-state prevalence, original QC-passed")
print(pd.read_csv(T / "t5_multistate_by_well.csv").round(3).to_string(index=False))

print("\n=== retention and exclusion")
print(pd.read_csv(T / "t2_exclusion_by_well.csv").round(2).to_string(index=False))

print("\n=== intensity group summary")
MOV = pd.read_csv(T / "t3_detection_by_movie.csv")
print(MOV.groupby("intensity_group")[
    ["median_intensity_ch1_med", "background_proxy", "signal_amplitude_med",
     "contrast_ch1_med", "snr_ch1_med", "quality_med"]].median().round(3).to_string())
print(pd.read_csv(T / "t3_intensity_group_contribution.csv").round(2).to_string(index=False))
