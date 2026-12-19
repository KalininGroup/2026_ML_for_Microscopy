# F06_validation_ablation

Algorithm ablation on the internal Validation split (473 images; local Cartesian Å proxy). Mean RMSD is over each method's own registered set (458, 458, 458, 462, 467, 468). On the 457 images registered by both, LightGBM 2209 lowers the mean Cartesian RMSD of B3+H3 from 0.4358 Å to 0.1861 Å (−57.3 %) and raises strict hits from 200 to 231 of 473. F2 improves B3+H3 alone (0.4354 → 0.3083 Å) but gives no gain on top of LightGBM (0.18530 vs 0.18527 Å) and is not in the final model. Oracle rows pick the candidate closest to the truth and are diagnostic upper bounds only.

**Source data / provenance:** _facts/validation_ablation.csv (recomputed from Final_Submission validation_detail.csv / picker_detail.csv / expanded_oracle.csv); source_data/F06_validation_ablation.csv; 03_RESULTS_AND_FIGURES/ablation_results.csv
