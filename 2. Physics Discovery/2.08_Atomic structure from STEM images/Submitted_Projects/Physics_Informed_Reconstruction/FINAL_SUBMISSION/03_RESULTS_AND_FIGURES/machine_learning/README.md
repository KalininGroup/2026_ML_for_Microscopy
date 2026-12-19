# Machine-learning performance figure

**Figure title:** *Machine Learning Enhancement of Physics-Guided Crystal Reconstruction*

This folder only organises and plots results that were already computed. It involved no retraining, no change to the frozen model and no official-test data. Every point and statistic is computed from per-sample records listed below; nothing is reconstructed from summary values.

## Files
| File | Use |
|---|---|
| `../figures/F07_machine_learning_enhancement.{png,pdf}` | Main 4-panel figure (PNG at 600 dpi) |
| `../figures/F12_training800_OOF_ranking.{png,pdf}` | Training-800 strict OOF, a **separate experiment** |
| `../figure_captions/F07_*.md`, `F12_*.md` | English captions |
| `source_data/*.csv` | All per-sample data behind F07 and F12 |
| `scripts/ml_figure.py` | Reproduces everything (`TASK28_ROOT=/path/to/Task_2.8 python ml_figure.py`). It also writes compact, 16:9, per-panel and backup variants, which are not kept in the repository. |

## Data sources (paths relative to Task_2.8/)
| Panel | Source | Content |
|---|---|---|
| a | `Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/structures/validation.jsonl` | Validation truth structures (part of the labelled Training data) |
| a | `Final_Submission/validation/B3_predictions.json`, `BH3_predictions.json` | B3 top-1 structures before H3 and after H3 (473 each) |
| a (check) | `06ML_independent_machine_learning/06_thickness_regression/validation_B3_ET.csv` | Raw ExtraTrees outputs. They agree with BH3: c MAE 0.2529 vs 0.2530 Å |
| b | `Chuhui_Integration_Audit/validation_detail.csv` (model B3+H3), `picker_detail.csv` (LightGBM2209) | Per-sample local Cartesian RMSD on 473 Validation samples |
| c | `../source_data/Figure_06_feature_importance_top15.csv`, dumped from the frozen booster `picker_lgbm.joblib` (sha256 be8e8826…a8ac); names from `02_RESEARCH_KNOWLEDGE_BASE/feature_dictionary_55.csv` | Split-gain shares |
| d | `Phase_X_Final_Submission/_figsrc/val_work/val_110.json`, a bit-identical re-run of the frozen pipeline on Validation #110 (truth, pool, pick); `BH3_predictions.json` (rank-1 structure); dataset image `images/110.png` | Real coordinates |
| Additional | `Phase_IX_Independent_Training/04_oof_candidate_cache/reuse800/*.parquet` (per-candidate labels), `08_training_readiness/frozen_round1/round1_oof_scores.parquet` (R_SM OOF scores) | Training 800 |

## Statistic definitions
- **h (slab thickness)** = c − (largest gap between consecutive fractional z, cyclic) × c. This is the definition used to build the H3 targets (`Final_Competition_Frozen/runtime/thickness.py`). **c** = |c vector|.
- **MAE, RMSE, R²** are computed over all 473 Validation structures. R² = 1 − SS_res/SS_tot about the truth mean.
- **Cartesian RMSD**: local metric from the frozen `cartesian.py` (cell matching, alignment, species-preserving assignment). A sample is *registered* if a finite RMSD exists. This is **not** the dimensionless JARVIS StructureMatcher distance.
- **Paired set (panel b)**: samples registered by both B3 + H3 and LightGBM, N = 457 of 473. Of the other 16, 5 are registered only after ranking, 1 only before, and 10 in neither. Means over the paired set are **not** the error over all 473.
- **Improved / worse / unchanged**: ΔRMSD < −10⁻⁶ / > +10⁻⁶ / |Δ| ≤ 10⁻⁶ Å. Unchanged = the same structure was picked. Counts are 144 / 49 / 264.
- **Strict hit**: matched (c error < 5 %, max site displacement ≤ 0.25 Å) and RMSD < 0.1 Å; denominator = all samples.
- **Gain importance**: total split gain of the feature divided by the total over all 55 features. It is a model-usage statistic, **not** a causal effect, and correlated features share or swap importance. `B3_rank` and `rank_in` are the same quantity.
- **Layer heights (panel d)**: z positions centred on the cell; atoms of each element are matched to the truth by z order. This matching is for display only. RMSD values come from the scorer.
- **Training 800**: strict out-of-fold over formula folds. "LightGBM OOF" = R_SM, an independently retrained replica of the 2209 recipe (not the frozen booster, which is in-sample on these samples). Counts are verified by assertion against `round1_results.csv`: B3 772 registered / 305 strict hits; R_SM 773 / 359. Never combine with the Validation 473 numbers.

## Verified numbers (recomputed in this task)
- H3, Validation 473: c MAE 0.6154 → 0.2530 Å (requested 0.615 → 0.253 ✔); h MAE 0.564 → 0.344 Å; R² for c 0.73 → 0.91.
- LightGBM, paired 457: mean 0.4358 → 0.1861 Å, −57.3 % ✔; improved 144 ✔, worse 49 ✔, unchanged 264. 36 samples crossed below 0.1 Å and 7 crossed above. Strict hits over 473: 200 → 231.
- Validation #110: RMSD 0.23384 → 0.08408 Å ✔.
  - What changed is the **out-of-plane geometry**: the outer Ti layers moved from ±2.83 Å (rank 1) to ±2.41 Å (pick), against ±2.42 Å in the truth.
  - Out-of-plane RMS error 0.234 → 0.080 Å; in-plane error 0.001 → 0.027 Å, i.e. slightly worse.
  - Composition, layer sequence and in-plane sites are identical in both candidates, and neither matches the true Wyckoff-role assignment. It is therefore **not** a change of element occupancy or of layer order.
  - The two candidates come from different templates (space group 187 vs 38), and the F layers moved slightly further from the truth (|Δz| 0.12 → 0.14 Å).

## Missing data
Nothing requested was missing. All panels use per-sample records.
