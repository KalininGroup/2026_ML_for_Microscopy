# Sample, instrument or beam? Final technical report (Phase 3B and submission)

TEM-view Hackathon 2026, Challenge 5 / Challenge 1.10. Team repository `Nuga-D/TEM-Hackathon-2026`; official
data pinned at `official/` commit `8cc3755640e0c2b881a4c56113390a2a989ed2cc`.
Phase 3B (B1–B4) and final prediction export follow the original team handover. Phase 1, Phase 2 and Phase 3A are
David's work and are preserved unchanged.

## Summary

- **Final submission:** `submission/predictions.csv`, 60 test cases, structurally validated. Predictions come
  from a pre-declared, nested-validated selection procedure. Fitted on the 30 development cases, it selected
  **shrinkage LDA on 11 Phase 3B supplementary diagnostics (S)**, with the class-admissibility prior stated in
  the challenge README.
- **Honest performance estimate** (the whole "select a model, then fit" procedure evaluated with outer CV on the
  30 development cases):

  | Protocol | Accuracy | Macro-F1 | Contested macro-F1 | Challenge score | Recall s / i / b |
  |---|---:|---:|---:|---:|---|
  | Repeated stratified 10×5 | 70.0 % | 69.3 | 75.2 | **72.3** | 0.6 / 0.5 / 1.0 |
  | Leave-one-specimen-out | 80.0 % | 79.4 | 82.6 | **81.0** | 0.6 / 0.8 / 1.0 |
  | Leave-two-specimens-out | 73.3 % | 72.5 | 55.0 | **63.7** | 0.5 / 0.7 / 1.0 |

  The same procedure restricted to the frozen 26-feature schema scores 52.6 / 43.8 / 45.8, around the public
  baseline (50.2 on test).
- **The 95 % target was not reached and is not supported by the data.** Beam is recognised essentially
  perfectly (recall 1.0, F1 0.95 in every protocol). The remaining errors are the **sample ↔ instrument**
  confusion, concentrated in SrTiO₃, Si and apoferritin cases. With 30 cases, the 95 % Wilson interval for 70 %
  accuracy is 52–83 %.
- **Key scientific finding:** the frozen case-level summaries, not the choice of classifier, limit performance.
  Across 12 model families the frozen feature sets average a challenge score of ~42. The supplementary pairwise
  diagnostics average ~80 with the same models and protocols.

## 1. Problem and data

Each case contains five 112×112 Poisson-count frames taken 2 s apart, plus the logged stage position (readout
error ~0.02 nm). The origin of the image change is to be classified as:

| Class | Physical signature expected |
|---|---|
| `sample` | Nothing changes except stage motion. After registration, frames differ only by shot noise |
| `instrument` | Abrupt optical step (focus / astigmatism), drift not in the stage log, or a detector defect that stays fixed in detector coordinates while the specimen moves |
| `beam` | Specimen changes with accumulated dose (radiolysis / knock-on). Change accumulates with time |

There are 30 labelled development cases (10 per class) and 60 unlabelled test cases (classes balanced, per the
README). Six specimens: Au, Si, SrTiO₃ (`sto`), UiO-66 (`mof`), graphene (`gr`), apoferritin in ice (`bio`).
Graphene and apoferritin are contested (all three classes occur). The README states that `mof` is always `beam`
and that Au/Si/STO are never `beam`.

| Specimen | Dev (s / i / b) | Test |
|---|---|---:|
| au | 2 / 2 / 0 | 8 |
| bio | 2 / 2 / 3 | 14 |
| gr | 2 / 2 / 3 | 15 |
| mof | 0 / 0 / 4 | 7 |
| si | 2 / 2 / 0 | 8 |
| sto | 2 / 2 / 0 | 8 |

Score = mean of 100 × macro-F1 over all cases and over contested cases (official `score_origin.py`, imported
unchanged by `src/phase3b/scoring.py`; equivalence is unit-tested).

Figure: `results/phase3b/figures/class_distribution.png`.

## 2. Preserved earlier work and its reproduction (B1)

| Item | Reported | Reproduced here |
|---|---|---|
| Official baseline (dev, fitted rules) | 56.7 % acc, score 51.2 | Predictions identical for all 90 cases |
| Phase 2 20 features (all 90 cases) | — | 30/30 dev cases and 88/90 overall within 1e-4 relative; test cases 068 (2.9 %) and 007 (0.06 %) differ because of platform floating point in a sub-pixel optimiser |
| Phase 2 models (27 model × protocol rows) | LDA + specimen 63.3 %, score 53.7 | **Exact** (max abs diff 0.0) |
| Phase 3A six features (dev) | — | Unchanged extractor reproduces to max abs diff 9e-10 |
| Phase 3A.3 frozen files (8 checksums) | — | All identical; the recorded hashes are of CRLF files, so checks must normalise line endings |

Evidence: `results/phase3b/b1/reproduction_summary.json`, `phase2_metric_reproduction.csv`.

**Audit caveats on earlier results.** The Phase 2 headline (63.3 %) is the best of 14 model × protocol cells
selected after seeing the results. The Phase 2 table also contains in-sample `fitted_development` rows (up to
100 %) that are not performance estimates. The unmerged `phase3b-contingency` branch selected its primary model
from 56 configurations on the same outer folds. Both are optimistic. Under Phase 3B's nested protocol, the
frozen-schema selection procedure scores 52.6 (repeated) and 43.8 (LOSO).

### Error analysis on frozen features

The frozen-feature reference (L2 logistic, F26, README prior) misclassifies 4/10 instrument cases as sample
under repeated CV (`results/phase3b/b1/instrument_case_audit.csv`). Leave-one-out logistic contributions
(`error_feature_contributions.csv`) show the mechanisms:

- case-079 (bio, instrument → sample): `damage_rate_per_1000_eA2` is extreme (z = 9.0). A dose-normalised
  feature dominates a non-dose event.
- case-070 (sto, sample → instrument): `robust_global_gain_step` (z = 5.9) is triggered by a periodic lattice.
- case-017 (sto, instrument → sample): weak `structural_change_monotonicity`, although a detector-fixed pixel
  exists.
- case-011 (gr, instrument → sample): elevated `unlogged_shift_rms_px` is read as sample-like, while a clear
  single-frame focus step is not represented.

## 3. Why the frozen features saturate, and the Phase 3B supplementary diagnostics

Direct inspection of the registered frames (B1) identified two information losses in the frozen summaries:

1. **Interpolation-limited residuals.** After cubic sub-pixel shifts at full resolution, noise-normalised
   residuals are 10²–10⁴ × the Poisson level for high-count crystalline specimens, including *sample* cases. The
   physical change is buried in interpolation error.
2. **Collapsed temporal structure.** Phase 2/3A summarise change relative to frame 1. The decisive physics is the
   *pattern across all 10 frame pairs*: a step produces a block pattern (pairs straddling the onset differ), dose
   damage grows with |i − j|, and a sample shows neither.

The supplementary module `src/phase3b/supplementary.py` (label-free, ~1 s per case) therefore works as follows:

- smooths each frame (Gaussian σ = 1.5 px) *before* shifting, so cubic interpolation is accurate;
- registers each frame by direct residual minimisation within ±4 px of the logged stage prediction (content moves
  by −stage, verified on all 30 dev cases);
- refines all 10 frame pairs locally;
- normalises each pair residual by the propagated Poisson variance of the smoothed difference (0 = pure noise).

It returns 11 features:

| Feature | Meaning |
|---|---|
| `pair_floor_log` | Median adjacent-pair excess (texture / registration floor) |
| `adjacent_step_ratio_log` | Largest adjacent change relative to the others (step evidence) |
| `step_model_gain` | Variance of the 10-pair matrix explained by one onset step |
| `progressive_model_gain` | Variance explained by change ∝ \|i − j\| (dose accumulation) |
| `step_minus_progressive` | Difference of the two |
| `end_to_adjacent_ratio_log` | Frame 1→5 change relative to adjacent changes |
| `max_pair_excess_log` | Largest pair change |
| `drift_velocity_sigma`, `drift_linearity` | Unlogged image motion in stage-readout σ, and its linearity in time |
| `detector_fixed_pixel_z`, `detector_fixed_column_z` | Residual persistent in detector coordinates after removing the moving specimen |

The module also reports the step onset frame as a bonus diagnostic.

**Integrity of this addition.**
- The frozen 26-feature schema and its files are untouched. S is a separate, clearly labelled table.
- S was designed after inspecting development data (as Phase 3A was), so its CV numbers are optimistic in the
  same way. To limit this, S v1.0 was frozen (`results/phase3b/features/supplementary_v1_freeze.sha256`) after
  one design iteration and before any cross-validated evaluation. It was not modified afterwards.
- Test features were extracted only after the freeze.
- Known limits: periodic STO lattices (period ≈ 4.4 px) make drift unobservable; several non-periodic sample
  cases show 1–3 px time-linear apparent drift; five frames allow one noisy pair to mimic a step.

## 4. Machine-learning methodology (B2, B4)

Pipeline: `src/phase3b/` (data and schema verification → preprocessing → model → validation → reporting →
export).

- **Inputs:** numeric columns are selected by name from the frozen schema (never by dtype). `specimen` is used
  only in an explicit specimen mode:
  - `none`: metadata-free;
  - `onehot`: learned one-hot encoding, a metadata-aware control;
  - `prior`: the README admissibility mask, which is not learned. Probabilities of inadmissible classes are set
    to 0 and the rest renormalised.
- **Inside every outer training fold:**
  - median imputation, scaling (standard or Yeo-Johnson), variance filter;
  - univariate `SelectKBest` with k ∈ {6, 10, all} for non-tree models;
  - hyperparameter grid search by inner 3-fold stratified CV (macro-F1);
  - optional decision-offset (threshold) learning and candidate selection.
- **Models:** L2 / L1 / elastic-net logistic regression, shrinkage LDA, regularised QDA, Gaussian NB, k-NN,
  linear and RBF SVM (softmax of decision scores; Platt scaling is unreliable on ~24 training cases), random
  forest, Extra Trees, shallow gradient boosting. Also hierarchical (sample vs change → instrument vs beam),
  in-fold decision offsets and fixed soft-vote ensembles (implemented and unit-tested; see §7).
- **Feature sets:**
  - `P2_20`: Phase 2 features;
  - `F23_contingency`: P2_20 + 3 optical/temporal Phase 3A features;
  - `F26`: frozen schema;
  - `S`: supplementary;
  - `P2_20_S`, `F26_S`: combinations.

## 5. Validation protocols (B3)

| Protocol | Design | Purpose |
|---|---|---|
| Repeated stratified | 10 × 5-fold (`random_state=20261218`); each case predicted 10× | Main estimate; per-repeat spread |
| Leave-one-specimen-out (LOSO) | 6 folds | Generalisation to an unseen specimen |
| Leave-two-specimens-out (L2SO) | All 15 specimen pairs; each case predicted 5× | Harder specimen shift |
| Nested selection | `SelectBestCandidate` chooses among a pre-declared shortlist by inner CV inside each outer training fold | Removes model-selection optimism |
| Uncertainty | Case-bootstrap 95 % CIs; Wilson CIs; label permutation within specimen (30 permutations) | Statistical uncertainty |

The outer splits are identical for every configuration. Tests assert disjoint folds, no specimen overlap in group
protocols, and that no validation case reaches any `fit` (spy estimator through every wrapper). Aggregated
metrics average class scores over repeats per case. Per-repeat metrics are reported separately.

## 6. Results

### 6.1 B2 sweep: 216 configurations × 3 protocols

Mean challenge score across all 12 models (README prior):

| Feature set | Repeated | LOSO | L2SO |
|---|---:|---:|---:|
| P2_20 | 42.3 | 41.7 | 42.4 |
| F23_contingency | 43.0 | 38.7 | 41.8 |
| F26 (frozen) | 41.8 | 41.0 | 42.9 |
| **S** | **77.7** | **79.6** | **82.0** |
| P2_20_S | 77.1 | 58.3 | 65.1 |
| F26_S | 73.1 | 62.1 | 64.0 |

Best single configurations (these are maxima over many configurations and are therefore optimistic):

| Configuration | Repeated | LOSO | L2SO | Accuracy (rep / LOSO / L2SO) |
|---|---:|---:|---:|---|
| Random forest, S | 84.4 | 87.9 | 87.9 | 76.7 / 83.3 / 83.3 % |
| Gradient boosting, S | 84.4 | 86.2 | 86.2 | 76.7 / 80.0 / 80.0 % |
| L2 logistic, S, prior | 80.3 | 82.0 | 83.7 | 76.7 / 80.0 / 83.3 % |
| Best frozen: RBF SVM, F26, prior | 56.2 | 54.7 | 45.9 | 66.7 / 70.0 / 66.7 % |

Figures: `model_comparison.png`, `ablation_feature_sets_metadata.png`. Full table:
`results/phase3b/experiments/sweep_summary.csv`.

**Metadata dependence.**
- One-hot specimen encoding never improves specimen-held-out performance. For example, logistic on S falls from
  82.0 to 74.0 under LOSO.
- The README prior helps the frozen features (F26 logistic, LOSO: 43.1 → 52.3 in B1) but is neutral for S,
  whose models already respect it.
- No configuration relies on learned specimen identity.

### 6.2 Nested selection (headline, completed for all protocols)

| Procedure | Protocol | Acc. | Macro-F1 | Contested F1 | Score | 95 % CI (score) | Candidates picked in outer folds |
|---|---|---:|---:|---:|---:|---|---|
| Frozen only (F26/P2_20/F23) | Repeated | 63.3 % | 62.4 | 42.9 | 52.6 | 33.1–71.3 | mostly RBF SVM |
| | LOSO | 60.0 % | 60.0 | 27.5 | 43.8 | 27.3–58.7 | |
| | L2SO | 63.3 % | 61.9 | 29.6 | 45.8 | 27.7–61.7 | |
| **With supplementary** | Repeated | 70.0 % | 69.3 | 75.2 | **72.3** | 49.5–88.8 | Extra Trees S (22), logistic S (10), LDA S (8), RBF S (6) … |
| | LOSO | 80.0 % | 79.4 | 82.6 | **81.0** | 59.7–94.5 | logistic S, RBF S, … |
| | L2SO | 73.3 % | 72.5 | 55.0 | **63.7** | 48.1–74.1 | Extra Trees S, … |

Per-repeat challenge score (with supplementary, repeated): 71.9 ± 4.9 (mean ± SD over 10 repeats).

Per-class precision / recall / F1, nested with-supplementary procedure:

| Protocol | Sample P / R / F1 | Instrument P / R / F1 | Beam P / R / F1 |
|---|---|---|---|
| Repeated | 0.55 / 0.60 / 0.57 | 0.62 / 0.50 / 0.56 | 0.91 / 1.00 / 0.95 |
| LOSO | 0.75 / 0.60 / 0.67 | 0.73 / 0.80 / 0.76 | 0.91 / 1.00 / 0.95 |
| L2SO | 0.62 / 0.50 / 0.56 | 0.64 / 0.70 / 0.67 | 0.91 / 1.00 / 0.95 |

### 6.3 Final selected model: shrinkage LDA on S, README prior

Selected by the pre-declared procedure on all 30 cases. Its own CV performance below is reported for
transparency; it is a single configuration and therefore not selection-free.

| Protocol | Accuracy | Macro-F1 | Score | Sample P/R | Instrument P/R | Beam P/R | Confusion (rows true s/i/b) |
|---|---:|---:|---:|---|---|---|---|
| Repeated | 73.3 % | 72.8 | 78.6 | 0.60/0.6 | 0.67/0.6 | 0.91/1.0 | [[6,3,1],[4,6,0],[0,0,10]] |
| LOSO | 76.7 % | 76.1 | 80.2 | 0.67/0.6 | 0.70/0.7 | 0.91/1.0 | [[6,3,1],[3,7,0],[0,0,10]] |
| L2SO | 76.7 % | 76.2 | 80.3 | 0.64/0.7 | 0.75/0.6 | 0.91/1.0 | — |

**Label-permutation test.** Labels were permuted within specimen, 30 permutations. The pipeline tested is the
final candidate (shrinkage LDA on S with the prior, inner tuning of k and shrinkage), evaluated by repeated
stratified 5×5 CV. The candidate-selection step is not inside this test.

Observed challenge score: 80.3 versus a null of 36.4 ± 11.9 (95th percentile 55.8), p = 0.032. That p-value is the
minimum attainable with 30 permutations. The 5×5 observed score coincides numerically with the L2SO row above.
(`results/phase3b/uncertainty/permutation_test.json`)

Confusion matrices for the baseline, Phase 2, the frozen reference, the final model and the nested procedure:
`results/phase3b/figures/confusion_matrices.png`. Figures `per_class_recall.png`, `validation_stability.png`,
`loso_per_specimen.png`, `case_level_oof_scores.png` and `final_model_coefficients.png` give per-class,
per-repeat, per-specimen, per-case and feature-level views.

### 6.4 Remaining errors (final model, repeated CV)

- **Instrument → sample** (4):
  - 017 (sto) and 021 (sto): periodic-lattice aliasing; 021's defect is weak.
  - 048 (si): large unlogged drift (22 σ), but drift is also non-zero in samples.
  - 055 (bio): weak, late step at frame 5.
- **Sample → instrument** (3): 004 (si), 070 (sto), 077 (sto). Texture-limited residual floors produce apparent
  steps.
- **Sample → beam** (1): 085 (bio).

Shrinkage-LDA class scores are overconfident: several errors carry scores near 1. Scores must not be read as
calibrated probabilities, and no abstention threshold could be validated on 30 cases.

### 6.5 Comparison with earlier results

| Model | Protocol | Accuracy | Macro-F1 | Score | Instrument recall |
|---|---|---:|---:|---:|---:|
| Official baseline (fitted rules, dev; not CV) | — | 56.7 % | 50.0 | 51.2 | 0.8 |
| Phase 2 LDA + specimen (as reported, best-of-14) | Repeated 5×5 | 63.3 % | 60.8 | 53.7 | 0.3 |
| Contingency primary (as reported, best-of-56) | Repeated 5×5 | 66.7 % | 65.3 | 58.6 | 0.4 |
| Nested selection, frozen features only | Repeated 10×5 | 63.3 % | 62.4 | 52.6 | 0.5 |
| **Nested selection, with supplementary (final procedure)** | Repeated 10×5 | **70.0 %** | **69.3** | **72.3** | 0.5 |
| **Nested selection, with supplementary (final procedure)** | LOSO | **80.0 %** | **79.4** | **81.0** | 0.8 |

## 7. Completed versus not completed

| Item | Status |
|---|---|
| B2 sweep (216 configs × 3 protocols) | Completed |
| Nested selection, both shortlists × 3 protocols | Completed |
| Uncertainty (bootstrap, Wilson, permutation with 30 permutations) | Completed |
| Refinement stage (power scaling, hierarchical, in-fold offsets, ensembles; `src/phase3b/refine.py`) | **Not run**. It was stopped for time and is implemented and unit-tested only. No claims are made about these variants |
| Calibration of class scores | Not performed (insufficient data); documented as a limitation |

## 8. Test prediction generation

1. Frozen 26 features for the 60 test cases: Phase 2 columns copied from the committed Phase 2 table (the same
   source as the dev exchange table). The six Phase 3A columns come from the unchanged frozen extractor. Schema
   verification: exact column order, unique case IDs equal to the official test split, all finite, no labels.
2. Supplementary S v1.0 for the 60 test cases (label-free, after the freeze).
3. `python -m src.phase3b.predict`: the pre-declared `SelectBestCandidate` (`configs/final_model.yaml`) is fitted
   on the 30 dev cases only. It selected `lda|S`. Test cases are loaded through a loader that never reads any
   label source.
4. Output validation: header `case,origin`, 60 rows, 60 unique IDs equal to the official test split, labels in
   {sample, instrument, beam}, parsed identically by `csv.DictReader` as in the official scorer.

Predicted label counts: sample 25, beam 23, instrument 12.

| Specimen | sample | instrument | beam |
|---|---:|---:|---:|
| au | 4 | 4 | 0 |
| bio | 5 | 2 | 7 |
| gr | 4 | 2 | 9 |
| mof | 0 | 0 | 7 |
| si | 6 | 2 | 0 |
| sto | 6 | 2 | 0 |

The README states that test classes are balanced, so instrument is likely under-predicted, consistent with the CV
instrument recall of 0.5–0.8. Predictions were **not** rebalanced or manually adjusted. One case (035, top-2
margin < 0.15) is flagged as low-confidence in `results/phase3b/final/test_predictions_detailed.csv`, which also
reports the step-onset frame and detector-fixed evidence per case.

**Alternative for the joint integration decision:** `results/phase3b/final/predictions_frozen_only.csv` is the
same procedure restricted to the frozen schema (selected `lda|P2_20`; nested score 52.6). It agrees with the
submission on 65 % of cases. It is not recommended given the validation evidence.

## 9. Limitations

- Only 30 labelled simulated cases: every metric carries wide intervals, and one case moves accuracy by 3.3
  points.
- Feature design (Phase 3A and Phase 3B S) used the same development cases. Nested CV removes processing and
  model-selection leakage but cannot create an independent validation set.
- LOSO folds are small, and `mof` is beam-only by design (decided by the prior).
- Sample-vs-instrument separation is limited for periodic crystals (STO) and low-dose apoferritin.
- Scores are uncalibrated; a "not sure" output is provided only as a descriptive margin flag.
- Results come from one simulator (TEM-view) and are not evidence of performance on experimental TEM data.

## 10. Reproducibility

See `docs/REPRODUCIBILITY_GUIDE.md`. Test suite: `python -m pytest tests -q`, 30 passed. All outputs are under
`results/phase3b/`, `submission/` and `docs/`.

Related documents:
- `docs/FINAL_RESEARCH_PAPER.{md,pdf,docx}`: the full research paper;
- `docs/TWO_PAGE_RESEARCH_SUMMARY.{docx,pdf}`: the two-page, two-column research paper (DOCX source, PDF export);
- `docs/VALENCY_LITERATURE_REVIEW.md`: the literature review. Its references are restricted to 2022–2026 and
  verified by `python -m src.phase3b.verify_references`.

Prediction provenance (config, inputs, SHA-256, byte-identical regeneration, official-scorer acceptance) is in
`docs/REPRODUCIBILITY_GUIDE.md` §7–8.
