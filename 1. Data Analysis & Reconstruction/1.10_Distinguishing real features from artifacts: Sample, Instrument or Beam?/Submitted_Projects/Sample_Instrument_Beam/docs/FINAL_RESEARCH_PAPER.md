---
title: "Sample, instrument or beam? Physics-informed pairwise change diagnostics for classifying the origin of change in five-frame TEM series"
subtitle: "TEM-view Hackathon 2026 — Challenge 1.10"
author: "Umar Farooq, David Adenuga and Asmaa Elsaeed Ali Kashef"
date: "18 December 2026"
---

# Abstract

**Task.** Each case in Challenge 1.10 is a simulated five-frame transmission electron microscopy (TEM) series. The
task is to decide whether the change between frames comes from the specimen moving (*sample*), the microscope or
detector (*instrument*), or electron-beam damage (*beam*). Only 30 labelled development cases are available.

**Approach.**

- We first reproduced the team's earlier pipeline exactly.
- An error analysis showed that its 26 frozen case-level features lose two physically decisive signals: the
  temporal pattern of change across all frame pairs, and residuals at the shot-noise level.
- We therefore added 11 label-free *supplementary diagnostics*. Each frame pair is registered near the logged
  stage position, residuals are normalised by the propagated Poisson variance, and the 10-pair change matrix is
  tested for an abrupt step (instrument) versus change growing with time separation (cumulative dose, beam).
- Model choice was made by a pre-declared selection procedure. That procedure was itself evaluated by outer
  cross-validation: repeated stratified, leave-one-specimen-out and leave-two-specimens-out.

**Results.**

- The full procedure reaches a challenge score of **72.3** (accuracy 70.0 %) under repeated 10×5 CV, **81.0**
  (80.0 %) leaving one specimen out, and **63.7** (73.3 %) leaving two specimens out.
- The same procedure restricted to the frozen features scores 52.6 / 43.8 / 45.8.
- Beam damage is recognised with recall 1.0 in every protocol. The remaining errors are sample ↔ instrument
  confusions in periodic crystals and low-dose biological specimens.

**Submission and limits.** The selected model, shrinkage linear discriminant analysis on six of the diagnostics,
produced the 60 submitted test predictions. With 30 labelled cases the estimates are uncertain: the 95 % Wilson
interval for 70 % accuracy is 52–83 %. They do not support the 95 % target.

# 1. Introduction

Interpreting what changes in a TEM image series, and why, is a prerequisite for trustworthy automated microscopy
[2, 3]. Three very different processes can make consecutive frames differ.

- **Sample (no real change).** Specimen drift and stage motion displace the content, but the specimen does not
  change.
- **Instrument.** Focus and astigmatism change abruptly. These are routine instrument-state changes that
  automated correction methods target [10]. Detector defects stay fixed in detector coordinates while the
  specimen moves.
- **Beam.** Beam-sensitive specimens are damaged progressively as dose accumulates, by radiolysis in organic
  frameworks and biological matter [4–9].

The TEM-view challenge [1] asks for this three-way decision from only five noisy frames per case, across six
specimens:

- gold (`au`), silicon (`si`), SrTiO₃ (`sto`);
- the metal–organic framework UiO-66 (`mof`);
- graphene (`gr`) and apoferritin in vitreous ice (`bio`).

Graphene and apoferritin are *contested*: all three origins occur. The official score averages the macro-F1
over all cases and over contested cases.

Two features of the problem shape the method.

- **The data are tiny.** There are 10 labelled cases per class. In this regime informative, physically
  motivated features matter more than model capacity [16].
- **Specimens differ strongly.** Random cross-validation splits overestimate generalisation to new groups,
  so grouped hold-outs are needed for honest estimates [17, 18].

We therefore combine physics-derived, label-free diagnostics with small, regularised classifiers. We evaluate
the whole model-selection procedure by nested and specimen-held-out cross-validation, because CV estimates the
performance of a *procedure* rather than of one fitted model [19], and because selection-induced leakage is a
common failure in ML-based science [20, 21].

**Contributions.**

1. An exact reproduction and audit of the team's Phase 2/3A pipeline. Its optimistic headline numbers are
   identified.
2. Eleven supplementary diagnostics that encode the step-versus-progressive temporal structure of change. They
   were frozen before any cross-validated evaluation.
3. A leakage-tested, nested, specimen-aware validation framework, and a validated submission produced by a
   pre-declared procedure.

# 2. Related work (2022–2026)

**Beam damage.** Reviews of low-dose imaging of metal–organic and covalent–organic frameworks describe these
materials as among the most beam-sensitive crystalline solids. They report that radiolysis rather than knock-on
displacement dominates their damage, and that crystallinity is lost progressively with cumulative dose [4, 5].
For organic and biological specimens, the information attainable is limited by the tolerable dose [6, 7], and
damage proceeds in stages with high-resolution detail lost first [8, 9]. This literature motivates our *beam*
signature: change that grows with the time (dose) separation between frames. It also makes the README rule "UiO-66
is always beam" physically plausible.

**Instrument and acquisition effects.**

- Focus and astigmatism drift is a recognised instrument-state change that learned estimators now correct
  automatically [10].
- Electron-counted images follow Poisson statistics, and Poisson-specific noise models are an active topic
  [11]. We therefore normalise differences by the propagated Poisson variance.
- Beam-induced specimen motion in multi-frame exposures is corrected by global and then local frame alignment
  [12]. Our stage-guided registration is a five-frame analogue.

**ML for TEM.**

- Reviews document the growth of ML for automated (S)TEM interpretation and the value of integrating physical
  knowledge [2, 3].
- Theory-enhanced ML has tracked structural evolution in time-resolved TEM data [13].
- Classifiers trained on simulated EM images need uncertainty estimates and careful data generation to transfer
  to experiment [14, 15]. This caveat applies to our simulated benchmark.

**Validation.**

- Small materials datasets call for informative features [16] and group-aware hold-outs [17, 18].
- CV quantifies a procedure's expected error, and nested CV restores honest uncertainty [19].
- Leakage through pre-processing and selection is widespread [20], and reporting checklists exist [21].

# 3. Data

| Item | Value |
|---|---|
| Cases | 90 series: 30 labelled development (10 per class) + 60 unlabelled test |
| Frames | 5 × 112 × 112 Poisson counts, 2 s apart; logged stage position (readout error ≈ 0.02 nm) |
| Specimens (dev s/i/b) | au 2/2/0, si 2/2/0, sto 2/2/0, mof 0/0/4, gr 2/2/3, bio 2/2/3 |
| Test specimens | au 8, si 8, sto 8, mof 7, gr 15, bio 14 (classes balanced per README) |
| README constraints | mof is always beam; au/si/sto are never beam |
| Score | ½ (macro-F1 over all cases + macro-F1 over gr/bio), ×100; official `score_origin.py` [1] |

The data come from the official challenge kit, pinned at commit `8cc3755`. They were never modified. Test labels
are not distributed and were never accessed or inferred.

# 4. Methods

## 4.1 Reproduction and audit of the frozen 26-feature schema

The team's earlier phases produced 20 Phase 2 features and 6 Phase 3A features, frozen as a 26-column schema.
We reproduced them as follows:

- **Official baseline:** predictions identical for all 90 cases.
- **Phase 2 features:** 30/30 development cases and 88/90 cases overall agree to within 10⁻⁴ relative. Two test
  cases differ through platform floating point in a sub-pixel optimiser.
- **Phase 2 metric tables (27 rows):** reproduced exactly.
- **Phase 3A features:** reproduced to 9×10⁻¹⁰.

Leave-one-out feature-contribution analysis of the misclassified cases identified two information losses:

1. **Interpolation-limited residuals.** After cubic sub-pixel shifts at full resolution, residuals of
   high-count crystalline specimens are 10²–10⁴× the Poisson level, even for *sample* cases.
2. **Collapsed temporal structure.** The frozen summaries compare frames to frame 1 only.

## 4.2 Supplementary pairwise diagnostics (S, 11 features)

For each case (label-free, about 1 s per case):

1. Each frame is smoothed with a Gaussian (σ = 1.5 px) *before* any shift, which makes cubic interpolation
   accurate.
2. Frames are registered by minimising the variance-normalised residual within ±4 px of the position predicted
   by the stage log. Image content moves by −stage; this was verified on all 30 development cases.
3. All 10 frame pairs (i, j) are refined, and the excess residual Rᵢⱼ is computed. Rᵢⱼ is the mean squared
   difference divided by the propagated Poisson variance of the smoothed difference, minus 1, so pure shot noise
   gives 0.
4. Two models are fitted to the pair matrix:
   - a **step model**: one onset frame; pairs straddling it differ (instrument);
   - a **progressive model**: Rᵢⱼ ∝ |i − j| (cumulative dose, beam).
5. The registration residual relative to the stage log gives the **unlogged drift**, in units of the readout
   σ, and its linearity in time.
6. After the moving specimen is removed, a residual that persists in **detector coordinates** gives
   pixel and column defect z-scores.

The 11 features are:

- `pair_floor_log`, `adjacent_step_ratio_log`, `step_model_gain`, `progressive_model_gain`,
  `step_minus_progressive`, `end_to_adjacent_ratio_log`, `max_pair_excess_log` (temporal structure and
  magnitude);
- `drift_velocity_sigma`, `drift_linearity` (drift);
- `detector_fixed_pixel_z`, `detector_fixed_column_z` (detector-fixed evidence).

The extractor was frozen by SHA-256 after one design iteration and *before* any cross-validated evaluation. It
was applied to the test cases only after the freeze.

## 4.3 Classification and the admissibility prior

- **Feature sets:** P2_20 and F26 (frozen), S, and the combinations P2_20+S and F26+S.
- **Models:** 12 families, including L2/L1/elastic-net logistic regression, shrinkage LDA, regularised QDA,
  Gaussian naive Bayes, k-NN, linear and RBF SVMs (softmax of decision scores), random forest, Extra Trees and
  gradient boosting [22].
- **In-fold processing:** imputation, scaling, a variance filter, univariate selection (k ∈ {6, 10, all}) and
  hyperparameter grid search are all fitted inside each training fold.
- **Specimen identity:** used in one of three explicit modes. It is never learned implicitly.
  - `none`: no specimen information.
  - `onehot`: learned one-hot encoding (a control).
  - `prior`: the README constraint applied as a fixed probability mask (mof → beam only; au/si/sto → not beam),
    then renormalised.

## 4.4 Validation

| Protocol | Design |
|---|---|
| Repeated stratified | 10 repeats × 5 folds (seed 20261218); per-case class scores averaged over repeats |
| Leave-one-specimen-out (LOSO) | 6 folds |
| Leave-two-specimens-out (L2SO) | All 15 specimen pairs |
| Nested selection | A pre-declared shortlist of 12 candidates (logistic, shrinkage LDA, RBF SVM, Extra Trees × {S, P2_20+S, F26+S}, all with the prior). The best candidate by inner 3-fold × 2 CV of the challenge score is chosen inside every outer training fold |
| Uncertainty | Case bootstrap (95 % CI); Wilson intervals for proportions; label permutation within specimen (30 permutations) for the final candidate |

Automated tests check:

- that folds are disjoint;
- that held-out specimens never appear in training;
- that no validation case reaches any `fit` call, using a spy estimator passed through every wrapper.

The official scorer is imported unchanged, and the equivalence is unit-tested.

# 5. Results

![Implemented workflow (stages 1–7). Stages 1–2 are shared; the frozen 26-feature arm (3, dashed) is the comparison baseline; the pairwise diagnostics (4) use the ten frame-pair residuals and fit a step and a dose-progressive model to them (the small matrices are schematic); the README prior (5) is a fixed mask; the selection procedure (6) is evaluated by outer cross-validation and then fitted once on all development cases (7).](../results/phase3b/figures/methodology_diagram.png){width=58%}

## 5.1 The feature representation, not the classifier, limits performance

Across 12 model families and three protocols (216 configurations), the frozen sets average challenge scores of
about 42. The supplementary diagnostics average 78–82 with the same models (Table 1; Fig. 2 shows one model family in detail). Adding the frozen
features to S lowers specimen-held-out performance (LOSO 79.6 → 58.3–62.1). One-hot specimen encoding never
improved specimen-held-out performance.

**Table 1.** Mean challenge score over 12 models (README prior). Single-best configurations are optimistic
maxima and are not reported as estimates.

| Feature set | Repeated 10×5 | LOSO | L2SO |
|---|---:|---:|---:|
| P2_20 (frozen) | 42.3 | 41.7 | 42.4 |
| F26 (frozen schema) | 41.8 | 41.0 | 42.9 |
| **S (supplementary)** | **77.7** | **79.6** | **82.0** |
| P2_20 + S | 77.1 | 58.3 | 65.1 |
| F26 + S | 73.1 | 62.1 | 64.0 |

![Feature-set and specimen-mode ablation for one model family (L2 logistic regression, inner-tuned) under the three protocols; Table 1 gives the means over all 12 families.](../results/phase3b/figures/ablation_feature_sets_metadata.png){width=92%}

## 5.2 Honest estimate of the submitted procedure

**Table 2.** Nested selection; every number is out-of-fold for the whole select-then-fit procedure.
Brackets give the case-bootstrap 95 % CI of the score.

| Procedure | Protocol | Accuracy | Macro-F1 | Contested F1 | Challenge score | Recall s / i / b |
|---|---|---:|---:|---:|---:|---|
| Frozen only | Repeated | 63.3 % | 62.4 | 42.9 | 52.6 [33.1–71.3] | 0.5 / 0.5 / 0.9 |
| Frozen only | LOSO | 60.0 % | 60.0 | 27.5 | 43.8 [27.3–58.7] | 0.5 / 0.6 / 0.7 |
| Frozen only | L2SO | 63.3 % | 61.9 | 29.6 | 45.8 [27.7–61.7] | 0.6 / 0.4 / 0.9 |
| **With S (submitted)** | Repeated | **70.0 %** | **69.3** | **75.2** | **72.3** [49.5–88.8] | 0.6 / 0.5 / 1.0 |
| **With S (submitted)** | LOSO | **80.0 %** | **79.4** | **82.6** | **81.0** [59.7–94.5] | 0.6 / 0.8 / 1.0 |
| **With S (submitted)** | L2SO | **73.3 %** | **72.5** | **55.0** | **63.7** [48.1–74.1] | 0.5 / 0.7 / 1.0 |

Further detail:

- The per-repeat challenge score under repeated CV is 71.9 ± 4.9.
- Running the official scorer on the out-of-fold predictions reproduces the repeated-CV values: all 69.3,
  contested 75.2, final 72.3.
- For reference, the official baseline scores 51.2 on the development set (fitted rules, not cross-validated)
  and 50.2 on the test set, as reported by the challenge.

![Confusion matrices (rows: true sample / instrument / beam) for the baseline, Phase 2, the frozen reference, the final candidate and the nested procedure.](../results/phase3b/figures/confusion_matrices.png){width=100%}

## 5.3 Final model

Fitted on all 30 development cases, the procedure selected **shrinkage LDA on S with the README prior**. Inner
selection scored it 0.770, against 0.744 for the RBF SVM and 0.730 for logistic regression.

Univariate selection kept six diagnostics. Their class coefficients are physically coherent (Fig. 4):

- `progressive_model_gain` and `end_to_adjacent_ratio_log` point to *beam* (change growing with dose).
- `step_minus_progressive`, `adjacent_step_ratio_log` and `step_model_gain` point to *instrument* (an abrupt
  onset).
- `max_pair_excess_log` is lowest for *sample* (little residual change after registration).

The drift and detector-fixed features were not retained.

Cross-validated, this single configuration reaches 73.3 % / 78.6 (repeated), 76.7 % / 80.2 (LOSO) and 76.7 % /
80.3 (L2SO). These numbers are not selection-free; Table 2 is the headline.

In a label-permutation test (labels permuted within specimen; repeated 5×5 CV of the final candidate pipeline),
the observed score of 80.3 exceeded every one of 30 permuted runs (null 36.4 ± 11.9; p = 0.032, the minimum
attainable with 30 permutations).

![Standardised LDA coefficients of the six selected diagnostics.](../results/phase3b/figures/final_model_coefficients.png){width=70%}

![Leave-one-specimen-out performance by held-out specimen.](../results/phase3b/figures/loso_per_specimen.png){width=80%}

## 5.4 Test predictions

The 60 test predictions are 25 sample, 12 instrument and 23 beam.

| Specimen | sample | instrument | beam |
|---|---:|---:|---:|
| au | 4 | 4 | 0 |
| si | 6 | 2 | 0 |
| sto | 6 | 2 | 0 |
| mof | 0 | 0 | 7 |
| gr | 4 | 2 | 9 |
| bio | 5 | 2 | 7 |

The README states that the test classes are balanced, so *instrument* is probably under-predicted, consistent
with the cross-validated instrument recall of 0.5–0.8. Predictions were not rebalanced or edited. One case
(case-035) has a top-two score margin below 0.15 and is flagged as low-confidence.

The file passes structural validation (header `case,origin`, 60 unique IDs equal to the official test split,
valid labels) and is accepted by the official scorer.

# 6. Scientific audit

**Feature-development bias.** Both the Phase 3A features and the S diagnostics were designed after inspecting
development cases. Nested CV removes leakage from pre-processing and model selection. It cannot remove
optimism from feature design on the same 30 cases.

We limited this in four ways:

- S was designed from physical reasoning: step versus progressive change, Poisson normalisation, detector
  coordinates.
- S was frozen by checksum before any CV, after one design iteration.
- No S feature uses labels.
- The selection shortlist was declared before nested evaluation.

The true test performance may still be lower than Table 2.

**The specimen prior.** The admissibility mask encodes facts stated in the official README [1]. It is not learned
from labels, so it is legitimate prior knowledge. It is also physically plausible [4, 5]. Its effect is reported
separately. It helps the frozen features and is neutral for S, whose models already respect it.

**Leakage.** No step reads test labels. The test loader cannot access any label source. Selection never used test
data or test feedback. Spy-estimator tests confirm that no held-out case reaches any fit. Earlier results that
were selected after seeing the outer-fold scores are labelled optimistic, specifically:

- the Phase 2 best-of-14 headline of 63.3 %;
- the unmerged contingency branch's best-of-56.

**Validation integrity.** All configurations share identical outer splits. Aggregated and per-repeat metrics are
reported separately. Specimen-held-out protocols are included because random splits overstate generalisation
[17, 18]. The procedure, not the selected model, is the headline estimate [19]. A refinement stage (power
scaling, hierarchical models, in-fold decision offsets, ensembles) is implemented and unit-tested but was not run
for time. No claims are made about it.

# 7. Limitations

- **Sample size.** With 30 labelled cases, one case moves accuracy by 3.3 points. The 95 % Wilson interval for
  70 % accuracy is 52–83 %. The 95 % accuracy target is not supported by these data.
- **Hardest distinctions.** Sample ↔ instrument separation fails mainly for:
  - periodic SrTiO₃ lattices (period ≈ 4.4 px), where drift and steps alias;
  - low-dose apoferritin, where a weak late step resembles noise.
- **Uncalibrated scores.** Shrinkage-LDA scores are overconfident, and no abstention threshold could be
  validated.
- **Single folds per specimen.** LOSO folds are small, and `mof` is decided entirely by the prior.
- **Simulation only.** All data are simulated with one simulator (TEM-view). Performance here is not evidence of
  performance on experimental data [14, 15].

# 8. Reproducibility

All code is in `src/phase3b/`, and the configurations are `configs/phase3b.yaml` and `configs/final_model.yaml`.
The test suite has 30 tests, including leakage, scorer-equivalence, bibliography-window and submission-checksum checks.

Commands are in `docs/REPRODUCIBILITY_GUIDE.md`. `python -m src.phase3b.predict` regenerates
`submission/predictions.csv` bit-identically (SHA-256 `6160ff62…4dcc9f`). References were verified with
`python -m src.phase3b.verify_references` (`docs/VALENCY_LITERATURE_REVIEW.md`).

# References

All references were published or released between 1 January 2022 and 18 December 2026. Each was verified
against Crossref, its DOI or its official source.

1. R. dos Reis. *TEM-view at the Machine Learning for Microscopy Hackathon 3* — challenge kit, simulated data and
   official scorer, commit 8cc3755640e0c2b881a4c56113390a2a989ed2cc (14 Dec 2026).
   https://github.com/Advanced-EM/TEM-view-hackathon-2026
2. S. V. Kalinin, C. Ophus, P. M. Voyles, R. Erni, *et al.* Machine learning in scanning transmission electron
   microscopy. *Nature Reviews Methods Primers* **2**, 11 (2022). https://doi.org/10.1038/s43586-022-00095-w
3. M. Botifoll, I. Pinto-Huguet, J. Arbiol. Machine learning in electron microscopy for advanced
   nanocharacterization: current developments, available tools and future outlook. *Nanoscale Horizons* **7**,
   1427–1477 (2022). https://doi.org/10.1039/D2NH00377E
4. Y. Liang, Y. Zhou. Low-dose electron microscopy imaging for beam-sensitive metal–organic frameworks.
   *Journal of Applied Crystallography* **57**, 1270–1281 (2024). https://doi.org/10.1107/S1600576724007192
5. Z. Zhan, Y. Liu, W. Wang, G. Du, S. Cai, P. Wang. Atomic-level imaging of beam-sensitive COFs and MOFs by
   low-dose electron microscopy. *Nanoscale Horizons* **9**, 900–933 (2024). https://doi.org/10.1039/D3NH00494E
6. R. F. Egerton. Voxel dose-limited resolution for thick beam-sensitive specimens imaged in a TEM or STEM.
   *Micron* **177**, 103576 (2024). https://doi.org/10.1016/j.micron.2023.103576
7. R. F. Egerton, C. Nave. Damage-limited resolution for X-ray and electron microscopy of organic specimens.
   *Acta Crystallographica Section D* **82**, 471–483 (2026). https://doi.org/10.1107/S2059798326002445
8. H. Xue, M. Zhang, J. Liu, J. Wang, *et al.* Cryo-electron tomography related radiation-damage parameters for
   individual-molecule 3D structure determination. *Frontiers in Chemistry* **10**, 889203 (2022).
   https://doi.org/10.3389/fchem.2022.889203
9. D. Shi, R. Huang. Analysis and comparison of electron radiation damage assessments in cryo-EM by single
   particle analysis and micro-crystal electron diffraction. *Frontiers in Molecular Biosciences* **9**, 988928
   (2022). https://doi.org/10.3389/fmolb.2022.988928
10. P. J. Schubert, R. Saxena, J. Kornfeld. DeepFocus: fast focus and astigmatism correction for electron
    microscopy. *Nature Communications* **15**, 948 (2024). https://doi.org/10.1038/s41467-024-45042-3
11. T. Kusumi, S. Katakami, R. Ishikawa, K. Kawahara, *et al.* New Poisson denoising method for pulse-count STEM
    imaging. *Ultramicroscopy* **264**, 113996 (2024). https://doi.org/10.1016/j.ultramic.2024.113996
12. L. Kong, X. Zottig, J. Elferich, N. Grigorieff. Unbend, correction of local beam-induced sample motion in
    cryo-EM images using a 3D spline model. *eLife* **14**, RP109119 (version of record 2026).
    https://doi.org/10.7554/eLife.109119
13. J. D. Hollenbach, C. M. Pate, H. Jia, J. L. Hart, P. Clancy, M. L. Taheri. Real-time tracking of structural
    evolution in 2D MXenes using theory-enhanced machine learning. *Scientific Reports* **14**, 17881 (2024).
    https://doi.org/10.1038/s41598-024-66902-4
14. A. Leitherer, B. C. Yeo, C. H. Liebscher, L. M. Ghiringhelli. Automatic identification of crystal structures
    and interfaces via artificial-intelligence-based electron microscopy. *npj Computational Materials* **9**, 179
    (2023). https://doi.org/10.1038/s41524-023-01133-1
15. L. Rangel DaCosta, K. Sytwu, C. K. Groschner, M. C. Scott. A robust synthetic data generation framework for
    machine learning in high-resolution transmission electron microscopy (HRTEM). *npj Computational Materials*
    **10**, 165 (2024). https://doi.org/10.1038/s41524-024-01336-0
16. P. Xu, X. Ji, M. Li, W. Lu. Small data machine learning in materials science. *npj Computational Materials*
    **9**, 42 (2023). https://doi.org/10.1038/s41524-023-01000-z
17. K. Li, B. DeCost, K. Choudhary, M. Greenwood, J. Hattrick-Simpers. A critical examination of robustness and
    generalizability of machine learning prediction of materials properties. *npj Computational Materials* **9**,
    55 (2023). https://doi.org/10.1038/s41524-023-01012-9
18. M. D. Witman, P. Schindler. MatFold: systematic insights into materials discovery models' performance through
    standardized cross-validation protocols. *Digital Discovery* **4**, 625–635 (2025).
    https://doi.org/10.1039/D4DD00250D
19. S. Bates, T. Hastie, R. Tibshirani. Cross-validation: what does it estimate and how well does it do it?
    *Journal of the American Statistical Association* **119**, 1434–1445 (2024; online 2023).
    https://doi.org/10.1080/01621459.2023.2197686
20. S. Kapoor, A. Narayanan. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*
    **4**, 100804 (2023). https://doi.org/10.1016/j.patter.2023.100804
21. S. Kapoor, E. M. Cantrell, K. Peng, T. H. Pham, *et al.* REFORMS: consensus-based recommendations for
    machine-learning-based science. *Science Advances* **10**, eadk3452 (2024).
    https://doi.org/10.1126/sciadv.adk3452
22. scikit-learn developers. scikit-learn 1.7.1 (software release, July 2025). https://scikit-learn.org/
