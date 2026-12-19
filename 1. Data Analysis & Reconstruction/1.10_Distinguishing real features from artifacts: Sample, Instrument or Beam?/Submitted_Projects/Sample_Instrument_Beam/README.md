# Sample, Instrument or Beam?

### Physics-guided attribution of change in short transmission-electron-microscopy image series

**Umar Farooq · David Adenuga · Asmaa Elsaeed Ali Kashef**

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)](requirements-phase3b.txt)
[![scikit-learn 1.7.1](https://img.shields.io/badge/scikit--learn-1.7.1-F7931E)](requirements-phase3b.txt)
[![Tests](https://img.shields.io/badge/tests-30%20passing-2ea44f)](tests/)
[![Validation](https://img.shields.io/badge/validation-nested%20CV%20%C2%B7%20specimen--held--out-6f42c1)](#5-experimental-design-and-validation)

When a sequence of electron-microscope images changes over a few seconds, the change may be real (the specimen
moved), an artefact of the microscope (focus or detector), or damage caused by the electron beam itself. This
project addresses **TEM-view Hackathon 2026, Challenge 1.10**: deciding which of the three caused the change in
each of 90 five-frame simulated TEM series, with only 30 labelled examples. Instead of treating the problem as
generic image classification, we measure *how* each series changes over time and compare that against shot
noise. We then ask whether these physically interpretable measurements separate the three origins, including for
specimens never seen in training.

**Result in brief.** The final model's selection procedure was validated by nested cross-validation on the 30
development cases. It reaches a challenge score of **72.3** under repeated cross-validation (70.0 % accuracy)
and **81.0** when a whole specimen is held out (80.0 % accuracy), against 52.6 and 43.8 for the same procedure
on the earlier physics features. Beam damage is never missed; most errors confuse *sample* with *instrument*.
These are development-set estimates with wide uncertainty, **not hidden-test scores**. The original 95 %
accuracy target was **not** achieved.

<p align="center">
  <img src="figures/representative_labeled_sequences.png" alt="Five-frame TEM series for a sample, an instrument and a beam case" width="78%">
</p>
<p align="center"><em>Figure 1. Three labelled development series, five frames 2 s apart. Top: sample (apoferritin, case-031),
nothing changes but noise and stage motion. Middle: instrument (silicon, case-020), an abrupt optical change
between frames 2 and 3. Bottom: beam (UiO-66, case-034), the framework lattice is progressively destroyed by
accumulated dose.</em></p>

<p align="center">
  <a href="docs/FINAL_RESEARCH_PAPER.pdf"><b>Research paper</b></a> ·
  <a href="docs/TWO_PAGE_RESEARCH_SUMMARY.pdf"><b>Two-page paper</b></a> ·
  <a href="docs/FINAL_TECHNICAL_REPORT.md"><b>Technical report</b></a> ·
  <a href="docs/REPRODUCIBILITY_GUIDE.md"><b>Reproducibility guide</b></a> ·
  <a href="docs/VALENCY_LITERATURE_REVIEW.md"><b>Literature review</b></a>
</p>

---

## Contents

1. [Introduction and problem statement](#1-introduction-and-problem-statement)
2. [Research motivation and objectives](#2-research-motivation-and-objectives)
3. [Dataset and challenge design](#3-dataset-and-challenge-design)
4. [Research methodology](#4-research-methodology)
5. [Experimental design and validation](#5-experimental-design-and-validation)
6. [Results](#6-results)
7. [Scientific findings and discussion](#7-scientific-findings-and-discussion)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [Final predictions](#9-final-predictions)
10. [Repository structure](#10-repository-structure)
11. [Reproducibility and installation](#11-reproducibility-and-installation)
12. [Research documentation and references](#12-research-documentation-and-references)

---

## 1. Introduction and problem statement

**Transmission electron microscopy (TEM)** forms images by sending a high-energy electron beam through a thin
specimen and recording the transmitted electrons on a pixelated detector. Modern instruments record *series* of
images to follow dynamic processes, correct drift, or build up signal at low dose. In every series, the image
changes from frame to frame. Interpreting a series correctly therefore starts with a basic question: **what
caused the change?**

Three physically different sources produce change:

| Origin | What physically happens | What it should look like over time |
|---|---|---|
| **Sample** | The specimen is unchanged. Only the stage moves (as recorded in the stage log), and every frame carries independent shot (Poisson) noise | After undoing the logged stage motion, frames differ only by noise |
| **Instrument** | The microscope changes state: a sudden focus or astigmatism step, drift not recorded in the stage log, or a detector defect (hot pixels or columns) | A *step* at one moment, motion inconsistent with the stage log, or structure fixed in *detector* coordinates while the specimen moves |
| **Beam** | The electrons damage the specimen (radiolysis, knock-on displacement), so its structure degrades with accumulated dose | Change that *grows progressively* with time, and hence with dose |

**Why this matters.** Mistaking beam damage for genuine specimen dynamics corrupts scientific conclusions.
Mistaking an instrument artefact for damage, or the reverse, triggers the wrong correction. Autonomous
microscopes need to make this call during acquisition, without a human in the loop.

**Why it is hard.**

- **Visual overlap.** A defocus step, a few pixels of unlogged drift and early beam damage all lower the
  similarity between frames. A single frame-to-frame difference cannot tell them apart.
- **Noise.** Each frame is a low-count Poisson image (112 × 112 pixels), so real changes can be close to the
  noise level.
- **Specimen effects.** Periodic crystals such as SrTiO₃ alias small shifts. Textured or amorphous specimens
  limit how precisely frames can be registered. Each material responds differently to dose.
- **Very little data.** Only five frames per series and only 30 labelled series, so any learned model can easily
  memorise specimen identity instead of learning the physics of change.

## 2. Research motivation and objectives

The scientific question is not "which classifier scores best". It is:

> **Can physically meaningful, label-free measurements of the temporal and structural pattern of change in a
> five-frame series distinguish sample, instrument and beam origins, and do they generalise to specimens absent
> from training?**

Recent work (2022–2026) on machine learning for electron microscopy points the same way: small labelled sets,
beam-sensitive materials and leakage-prone evaluation favour interpretable, physics-informed representations
and grouped validation over large models. See the [literature review](docs/VALENCY_LITERATURE_REVIEW.md) for the
sources.

**Objectives**

1. **Audit** the official baseline and the dataset, to find where and why errors occur.
2. **Measure** the physics: registration against the stage log, noise-normalised structural change, detector
   persistence, optical (Fourier) signatures, and the time course of change.
3. **Learn** only from the 30 development labels, with every preprocessing and model-selection step inside the
   training folds.
4. **Validate** in ways that expose generalisation to unseen specimens, and quantify the uncertainty.
5. **Predict** the 60 unlabelled test cases with a fully pre-declared procedure, without any access to test
   labels.

## 3. Dataset and challenge design

The official data are provided by the challenge organisers. They are included unmodified as the Git submodule
[`official/`](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc), pinned at commit `8cc3755640e0c2b881a4c56113390a2a989ed2cc` (licence in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). The series were generated with the TEM-view simulator.

| Property | Value |
|---|---|
| Series | 90 cases: **30 labelled development** cases and **60 unlabelled test** cases |
| Development classes | Balanced: 10 sample, 10 instrument, 10 beam |
| Frames per series | 5 frames, 112 × 112 pixels, Poisson counts, acquired **2 s apart** |
| Auxiliary data | Logged stage position per frame (readout error ≈ 0.02 nm); metadata: specimen, kV, pixel size, dose rate, counts per pixel |
| Specimens | Gold (`au`), silicon (`si`), SrTiO₃ (`sto`), UiO-66 metal–organic framework (`mof`), graphene (`gr`), apoferritin in vitreous ice (`bio`) |
| Official score | `100 × ½ (macro-F1 over all cases + macro-F1 over the contested specimens gr and bio)` |

| Specimen | Development: sample / instrument / beam | Test cases |
|---|:---:|---:|
| au | 2 / 2 / 0 | 8 |
| si | 2 / 2 / 0 | 8 |
| sto | 2 / 2 / 0 | 8 |
| mof | 0 / 0 / 4 | 7 |
| gr (contested) | 2 / 2 / 3 | 15 |
| bio (contested) | 2 / 2 / 3 | 14 |

**Why specimen identity alone cannot determine the class.** The challenge README states that `mof` is always
beam and that `au`, `si` and `sto` are never beam. That removes some options but decides very little:

- every non-`mof` specimen still contains at least two classes;
- graphene and apoferritin contain all three;
- even a rule fitted to the development labels that predicts each specimen's majority class gets only **16 of
  30** cases right (53.3 %).

The deciding evidence therefore has to come from the images. In this project the README statements are used
only as a fixed admissibility prior, never as a learned feature.

**Integrity constraints, enforced throughout:**

- development labels never modified;
- test labels never accessed or inferred;
- test data never used for any supervised choice;
- official data and submodule unchanged;
- all preprocessing, feature selection, tuning and model selection fitted inside training folds only.

## 4. Research methodology

The work proceeded in four phases. Each phase was built on an audited and reproduced version of the previous
one.

<p align="center">
  <img src="results/phase3b/figures/methodology_diagram.png" alt="Seven-stage workflow from TEM series to test predictions" width="56%">
</p>
<p align="center"><em>Figure 2. Implemented workflow. Stages 1–2 are shared. The frozen 26-feature arm (3, dashed) is the comparison
baseline. The pairwise diagnostics (4) use the ten frame-pair residuals and fit an abrupt-step and a
dose-progressive model to them; the small matrices are schematic (measured ones are in Figure 5). The README
prior (5) is a fixed mask, not a learned feature. The selection procedure (6) is evaluated by nested
cross-validation, then fitted once on all 30 development cases to predict the 60 test cases (7). Vector versions:
<a href="results/phase3b/figures/methodology_diagram.svg">SVG</a>, <a href="results/phase3b/figures/methodology_diagram.pdf">PDF</a>.</em></p>

### 4.1 Phase 1: dataset exploration and baseline audit

We re-ran the unmodified public baseline, which classifies cases with fixed rules derived from frame
registration, and inventoried all 90 series.

- **Baseline on dev:** 56.7 % accuracy and challenge-style score 51.2.
- **Main failure:** it identified only **1 of 10 sample cases**, labelling apparent correlation loss as change.
- **Risk:** acquisition metadata (dose, counts) is strongly tied to specimen, so an unconstrained learner could
  exploit material identity instead of temporal evidence.

[Phase 1 report](docs/PHASE1_TECHNICAL_REPORT.md)

### 4.2 Phase 2: noise-aware registration and physics-guided features

**Registration.** Noise-aware, stage-constrained subpixel registration measures how far the observed image
motion departs from the logged stage motion (unlogged drift). Detector-persistence maps test whether a defect
stays fixed in detector coordinates while the specimen moves.

**Features.** Twenty interpretable case-level features summarise:
- registration quality and unlogged drift;
- noise-corrected structural change and its monotonicity, abruptness and localisation;
- detector hot-pixel and column evidence;
- Fourier power redistribution and anisotropy;
- intensity and contrast trends;
- a dose-normalised damage rate.

**Models.** Classical ML with fold-internal preprocessing. The best model raised sample recall to 8/10 (LDA
with specimen, 63.3 %, score 53.7), but instrument recall dropped to 3/10. That figure was also the best of 14
cells chosen after seeing results, so it is optimistic.

<p align="center">
  <img src="figures/phase2/registration/registration_validation.png" alt="Registration validation" width="92%">
</p>
<p align="center"><em>Figure 3. Registration validation. Left: on controlled subpixel shifts, refined registration error stays well
below the stage-prior error. Centre: shift error by specimen texture (largest for graphene). Right: on development
frames, correction beyond the stage log versus the gain in overlap correlation.</em></p>

<p align="center">
  <img src="figures/phase2/publication/feature_distributions_by_class.png" alt="Phase 2 feature distributions by class" width="70%">
</p>
<p align="center"><em>Figure 4. Four representative Phase 2 features on the 30 development cases. Individual summaries shift between
classes but overlap strongly, consistent with the saturation of these case-level features.</em></p>

[Phase 2 report](docs/phase2/PHASE2_TECHNICAL_REPORT.md) · [feature dictionary](docs/phase2/FEATURE_DICTIONARY.md)

### 4.3 Phase 3A: physical audit, validated optical and temporal features, freeze

- **Phase 3A.1** audited why instrument failures were missed.
- **Phase 3A.2** added six label-free measurements, each validated on synthetic TEM-view series with known
  ground truth:
  - CTF radial step;
  - Fourier quadrupole (astigmatism) step;
  - unlogged drift-velocity evidence;
  - step-versus-dose trajectory evidence;
  - detector-coordinate likelihood ratio;
  - robust global gain step.
- **Phase 3A.3** audited the pipeline end to end and **froze the 26-feature schema** (20 + 6) handed to the
  machine-learning phase.

Reports: [3A.1](results/phase3a1/PHASE3A1_PHYSICAL_AUDIT_REPORT.md) ·
[3A.2](results/phase3a2/PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md) ·
[3A.3](results/phase3a3/PHASE3A3_FINAL_PHYSICS_REPORT.md) ·
[handover to ML](results/phase3a3/PHYSICS_HANDOVER_TO_ML.md)

### 4.4 Phase 3B: diagnosing the representation bottleneck

**Reproduction.** Phase 3B began by reproducing everything before it:
- baseline predictions identical for all 90 cases;
- Phase 2 model metrics exactly;
- Phase 3A features to within 9 × 10⁻¹⁰.

**Diagnosis.** Inspecting the registered frames and the misclassified cases showed that the frozen summaries
discard two kinds of information:

1. **Interpolation-limited residuals.** After cubic subpixel shifting, the residuals of crystalline specimens
   were 10²–10⁴ times the Poisson level, even for *sample* cases. The physical signal was buried in
   interpolation error.
2. **Collapsed temporal structure.** Change was summarised only relative to frame 1. The decisive physics is in
   the pattern across all frame pairs.

**Pairwise diagnostics (S, 11 features).** A new, label-free extractor
([`supplementary.py`](src/phase3b/supplementary.py)) addresses both problems:

- it smooths each frame (Gaussian σ = 1.5 px) *before* shifting;
- it registers each frame within ±4 px of the stage-predicted position;
- it computes all **10 frame-pair residuals**, each normalised by its propagated Poisson variance (R<sub>ij</sub>
  ≈ 0 for pure noise);
- it fits two competing temporal models to the 10-pair matrix:
  - a **step** model: one onset, after which only pairs that straddle the onset differ;
  - a **progressive** model: change ∝ |i − j|, i.e. accumulating dose.

The extractor also measures unlogged drift (in units of the stage readout error) and residual structure fixed in
detector coordinates. It was frozen by SHA-256 after one design iteration and before any cross-validation, and
was applied to the test cases only afterwards.

<p align="center">
  <img src="results/phase3b/figures/pair_matrix_physics.png" alt="Pair-residual matrices and diagnostic scatter" width="62%">
</p>
<p align="center"><em>Figure 5. (a) Noise-normalised pair-residual matrices log₁₀(1 + R<sub>ij</sub>) for the three cases of Figure 1: near
zero (sample), a block after the step onset (instrument), growth away from the diagonal (beam). (b) All 30
development cases on two diagnostics. Beam separates on the dose-progressive side; sample and instrument
overlap.</em></p>

### 4.5 Machine-learning development and nested model selection

**Model space.** The sweep spans **216 configurations**:
- **12 model families:** L1/L2/elastic-net logistic regression, shrinkage LDA, regularised QDA, Gaussian naive
  Bayes, k-NN, linear and RBF SVM, random forest, extra trees, gradient boosting;
- **6 feature sets:** Phase 2 (20), Phase 2 + three Phase 3A features (23), frozen 26, S, Phase 2 + S, and
  frozen 26 + S;
- **3 specimen treatments:** none, learned one-hot as a control, and the fixed README prior.

**Inside every training fold:** median imputation, scaling, a variance filter, univariate feature selection
(k ∈ {6, 10, all}), and hyperparameter search by inner 3-fold CV.

**Selection.** A best-of-sweep model is optimistically biased, so the submitted model is chosen by a
**pre-declared selection procedure**: `SelectBestCandidate` chooses among 12 candidates (logistic, LDA, RBF SVM
and extra trees, each on S, Phase 2 + S and frozen 26 + S, all with the prior) by inner CV. This whole
procedure, selection included, is what the headline numbers evaluate (nested CV).

### 4.6 Final model and prediction generation

Fitted once on all 30 development cases, the procedure selected **shrinkage LDA on six of the S diagnostics,
with the README prior** (`lda|S`, [`configs/final_model.yaml`](configs/final_model.yaml)). It then predicted the
60 test cases through a loader that never reads any label source.

## 5. Experimental design and validation

| Protocol | Design | What it tests |
|---|---|---|
| **Repeated stratified CV** | 10 repeats × 5 folds (seed 20261218); each case predicted 10 times | Main estimate and split-to-split spread |
| **Leave-one-specimen-out (LOSO)** | 6 folds, each holding out one specimen entirely | Generalisation to an unseen material |
| **Leave-two-specimens-out (L2SO)** | All 15 specimen pairs held out | Harder specimen shift, with less training diversity |
| **Nested selection** | Model choice made by inner CV inside each outer training fold | Removes model-selection optimism |
| **Uncertainty** | Case bootstrap (95 % CI), Wilson intervals, within-specimen label permutation (30 permutations) | Statistical confidence with n = 30 |

The outer splits are identical for every configuration, so comparisons are paired.

**Metrics.** We report:
- accuracy;
- macro-F1 (the unweighted mean of per-class F1);
- macro-F1 on the contested specimens (graphene and apoferritin);
- the official challenge score, the mean of the last two ×100;
- per-class precision, recall and F1, and confusion matrices.

**Why accuracy is not enough.** Accuracy rewards getting the easy cases right. Beam on UiO-66 is fixed by the
prior, and beam damage in general is distinctive. Accuracy also hides which class fails. Macro-F1 weights the
three classes equally. The contested-specimen term measures performance exactly where specimen knowledge cannot
help.

**What 30 cases allow.** One case moves accuracy by 3.3 points. The 95 % Wilson interval for 70 % accuracy is
52–83 %, and bootstrap intervals on the challenge score span about 25–40 points. Differences of a few points
between models are not meaningful.

**Leakage and selection-bias controls:**
- automated tests assert disjoint folds and no specimen overlap in grouped protocols;
- a spy estimator confirms that no validation case reaches any `fit` call;
- the test features carry no labels;
- the S extractor was frozen before any cross-validation;
- the nested procedure scores the selection step itself.

One caveat remains: the Phase 3A and 3B features were designed by people who had looked at the development
images. Nested CV cannot remove that.

**Development estimates versus hidden-test performance.** Every number below comes from cross-validation on the
30 labelled development cases. The 60 test labels are hidden. This repository contains **no hidden-test score**
and **does not record an official competition submission**.

## 6. Results

Sources: [`selection_summary.csv`](results/phase3b/experiments/selection_summary.csv),
[`sweep_summary.csv`](results/phase3b/experiments/sweep_summary.csv),
[`intervals.csv`](results/phase3b/uncertainty/intervals.csv),
[`permutation_test.json`](results/phase3b/uncertainty/permutation_test.json). The technical report has the full
tables.

### 6.1 Headline: nested estimates of the complete selection procedure

| Features available to the procedure | Protocol | Accuracy (Wilson 95 %) | Macro-F1 | Contested F1 | **Challenge score** (bootstrap 95 %) |
|---|---|---|---:|---:|---|
| **Frozen 26 + S (submitted)** | Repeated 10×5 | **70.0 %** (52–83) | 69.3 | 75.2 | **72.3** (49.5–88.8) |
| | LOSO | **80.0 %** (63–90) | 79.4 | 82.6 | **81.0** (59.7–94.5) |
| | L2SO | **73.3 %** (56–86) | 72.5 | 55.0 | **63.7** (48.1–74.1) |
| Frozen 26 only | Repeated 10×5 | 63.3 % (46–78) | 62.4 | 42.9 | 52.6 (33.1–71.3) |
| | LOSO | 60.0 % (42–75) | 60.0 | 27.5 | 43.8 (27.3–58.7) |
| | L2SO | 63.3 % (46–78) | 61.9 | 29.6 | 45.8 (27.7–61.7) |

Reference points:

| Method | Challenge score |
|---|---:|
| Public baseline (challenge README, **test** set) | 50.2 |
| Public baseline (development set, fitted rules, not cross-validated) | 51.2 |
| Phase 2 best (best-of-14, optimistic) | 53.7 |

Further statistics:

- **Per-repeat spread** (submitted procedure, repeated CV): 71.9 ± 4.9 (mean ± SD over the 10 repeats).
- **Label-permutation test** on the selected candidate (repeated 5×5 CV, labels permuted within specimen):
  observed 80.3, null 36.4 ± 11.9, **p = 0.032**, the smallest p-value attainable with 30 permutations.

> **The 95 % accuracy target was not achieved.** The best honest estimate is 70–80 % accuracy, depending on the
> protocol, with intervals reaching down to the low 50s.

### 6.2 Class-wise performance and confusion matrices

Submitted procedure, nested estimates; each cell shows precision / recall / F1:

| Class | Repeated 10×5 | LOSO | L2SO |
|---|---|---|---|
| Sample | 0.55 / 0.60 / 0.57 | 0.75 / 0.60 / 0.67 | 0.62 / 0.50 / 0.56 |
| Instrument | 0.62 / 0.50 / 0.56 | 0.73 / 0.80 / 0.76 | 0.64 / 0.70 / 0.67 |
| Beam | 0.91 / 1.00 / 0.95 | 0.91 / 1.00 / 0.95 | 0.91 / 1.00 / 0.95 |

Confusion matrices: rows are the true class and columns the predicted class, both in the order sample,
instrument, beam:

| Repeated 10×5 | LOSO | L2SO |
|:---:|:---:|:---:|
| `6  3  1`<br>`5  5  0`<br>`0  0 10` | `6  3  1`<br>`2  8  0`<br>`0  0 10` | `5  4  1`<br>`3  7  0`<br>`0  0 10` |

<p align="center">
  <img src="results/phase3b/figures/confusion_matrices.png" alt="Confusion matrices across the project" width="100%">
</p>
<p align="center"><em>Figure 6. Development-set confusion matrices across the project: the public baseline (rules fitted on dev),
Phase 2 LDA with specimen, the frozen-26 logistic reference with prior, the selected candidate lda|S evaluated
directly (repeated CV and LOSO), and the nested selection procedure (repeated CV, the unbiased estimate above).</em></p>

<p align="center">
  <img src="results/phase3b/figures/per_class_recall.png" alt="Per-class recall under repeated CV" width="72%">
</p>
<p align="center"><em>Figure 7. Per-class recall under repeated CV for successive representations. The rightmost group is the selected
candidate lda|S evaluated directly, not the nested procedure. The dotted line marks the 95 % target.</em></p>

### 6.3 Model-family comparison

<p align="center">
  <img src="results/phase3b/figures/model_comparison.png" alt="Twelve model families on frozen versus pairwise features" width="92%">
</p>
<p align="center"><em>Figure 8. All 12 model families with the README prior, on the frozen 26 features (left) and on S (right). Bars:
repeated-CV per-repeat mean ± SD; diamonds: LOSO; dotted line: public baseline on test (50.2). These are sweep
results (one configuration per family), not nested estimates.</em></p>

Mean challenge score over the 12 families (README prior):

| Feature set | Repeated 10×5 | LOSO | L2SO |
|---|---:|---:|---:|
| Phase 2 (20) | 42.3 | 41.7 | 42.4 |
| Phase 2 + 3 Phase 3A features (23) | 43.0 | 38.7 | 41.8 |
| Frozen 26 | 41.8 | 41.0 | 42.9 |
| Phase 2 + S | 77.1 | 58.3 | 65.1 |
| Frozen 26 + S | 73.1 | 62.1 | 64.0 |
| **S** | **77.7** | **79.6** | **82.0** |

All 12 families improve with S under every protocol, by 21–55 points over the frozen 26 features (20.7–55.4,
depending on family and protocol). The best frozen-feature family is still below the worst S family under
repeated CV. The representation, not the choice of classifier, determines performance.

### 6.4 Feature and metadata ablation

<p align="center">
  <img src="results/phase3b/figures/ablation_feature_sets_metadata.png" alt="Feature-set and metadata ablation" width="92%">
</p>
<p align="center"><em>Figure 9. Ablation for one model family (L2 logistic regression, nested tuning) across the six feature sets and three
specimen treatments, under each protocol.</em></p>

- **S alone dominates.** Appending the frozen features to S lowers specimen-held-out scores: the extra
  dimensions add specimen-specific variation that does not transfer.
- **Learned specimen encoding does not help.** One-hot specimen encoding never improves specimen-held-out
  performance. For L2 logistic on S under LOSO, it falls from 82.0 to 74.0.
- **The fixed prior helps only the weaker features.** It helps the frozen features and is neutral for S.

### 6.5 Validation stability

<p align="center">
  <img src="results/phase3b/figures/validation_stability.png" alt="Challenge score per CV repeat" width="72%">
</p>
<p align="center"><em>Figure 10. Challenge score for each of the 10 repeats of 5-fold stratified CV (bar = mean). The selected candidate
lda|S, evaluated directly, scores above every repeat of the three earlier representations, with a much smaller
spread.</em></p>

### 6.6 Generalisation across unseen specimens

<p align="center">
  <img src="results/phase3b/figures/loso_per_specimen.png" alt="Leave-one-specimen-out accuracy per specimen" width="72%">
</p>
<p align="center"><em>Figure 11. Accuracy on each held-out specimen (correct / cases above each bar): frozen-26 logistic with prior
(grey) versus the selected candidate lda|S (blue).</em></p>

The pairwise diagnostics transfer best to the **contested** specimens:

| Specimen | Selected candidate (`lda\|S`) | Frozen-26 logistic + prior |
|---|---:|---:|
| graphene | 7/7 | 3/7 |
| apoferritin | 5/7 | 3/7 |
| `au` | 3/4 | 4/4 |
| `si` | 2/4 | 3/4 |
| `sto` | 2/4 | 2/4 |
| `mof` | 4/4 (decided by the prior) | 4/4 |

Silicon and SrTiO₃ stay hard, because their periodic lattices obscure small shifts and steps. Gold and silicon
are each one case worse with S than with the frozen features.

## 7. Scientific findings and discussion

**1. Change has to be described as a time course, not a snapshot.** The frozen features summarise change
relative to the first frame. Across 12 model families they average a challenge score of about 42, below the
public baseline. Describing the full 10-pair residual matrix, and asking whether it looks like a *step* or a
*dose-driven accumulation*, raises the same families to about 78–82 on S. We attribute the gain to making the
measurement noise-calibrated (residuals in units of Poisson variance) and temporal.

**2. Beam damage is reliably recognised because its physics is distinctive.** Dose damage accumulates
monotonically: frames further apart differ more. No other origin produces that pattern. Beam recall is 1.0 in
every protocol. The final model's coefficients confirm it: progressive-model gain and the end-to-adjacent change
ratio point to beam. The only false-beam error is a single sample case (for the selected candidate, apoferritin case-085), which
keeps beam precision at 0.91.

<p align="center">
  <img src="results/phase3b/figures/final_model_coefficients.png" alt="Final LDA coefficients" width="66%">
</p>
<p align="center"><em>Figure 12. Standardised coefficients of the final LDA on its six selected diagnostics. Progressive-model gain and
end-to-adjacent ratio point to beam. Step-minus-progressive, adjacent-step ratio and step-model gain point to
instrument. A low maximum pair excess points to sample.</em></p>

**3. Sample versus instrument is the unresolved boundary.** All three confusion matrices share one pattern:

- beam is clean;
- 5–8 of the 30 cases are sample ↔ instrument confusions;
- one further sample case is predicted as beam.

These errors are therefore not all sample ↔ instrument. Case-level analysis of the selected candidate (repeated
CV) traces the confusions to identifiable physics:

| Error | Cases | Cause |
|---|---|---|
| Instrument → sample | SrTiO₃, two cases | Periodic-lattice aliasing |
| Instrument → sample | Si, one case | Large unlogged drift, while drift also occurs in genuine sample cases |
| Instrument → sample | Apoferritin, one case | A weak, late step at frame 5 |
| Sample → instrument | Si and SrTiO₃ | Texture-limited residual floors mimic a step |

With only five frames, one noisy pair can resemble a step.

**4. Generalisation depends on which specimens are seen in training.** Contested-specimen F1 is 82.6 under LOSO
but 55.0 under L2SO. Removing two materials at once removes much of the evidence for what normal residual floors
look like. The procedure transfers well to unseen *contested* specimens, yet remains sensitive to training
diversity.

**5. Specimen knowledge is useful only as physics, not as a feature.** Encoding the README's physical
admissibility statements as a fixed mask is safe. Letting a model learn specimen identity hurts held-out
specimens. The pairwise diagnostics already respect the prior without it.

**Scientific implication.** On this simulated benchmark, the origin of change in short TEM series is largely
recoverable from a handful of noise-calibrated temporal statistics. The remaining ambiguity is physical, not
algorithmic: separating a small optical step from shot noise on a periodic or low-dose specimen requires better
measurements of focus and astigmatism, not a larger classifier.

## 8. Limitations and future work

**Limitations**

- **Small labelled set.** 30 cases, 10 per class. Every estimate carries wide intervals (Section 6.1), and the
  ranking of close models is not reliable.
- **Limited specimen diversity.** Six specimens, some with four development cases. LOSO folds are small, and
  `mof` is beam-only by design and decided by the prior.
- **Persistent sample ↔ instrument confusion,** concentrated in SrTiO₃, Si and low-dose apoferritin.
- **Features designed on the same data.** The Phase 3A and Phase 3B features were designed after inspecting
  development images. Freezing and nested CV limit, but cannot remove, this optimism, so test performance may be
  lower.
- **Uncalibrated scores.** Shrinkage-LDA class scores are overconfident; several errors carry scores near 1. No
  abstention threshold could be validated on 30 cases.
- **Possible class imbalance in the predictions.** 12 of the 60 test predictions are instrument, although the
  README states the test classes are balanced. Instrument is probably under-predicted. The predictions were not
  adjusted.
- **Simulated data.** All data come from one simulator. Performance on experimental TEM series is untested.
- **Refinement stage not run.** It (feature scaling variants, a hierarchical classifier, in-fold decision
  offsets, ensembles) is implemented and unit-tested, but was not run for lack of time. No results are claimed
  for it.

**Future work** (proposed, not yet carried out)

- Lattice-aware registration for periodic crystals, to separate aliasing from genuine steps.
- Explicit per-frame estimation of defocus and astigmatism from the Fourier transform (Thon rings), giving a
  direct physical test for optical steps.
- Probability calibration and abstention ("uncertain") once more labelled data are available.
- More specimens and longer series, generated with the same simulator, to test generalisation beyond six
  materials.
- Validation on experimental TEM series with independently known origins.

## 9. Final predictions

[`submission/predictions.csv`](submission/predictions.csv) is the project's prediction file for the 60 test
cases.

| Property | Value |
|---|---|
| Format | CSV, header `case,origin`, 60 rows, one per official test case; labels in {sample, instrument, beam} |
| Produced by | `python -m src.phase3b.predict` from [`configs/final_model.yaml`](configs/final_model.yaml), fitted on the 30 development cases only |
| Selected model | `lda\|S`: shrinkage LDA on six pairwise diagnostics + README prior |
| SHA-256 | `6160ff6239e4476419e7441db2d65fc4cd2b8b899b7cbcf01df42a367a4dcc9f` (regenerated byte-identically) |
| Predicted counts | 25 sample · 12 instrument · 23 beam |
| Provenance | Input checksums and selection scores in [`final_model_manifest.json`](results/phase3b/final/final_model_manifest.json); per-case scores and a low-confidence flag in [`test_predictions_detailed.csv`](results/phase3b/final/test_predictions_detailed.csv) |

**What has been validated.** The file has the correct header and the 60 unique case IDs of the official test
split, and its labels are valid. The unmodified official scorer parses it
([acceptance record](results/phase3b/final/official_scorer_acceptance.json)).

**What has not.** This is a *format* check only. The hidden test labels were never accessed, so the file's
accuracy is unknown. The predicted counts are not evidence of correctness.

## 10. Repository structure

```text
TEM-Hackathon-2026/
├── official/                 Official challenge repository (Git submodule, pinned, unmodified)
│
├── src/                      Source code, one package per phase
│   ├── phase1_analysis.py    Dataset inventory and baseline audit
│   ├── phase2/               Registration, detector persistence, 20 features, models, ablations
│   ├── phase3a1/             Physical audit of instrument failures
│   ├── phase3a2/             Six physics features + synthetic validation
│   ├── phase3a3/             End-to-end audit and 26-feature freeze
│   └── phase3b/              Pairwise diagnostics, experiments, nested selection, uncertainty,
│                             prediction, figures, document builders
│
├── configs/                  phase3b.yaml (experiment grid) · final_model.yaml (submitted model)
├── tests/                    pytest suite: integrity, schema, leakage, scoring, submission format, documents
├── submission/               predictions.csv: final test predictions
│
├── results/                  Versioned outputs per phase
│   ├── phase3a1–3a3/         Audit tables, validated features, frozen schema, handover
│   └── phase3b/              features/ · experiments/ · uncertainty/ · final/ · figures/
├── figures/                  Phase 1–2 audit and publication figures
│
├── docs/                     Research paper, two-page paper, technical report, literature review,
│                             reproducibility guide, project audit, verified references
├── notebooks/                Notebook index (the official starter notebook stays in the submodule)
└── requirements-*.txt · environment.yml · THIRD_PARTY_NOTICES.md
```

## 11. Reproducibility and installation

**Requirements.** Python 3.13 (3.13.3 was used) and a CPU only, no GPU. The pinned scientific stack is in
[`requirements-phase3b.txt`](requirements-phase3b.txt): NumPy 2.3.1, SciPy 1.16.0, pandas 2.3.1, scikit-learn
1.7.1. Document builds additionally need [`requirements-docs.txt`](requirements-docs.txt) and LibreOffice; the
full paper also needs Chromium.

```bash
git clone --recurse-submodules https://github.com/Nuga-D/TEM-Hackathon-2026.git
cd TEM-Hackathon-2026
git -C official rev-parse HEAD     # expect 8cc3755640e0c2b881a4c56113390a2a989ed2cc

python3.13 -m venv .venv && source .venv/bin/activate     # or: conda env create -f environment.yml
python -m pip install -r requirements-phase3b.txt
export OMP_NUM_THREADS=1
```

**Verify and regenerate the predictions** (a few minutes):

```bash
python -m pytest tests -q                       # 30 tests: integrity, schema, leakage, scoring, format, documents
python -m src.phase3b.predict                   # refit on the 30 dev cases → submission/predictions.csv
sha256sum submission/predictions.csv            # expect 6160ff62…4dcc9f
python -m src.phase3b.predict --validate-only   # structural validation against the official test split
```

**Reproduce the Phase 3B experiments.** The sweep takes about 1–2 h on 8 cores and the nested selection about
35 min.

```bash
python -m src.phase3b.extract_frozen_features --split dev     # repeat with --split test
python -m src.phase3b.supplementary --split dev               # repeat with --split test
sha256sum -c results/phase3b/features/supplementary_v1_freeze.sha256
python -m src.phase3b.experiments --stage sweep               # 216 configurations × 3 protocols
python -m src.phase3b.experiments --stage selection           # nested estimates of the selection procedure
python -m src.phase3b.uncertainty --permutations 30           # bootstrap, Wilson, permutation test
python -m src.phase3b.report_figures                          # results figures
python -m src.phase3b.methodology_diagram                     # workflow figure (SVG, PDF, PNG)
python -m src.phase3b.physics_figure                          # pair-residual figure
```

**Rebuild the papers:**

```bash
python -m pip install -r requirements-docs.txt
python -m src.phase3b.build_two_page_paper    # two-column DOCX → LibreOffice PDF; fails unless exactly 2 pages
python -m src.phase3b.build_documents         # full paper + two-page paper, citation and 2022–2026 date audit
```

**Earlier phases.** Phase 2 needs only [`requirements-phase2.txt`](requirements-phase2.txt):

```bash
python official/challenges/05-sample-instrument-beam/baseline.py \
       official/challenges/05-sample-instrument-beam/data results/official_baseline_predictions.csv
python src/phase1_analysis.py
for m in validate_registration validate_detector features modeling ablation visualize_phase2 verify_phase2; do
  python -m src.phase2.$m
done
```

The Phase 3A steps are documented in each phase's README:
- [3A.1](results/phase3a1/README.md);
- [3A.2](results/phase3a2/README.md): its synthetic validation also needs Node.js and a local TEM-view checkout;
- [3A.3](results/phase3a3/README.md).

The [reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) lists every command with expected outputs, runtimes
and checksums. Phase 2 has its own [reproduction guide](docs/phase2/REPRODUCIBILITY.md).

## 12. Research documentation and references

| Document | Description |
|---|---|
| [**Research paper**](docs/FINAL_RESEARCH_PAPER.pdf) ([DOCX](docs/FINAL_RESEARCH_PAPER.docx), [Markdown](docs/FINAL_RESEARCH_PAPER.md)) | Full paper: background, methods, all experiments, discussion |
| [**Two-page paper**](docs/TWO_PAGE_RESEARCH_SUMMARY.pdf) ([DOCX](docs/TWO_PAGE_RESEARCH_SUMMARY.docx)) | IEEE-style two-column condensed paper with validation tables and 13 references |
| [Technical report](docs/FINAL_TECHNICAL_REPORT.md) | Phase 3B design decisions, full result tables, error analysis, prediction generation |
| [Literature review](docs/VALENCY_LITERATURE_REVIEW.md) | Search log and claim-to-source map; 22 references, all published 2022–2026 |
| [Verified bibliography](docs/references/verified_references.json) | DOI, publication date and status of each reference, checked against Crossref |
| [Reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) | Environment, commands, determinism, checksums, prediction provenance |
| [Project audit](docs/FINAL_PROJECT_AUDIT.md) | Integrity, leakage and deliverable audit of all phases |
| [Phase 1 report](docs/PHASE1_TECHNICAL_REPORT.md) · [Phase 2 report](docs/phase2/PHASE2_TECHNICAL_REPORT.md) | Baseline audit; registration and physics features |
| [Phase 3A.1](results/phase3a1/PHASE3A1_PHYSICAL_AUDIT_REPORT.md) · [3A.2](results/phase3a2/PHASE3A2_FEATURE_DEVELOPMENT_REPORT.md) · [3A.3](results/phase3a3/PHASE3A3_FINAL_PHYSICS_REPORT.md) | Physical audit, feature validation, frozen schema |

---

**Authors.** Umar Farooq, David Adenuga and Asmaa Elsaeed Ali Kashef. Team TEM-Hackathon-2026, TEM-view
Hackathon 2026, Challenge 1.10. Official challenge material keeps its original licence; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
