# Phase 1 technical report: TEM variation origin audit

## Executive finding

The official baseline is a useful physical scaffold but is not a safe sample detector. On the 30 balanced
development cases it reaches 56.7% accuracy and 50.0 macro-F1, yet identifies only 1 of 10 sample cases. Its
development score under the challenge's test-style averaging rule is 51.2: 50.0 macro-F1 over all development
cases and 52.4 over the 14 contested graphene/apoferritin cases. The main opportunity is therefore not a large
model; it is a noise-aware, stage-aware representation that separates progressive specimen damage from apparent
correlation loss and tests detector defects for persistence in detector coordinates.

This phase did not use or infer hidden test labels. The 60 test series were loaded only for schema validation,
unlabeled feature extraction, and split-distribution checks.

## Official materials and reproducibility

The analysis uses official repository commit `8cc3755640e0c2b881a4c56113390a2a989ed2cc`. The challenge README,
starter notebook, public baseline, scorer, case table, labels, and all 90 NPZ files were inspected. The official
checkout remains clean and unmodified.

The starter notebook imports the public `features` and `classify` functions, reports development accuracy, and
displays the first and last frames of one case per class. Its Colab setup also connects to the pinned TEM-view
simulator, but the supplied challenge data and baseline require only NumPy and SciPy. The repository does not
provide a challenge-specific dependency lock. This workspace therefore supplies pinned `venv`/Conda
specifications and a batch analysis entry point. The unmodified baseline was run exactly as documented and wrote
90 predictions to `results/official_baseline_predictions.csv`.

## Dataset

Each case contains five `112 × 112` count images, sampled two seconds apart, and a `5 × 2` logged stage-position
array in nanometres. Case metadata contains specimen, accelerating voltage, pixel size, dose rate, and nominal
counts per pixel.

| Split | Cases | Labels available | Class balance |
| --- | ---: | --- | --- |
| Development | 30 | Yes | 10 sample, 10 instrument, 10 beam |
| Test | 60 | No | Hidden and not accessed |

All six specimen types occur in both splits. Development/test counts are: Si 4/8, apoferritin 7/14, Au 4/8,
graphene 7/15, UiO-66 4/7, and SrTiO3 4/8. Acquisition metadata is strongly tied to specimen: for example,
graphene has much higher dose and count levels than the other materials. These variables are physically relevant,
but an unconstrained learner could exploit simulator/material identity rather than temporal evidence.

The full machine-readable inventory is in `results/dataset_inventory.csv`. Thirty individual development-case
panels in `figures/dev_cases/` show frames 1/3/5, stage motion, intensity distributions, and Fourier contours. The
summary figures are `figures/dataset_overview.png`, `figures/representative_labeled_sequences.png`, and
`figures/baseline_performance_and_failures.png`.

## Official baseline performance

| Metric | Development result |
| --- | ---: |
| Accuracy | 56.7% |
| Macro-F1, all cases | 50.0 |
| Macro-F1, contested specimens | 52.4 |
| Test-style mean of the two macro-F1 scores | 51.2 |
| Sample F1 | 16.7 |
| Instrument F1 | 66.7 |
| Beam F1 | 66.7 |

Confusion matrix, with true classes in rows and predictions in columns:

| True / predicted | Sample | Instrument | Beam |
| --- | ---: | ---: | ---: |
| Sample | 1 | 4 | 5 |
| Instrument | 1 | 8 | 1 |
| Beam | 0 | 2 | 8 |

The baseline makes 13 errors. Nine are true sample cases: three are called instrument by the hot-pixel rule, one
by the single-jump rule, and five are called beam because registered correlation loss appears progressive. Two beam
cases are called instrument because one correlation drop dominates. The remaining errors are instrument cases
called beam and sample. Case-level values and rule explanations are in `results/baseline_dev_case_audit.csv` and
the exact metrics are in `results/baseline_dev_metrics.json`.

## Failure modes

1. **The hot-pixel test is not noise- or texture-calibrated.** It thresholds a pixel against a local median using a
   fixed multiplicative ratio. Bright lattice peaks and low-count Poisson excursions can satisfy that rule. This
   produces false instrument calls in sample cases 004, 009, and 060; case 004 alone reports 669 "hot" pixels,
   which is inconsistent with a sparse detector-defect interpretation.

2. **Correlation loss is treated as causal evidence.** After stage-based registration, a monotone fall in
   correlation is mapped to beam damage. Poisson noise, interpolation, periodic-lattice ambiguity, imperfect
   stage logging, and a changing field of view can create the same trajectory. Five sample cases are consequently
   called beam.

3. **The jump-versus-progressive rule has only four transitions.** A beam process can have a large early onset,
   while focus/astigmatism can evolve over more than one transition. Beam cases 051 and 052 cross the 70% single
   jump threshold and are called instrument; instrument case 055 looks progressive and is called beam.

4. **Detector persistence is not tested.** The current defect score is the maximum over independently detected
   frame anomalies. A real hot pixel or gain column should remain at the same detector coordinate across frames,
   whereas specimen contrast should move with the stage.

5. **Useful raw and Fourier evidence is discarded.** Per-frame mean normalization removes absolute intensity
   evolution before classification, and the classifier does not measure radial power, anisotropy, focus-like
   frequency redistribution, or dose-monotonic structural change.

6. **Hard thresholds have no uncertainty model.** Cases near `FLAT=0.1`, `JUMP=0.7`, or the defect thresholds
   receive a forced label even when the evidence is weak.

## Physics-guided feature plan

Build one compact case-level vector from complementary coordinate systems. Keep raw and normalized versions so
normalization cannot erase beam-current or damage evidence.

- **Stage-following sample evidence:** multiscale phase correlation around the logged displacement; residual
  displacement and registration confidence; correlation gain after stage alignment; overlap-aware normalized
  residual energy; and whether salient structure moves in specimen rather than detector coordinates.
- **Instrument evidence:** unlogged rigid drift; abrupt radial-FFT power redistribution associated with defocus;
  changes in Fourier anisotropy associated with astigmatism; persistent hot pixels/columns after variance
  stabilization; and spatially global, synchronous change points.
- **Beam evidence:** monotonic registered residual growth with cumulative dose; slopes and rank correlations of
  local contrast, high-frequency power, and structural similarity; spatially localized damage growth; and onset
  frame from a one-change-point versus gradual-trend comparison.
- **Noise and acquisition controls:** Anscombe or generalized variance stabilization for counts; expected Poisson
  residual scale; pixel size, dose per frame, and signal level used as calibration variables rather than direct
  class shortcuts.
- **Temporal shape:** total change, maximum single-step change, monotonicity, curvature, and robust change-point
  evidence. With five frames, report these as low-dimensional summaries rather than fitting a flexible sequence
  model.

The Phase 1 feature table in `results/physics_features_all_cases.csv` is an initial diagnostic implementation, not
a finalized model matrix. Several naive measurements, especially integer phase correlation on periodic lattices
and per-pixel Poisson outlier counts, are intentionally retained for audit and must be improved before modeling.

## Recommended classical-ML strategy

1. Freeze a versioned feature schema of roughly 12–20 physically named features. Remove redundant variables
   within each training fold and fit all transforms only on the training partition.
2. Establish two transparent baselines: regularized multinomial logistic regression and shrinkage LDA. Compare
   them with one shallow nonlinear model, such as depth-limited gradient boosting, only if cross-validation shows
   a stable gain. Use class weighting and avoid large hyperparameter searches.
3. Make leave-one-specimen-out grouped cross-validation the transfer stress test. Aggregate out-of-fold
   predictions before computing the challenge's all-case and contested-specimen macro-F1 scores. Also report a
   repeated stratified protocol as an in-distribution estimate, clearly separated from the grouped result.
4. Run every protocol both with and without specimen/acquisition metadata. A gain that disappears under
   leave-one-specimen-out evaluation is evidence of material/simulator shortcut learning. Hyperparameter tuning,
   scaling, feature selection, and calibration must remain inside nested folds.
5. Estimate uncertainty from repeated grouped resampling or a small bootstrap ensemble. Calibrate probabilities
   from out-of-fold predictions, report confidence intervals, reliability curves, and coverage versus accuracy
   under an explicit abstention threshold. With only 30 labels, treat calibration estimates as approximate.
6. Use permutation importance and signed logistic coefficients, supplemented by per-case feature contributions.
   Require explanations to agree with the physical decision path: stage-following, detector-fixed, abrupt optical
   change, or dose-progressive change.
7. Lock the development protocol and random seeds before producing test predictions. Do not tune against public
   leaderboard feedback case by case, and never derive thresholds from hidden labels.

## Gate before Phase 2

Proceed to model development only after replacing the defect detector with a persistence-aware, Poisson-calibrated
version and validating subpixel registration on periodic lattices. Then compare the compact models under the two
predeclared validation protocols. The target is not only a higher mean score, but a substantial recovery of sample
F1 without sacrificing the current 8/10 development recall for instrument and beam, together with an honest
low-confidence output for ambiguous five-frame series.
