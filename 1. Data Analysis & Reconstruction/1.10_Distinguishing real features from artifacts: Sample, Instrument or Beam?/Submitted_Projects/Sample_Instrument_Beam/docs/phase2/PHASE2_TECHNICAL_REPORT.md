# Phase 2 technical report: physics-guided TEM variation classification

## Executive finding

The Phase 2 framework corrects the official baseline's most important failure: repeated cross-validated sample
recall rises from the baseline's 1/10 to 8/10. The best repeated stratified result, shrinkage LDA with specimen
metadata, reaches 63.3% accuracy, 60.8 macro-F1, and a 53.7 challenge-style score, compared with the official
baseline's fitted-development values of 56.7%, 50.0, and 51.2. This gain is not a solved classification problem:
instrument recall falls from 8/10 to 3/10, and the same LDA configuration scores only 33.4 under
leave-one-specimen-out validation. The reliable conclusion is therefore that noise-aware physical features recover
sample variation, while material-independent separation of instrument and specimen changes remains the central
Phase 3 problem.

No hidden test labels were accessed or inferred. Test images were transformed into label-free features only, and
no final test predictions were generated. Results describe this small simulated development set and do not
establish generalization to experimental TEM data.

## Data and implementation boundary

The official data contain 90 five-frame TEM sequences: 30 labeled development cases, balanced across sample,
instrument, and beam origins, and 60 unlabeled test cases. Each case includes raw images, stage positions, pixel
size, dose information, and acquisition metadata. The Phase 2 implementation reads the official checkout without
modifying it and writes new code, results, figures, and documentation to separate Phase 2 folders.

The model matrix has 20 case-level features. Raw counts are retained for absolute intensity and contrast
measurements; normalized and variance-stabilized representations serve different physical measurements. The full
definitions, units, interpretations, and limitations are in [the feature dictionary](FEATURE_DICTIONARY.md).

## Noise stabilization and registration

For raw electron counts \(I_t(x,y)\), the Anscombe transform

\[
A_t(x,y)=2\sqrt{I_t(x,y)+3/8}
\]

makes Poisson variance approximately constant without discarding the original counts. Registration begins from the
logged stage displacement, converted through the case pixel calibration. For candidate shift \(s\), it maximizes a
stage-regularized multiscale objective

\[
J(s)=w_L\,\mathrm{NCC}_{\Omega(s)}(G_L A_0,G_L T_sA_t)
     +w_H\,\mathrm{NCC}_{\Omega(s)}(G_H A_0,G_H T_sA_t)
     -\lambda\lVert s-s_{\mathrm{stage}}\rVert^2,
\]

where \(T_s\) is a subpixel translation and \(\Omega(s)\) is the non-wrapped valid overlap. A coarse local search
followed by continuous refinement lets the stage prior resolve neighboring periodic-lattice peaks while allowing
stage uncertainty and calibration error. Similarity is never computed across wrapped borders. The retained overlap
also accommodates changing fields of view.

Across 36 synthetic displacements spanning silicon lattice, graphene, and apoferritin images, the stage prior's
0.621-pixel RMSE fell to 0.082 pixels after refinement. Median error fell from 0.314 to 0.028 pixels, and 35/36
trials improved. Representative development sequences gained a median 0.0448 in the registration objective while
retaining at least 80.5% valid overlap. The remaining limitation is genuine periodic ambiguity: confidence is a
peak-separation score, not a calibrated probability that a lattice period was selected correctly.

![Registration validation](../../figures/phase2/registration/registration_validation.png)

## Detector-coordinate persistence

The official baseline marks isolated high-intensity candidates with a fixed threshold, so bright atoms and Poisson
fluctuations can resemble detector defects. Phase 2 first suppresses local structural background in stabilized
coordinates, converts residuals to robust z-scores, and requires a \(z>6\) excursion at the same detector pixel in
at least two consecutive frames. Column defects additionally require same-sign temporal persistence and more than
55% row coherence. The same tests are repeated after specimen alignment. Detector evidence is strengthened only
when persistence is greater in detector coordinates than in specimen coordinates, with reduced identifiability
when stage motion is too small to separate the coordinate systems.

Cases 004, 009, and 060 are labeled sample but were called instrument by the baseline. The baseline accumulated
2,330 candidate hot pixels across those cases; the persistence analysis finds zero detector-fixed persistent hot
pixels. This removes the bright-lattice/shot-noise false positive. Among seven audited instrument cases selected by
the baseline's detector branch, persistent hot pixels or columns remain in three (017, 048, and 073). That is an
important limitation rather than a detector miss rate: the other instrument cases may reflect transient or
non-detector instrument changes that should be represented by separate optical features.

![Detector persistence audit](../../figures/phase2/detector/detector_persistence_summary.png)

## Physical feature set

The 20 features form four families:

- **Registration and structure:** stage alignment gain, unlogged displacement, registration confidence, registered
  NCC, and Poisson-noise-corrected structural change.
- **Temporal and intensity:** structural slope and monotonicity, abruptness, spatial localization, raw intensity and
  contrast slopes, and dose-normalized damage rate.
- **Detector persistence:** persistent detector hot-pixel and column strength, each compared with the corresponding
  specimen-coordinate evidence.
- **Fourier behavior:** radial power redistribution, high-frequency loss, anisotropy change, and orientation change.

For Gaussian-smoothed stabilized images \(G_t=g*A_t\), the structural change subtracts the expected independent
noise contribution \(\nu=2\sum g^2\):

\[
D_t=\frac{\max\{\operatorname{MSE}_{\Omega_t}(G_t-G_0)-\nu,0\}}
          {\operatorname{Var}_{\Omega_t}(G_0)}.
\]

Fourier power is computed after alignment, mean normalization, mean removal, and Hann windowing. Radial bands are
expressed in cycles per pixel because simulator images do not provide a uniformly comparable physical field of
view. The anisotropy and orientation derive from the eigenvalues and principal eigenvector of the Fourier
second-moment tensor. Orientation change is down-weighted conceptually when anisotropy is weak, because its angle
then has little physical meaning.

## Transparent classifier

The rule classifier encodes three mechanisms. Persistent detector-coordinate evidence supports instrument;
monotonic structural change with limited abruptness supports beam; and stage-following structure with moderate
end-to-end similarity supports sample. Its thresholds are selected inside each training fold for cross-validation.

On the full development data used for fitting, the rule system obtains 56.7% accuracy and 56.0 macro-F1: sample
precision/recall/F1 are 0.60/0.60/0.60, instrument 0.50/0.40/0.44, and beam 0.58/0.70/0.64. Its contested-case
macro-F1 is 25.2 and challenge-style score is 40.6. Repeated cross-validation is lower (40.0% accuracy, 40.4
macro-F1, 25.8 challenge score), showing that several apparently useful thresholds are not stable with only 30
cases. The fitted rule confusion matrix is
\(\begin{bmatrix}6&2&2\\3&4&3\\1&2&7\end{bmatrix}\) for true rows and predicted columns ordered sample,
instrument, beam. The rules remain valuable as an interpretation layer, not as the selected classifier.

## Model evaluation protocol

Regularized multinomial logistic regression, shrinkage LDA, shallow gradient boosting, and a hybrid of fixed
physics scores with logistic regression were evaluated. Imputation, scaling, feature selection, metadata encoding,
and hyperparameter tuning occur inside the training folds. Two protocols answer different questions:

1. **Repeated stratified validation:** five folds by five repeats. Each case receives five held-out probability
   vectors, which are averaged before one set of challenge metrics is calculated.
2. **Leave-one-specimen-out validation:** all cases of one material are held out together; inner tuning excludes
   that material. This is a harder test of specimen-independent transfer.

“Fitted development” results train and score on the same 30 cases and are reported only to expose overfitting. For
example, shallow gradient boosting fits 96.7–100% of development cases but performs poorly out of fold; those
numbers are not evidence of expected competition performance.

The challenge-style score used here is

\[
S=\tfrac12\left(F_{1,\mathrm{macro}}^{\mathrm{all\ dev}}+
F_{1,\mathrm{macro}}^{\mathrm{graphene+apoferritin}}\right),
\]

matching the official averaging structure while using development labels only.

### Principal results

| Model | Metadata | Protocol | Accuracy | Macro-F1 | Contested macro-F1 | Challenge score |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Official baseline | implicit | fitted development | 56.7 | 50.0 | 52.4 | 51.2 |
| Physics rules | no | fitted development | 56.7 | 56.0 | 25.2 | 40.6 |
| Physics rules | no | repeated stratified | 40.0 | 40.4 | 11.2 | 25.8 |
| Logistic regression | no | repeated stratified | 60.0 | 57.8 | 46.7 | 52.2 |
| Shrinkage LDA | yes | repeated stratified | **63.3** | **60.8** | 46.7 | **53.7** |
| Shrinkage LDA | yes | leave one specimen out | 46.7 | 46.8 | 20.0 | 33.4 |
| Hybrid | yes | leave one specimen out | 43.3 | 41.9 | **41.3** | **41.6** |

The best repeated-stratified confusion matrix for true rows and predicted columns ordered sample, instrument, beam
is \(\begin{bmatrix}8&0&2\\5&3&2\\0&2&8\end{bmatrix}\). Sample recall improves sharply, but five instrument
cases become sample. The no-metadata logistic model is only 1.5 challenge points below the metadata LDA, so specimen
identity adds little under random stratification. Its failure under specimen holdout is more consequential: the
physical feature distributions themselves still encode specimen and simulator differences.

| Class | Baseline precision | Baseline recall | Baseline F1 | Repeated-CV LDA precision | Repeated-CV LDA recall | Repeated-CV LDA F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sample | 0.50 | 0.10 | 0.17 | 0.62 | 0.80 | 0.70 |
| Instrument | 0.57 | 0.80 | 0.67 | 0.60 | 0.30 | 0.40 |
| Beam | 0.57 | 0.80 | 0.67 | 0.67 | 0.80 | 0.73 |

The baseline entries are fitted-development measurements from the unchanged official algorithm; the LDA entries
are aggregated out-of-fold measurements. They answer different statistical questions and are shown together only
to make the class tradeoff visible.

![Baseline and improved confusion matrices](../../figures/phase2/publication/baseline_vs_improved_confusion.png)

## Ablation and uncertainty

Using repeated-stratified no-metadata logistic regression, the full feature set scores 52.2. Removing registration,
temporal/intensity, Fourier, or detector features lowers the score to 48.3, 48.1, 44.8, and 36.4, respectively.
Detector features therefore contribute the largest observed increment, consistent with correcting the baseline's
bright-feature false positives. With 30 cases, however, these are descriptive ablations rather than precise causal
estimates.

Out-of-fold class probabilities provide a reproducible ranking of uncertainty and an abstention curve, but they
are not claimed to be calibrated probabilities. Repeated-fold averaging, the small sample, and foldwise model
selection all make conventional calibration splits unreliable. Phase 3 should evaluate grouped probability
calibration only after the feature/model choice is frozen.

![Model comparison](../../figures/phase2/publication/model_performance_comparison.png)

## Remaining failure modes

- Instrument changes without persistent detector defects are often absorbed into sample or beam classes.
- Periodic lattices can produce competing registration peaks separated by a lattice period.
- Detector-versus-specimen persistence is weakly identifiable when logged stage motion is small.
- Fixed pixel-frequency bands are not fully comparable across pixel sizes and fields of view.
- Five frames provide coarse estimates of abruptness, monotonicity, and degradation kinetics.
- Dose, specimen, acquisition settings, and simulator mechanisms are confounded in only 30 labeled cases.
- Leave-one-specimen-out folds are small and sometimes exclude feature behaviors present in the held-out material.
- Simulated image success cannot establish robustness to real detector statistics, drift, contamination, or CTF
  behavior.

## Recommendations for Phase 3

1. Freeze the current validation and leakage checks before producing any test prediction.
2. Add physically targeted instrument features: local defocus/astigmatism trajectories, scan-independent column
   gain evidence, robust flicker/current change, and registration-residual spatial modes.
3. Express Fourier bands in reciprocal ångströms where calibration and common support permit, and test sensitivity
   to band boundaries.
4. Use repeated grouped resampling and specimen-held-out calibration; report confidence intervals or bootstrap
   stability rather than a single winning split.
5. Retain the no-metadata logistic model as the conservative reference and use metadata models only when their
   grouped advantage is demonstrated.
6. Validate preprocessing and detector rules on independently acquired experimental sequences before making any
   claim about real TEM generalization.
7. Select a final model only after instrument recall improves without sacrificing the recovered sample recall;
   then fit once and generate competition predictions with a recorded configuration and checksum.
