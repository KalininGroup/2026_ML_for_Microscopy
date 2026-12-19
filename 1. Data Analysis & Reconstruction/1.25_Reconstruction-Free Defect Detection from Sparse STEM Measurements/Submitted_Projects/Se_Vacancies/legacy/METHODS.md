# Expanded-study methods

These are offline, provisional diagnostics using masked full WSe2 images. They are not actual sparse-scan acquisitions or a calibrated electron-dose experiment. No independent acquisition grouping is known.

## Shared measurement-domain periodic model

Let M indicate the saved measured coordinates and v their uint8/255 intensities. The FFT of the zero-filled, observed-mean-centered measurement map identifies six separated positive-half-plane frequency pairs in the configured annulus. This estimates reciprocal periodicity; it does not fill the actual defect image.

A Gaussian window of sigma 24 px estimates local DC intensity and complex amplitudes at those frequencies, normalized by observed-mask density. The ideal periodic background is the DC plus twice the real sum of those locally modulated harmonics. All fit inputs are measured values. The model is a spatially varying physical nuisance field, not a completed actual intensity image.

Measured deficits are background minus observed intensity. Their median absolute deviation estimates an uncalibrated residual scale. Direct readout takes a Gaussian-weighted mean of measured deficits (sigma 2 px), normalized by observed support. A mask-derived effective observation count scales the score; support below 2 is excluded. Scores are heuristics, not probabilities, p-values or a validated noise model.

## Precision-focused lattice-site gate

The refined candidate locations are local maxima of the predicted background after 0.7 px smoothing, in a 7-pixel window, with background-minus-DC contrast at least 0.04. Candidate scores of at least 1.5 are saved. Greedy nonmaximum suppression uses an 8 px radius. A 12 px border is excluded from candidates, while border annotations remain in recall denominators.

The earlier direct method instead proposes local maxima of its deficit score and uses a fixed threshold of 3. This earlier method is retained on exactly the same observations. Common-threshold-3 results for the new methods separate the candidate gate from threshold calibration.

## Reconstruction comparators

Nearest interpolation copies the nearest measured intensity and exactly preserves observed values.

The stronger iterative harmonic method reconstructs actual intensity as the periodic background plus a completed residual field. Its observed residuals are measured intensity minus predicted background. The initial field is a locally normalized weighted residual estimate. Jacobi updates average the four immediate neighbors with reflecting boundaries, reimposing observed residuals after every update. Iteration stops when the periodically checked maximum change is below 1e-5 or after 250 updates. The resulting intensity is clipped to [0,1], then exact measured intensities are restored.

Both reconstructed images use the same periodic-background deficit readout, observed-data score scaling, lattice-site gate and NMS as the refined direct detector. The harmonic method is more structured than nearest interpolation; unmeasured-pixel RMSE and PSNR test whether it actually improves reconstruction. Better image error is not assumed to imply better detection. Full reference pixels are consulted only after inference for this reconstruction-quality score.

## Calibration and evaluation roles

Frames 1-3 are development files. All methods get the same per-budget threshold search over the configured finite list. The objective is maximum micro F0.5 subject to development recall >=0.25. If no threshold meets that constraint, the highest-F0.5 option is retained with an explicit failure flag. Such a setting is not described as reliable low-budget detection.

Calibration and configuration hashes are fixed before expanded inference on source filenames 6-25. Expanded labels do not choose thresholds, gates or reconstruction parameters. Files 4-5 belong to the prior checkpoint. The 25 inspected source images have distinct SHA256 values, but uniqueness does not prove independent experimental sequences. No original parent IDs, official split or physical length calibration are invented, and no tiling is used.

## Metrics and checks

YOLO centers are mapped to array-center coordinates by multiplying by 1024 and subtracting 0.5. Supplied class-0 boxes are the evaluation target. The author archive confirms two non-background defect-related mask classes but does not name their chemical subtypes. Touching foreground regions may share one supplied box.

Matching is one-to-one within 5 px, maximizing valid match cardinality and then minimizing distance. Precision, recall, F1, precision-focused F0.5, false positives, misses and mean matched localization error are reported. Precision is undefined when there are no predictions. Matched error alone cannot describe missed targets.

Independent bipartite matching checks TP cardinalities. Source checksums, measurement hashes, frozen calibration, saved match distances and NMS separation are verified. Randomizing every unobserved input pixel must leave all four methods' candidate coordinates and scores bitwise identical. The original data files are unchanged.

Runtime includes shared preprocessing charged to each method, reconstruction where applicable, readout and NMS; it excludes disk IO, post-inference scoring and plotting. Single runs on a shared host do not establish real-time behavior or repeatability. Dense FFT, model and score arrays are used, so fully sparse computational complexity is not claimed.

## Source and implementation scope

## Additive recall study (exploratory, not promoted)

At 13/64 sampling, preserve the current direct threshold 3.5 and harmonic threshold 3.0. Estimate measured-residual scores at sigma 1.25, 1.5, 2, 2.5 and 3 px at the same predicted lattice sites. A development-only 280-rule consensus search selects candidates with scores at sigma 2, 2.5 and 3 at least 1.5, 3.6 and 3.7, respectively. Candidates must be more than 8 px from the core and each other. Rank additions by the sum of the broad scores. The search requires >=10 added TP, >=95% marginal precision and aggregate precision no lower than the current development result. A preceding single-scale search failed. These successive searches increase development overfitting risk.

Freeze recall_config.json and recall_calibration.json before scoring previous diagnostic files 6-25 and new files 26-35. A fresh reproduction regenerates calibration locally; the old core threshold is explicitly retained if the earlier calibration file is absent. Fresh files are not assumed to represent new acquisitions. Every current prediction is retained, but this guarantees neither precision nor per-image improvement. Diagnostics show recall gains of 2.68 and 2.48 percentage points with precision losses of 1.68 and 1.27 points, respectively. Retain the previous detector as default. No retuning on these diagnostics is performed.

verify_recall.py independently checks 105 source files, 99 metric rows, observation hashes, matching cardinality, NMS and exact core preservation. Randomizing unmeasured values leaves multiscale features and both baseline candidates bitwise identical. Recall model runtime totals are not comparable across roles because old comparator caches are reused for previous diagnostics and recomputed for fresh files. No speedup claim is made. The study currently covers only this one sampling budget.

All detector and evaluation scripts are original project code using standard numerical libraries. Reference repositories were inspected as evidence, not imported or executed by the detector. No pretrained weights, course-project source or planted mask-fed branch is reused. See SOURCES.md for citations and source-specific data notices.

The formatted reports use Times New Roman, 12 pt. GitHub Markdown has platform-controlled rendering; PDF and styled HTML provide the requested report typography.
