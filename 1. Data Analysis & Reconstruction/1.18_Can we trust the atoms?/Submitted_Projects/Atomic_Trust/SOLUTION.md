# Our solution to challenge 1.18: "Can we trust the atoms?"

This document explains the problem, the design of our solution, the reasons behind each choice,
and the results of the final run on the official data (Kaggle, GPU). Section 6 gives the results
and their interpretation, section 7 what the first run taught us, and section 8 the main
conclusions. The summary files are in eports/final/\ and the figures in
eports/final/figures/\.

## 1. The problem

Scanning transmission electron microscopy images show atomic columns as bright spots. Analysis
pipelines locate these columns, and many pipelines first "enhance" the image with a denoiser.
The challenge asks two questions:

1. Does enhancement improve the **measurement** of column positions, or does it only make the
   image look better?
2. Can a system tell, image by image and column by column, **when its own output should not be
   trusted**?

The official rules fix the terms of the comparison:

* A predicted column matches a reference column one to one within 2 pixels.
* An image is a reliability failure when its F1 score is below 0.8.
* Each image receives an `image_confidence`. The official scorer ranks images by this value,
  keeps the top 25, 50, 75 and 100 percent, and reports the reliable yield: accepted images with
  F1 >= 0.8 divided by all images.
* The same fixed detector must be used before and after enhancement. Learned detectors form a
  separate track.
* Every choice is tuned on development scenes and frozen before evaluation scenes are opened.
  Uncertainty is estimated by resampling scenes, not images.

There is no leaderboard. A jury judges the deliverables, so the quality of the evidence and the
honesty of the protocol matter as much as the scores.

### Data

| Dataset | Content | Role |
|---|---|---|
| ParticleLocSeg ladder (Zenodo 10887716) | 6000 simulated images: 500 base scenes, 12 noise levels each | development and main evaluation |
| ParticleLocSeg experimental set | 10 experimental images with reference columns | transfer test |
| Wei et al. benchmark (MDF) | 94 experimental images in 64 label groups, 25 material and orientation combinations | transfer test |

All downloads are verified by checksum (MD5 for Zenodo, SHA-256 for the Wei file).

## 2. Protocol: how leakage is prevented

The starter assigns each scene to `validation` or `test` with a hash of its group identifier. We
keep the starter's test scenes untouched as our evaluation set and split the starter's
validation scenes again, by scene, with a second hash:

| Subsplit | Scenes (run 1) | Scenes (final run) | Used for |
|---|---|---|---|
| dev-train | 44 | 30 | training the networks only |
| dev-calib | 52 | 66 | tuning, choosing the main method, fitting confidence models, certifying the acceptance threshold |
| eval | 404 (4848 images) | 404 (4848 images) | final evaluation only |

All noise levels of one scene always stay in the same subsplit, so no scene is seen during
development and again during evaluation. The experimental and Wei images are never used for
training or tuning. The change of split between the two runs is explained in section 7.

At the end of development the pipeline writes `results/freeze.json`. It contains the static
configuration, the tuned thresholds, the chosen main method, the SHA-256 of every model file, a
fingerprint of all of these, and the time. Every evaluation stage first checks the freeze and
stops if anything changed. Development and evaluation tables are cached in separate files, so an
evaluation table can never be used for a development decision.

## 3. Part one: does enhancement help the measurement?

### Fair comparison

Nine enhancers are compared: raw (no enhancement), Gaussian filter, median filter, total
variation, wavelet shrinkage, non-local means, BM3D, a Noise2Void U-Net (self-supervised) and a
supervised U-Net trained against the clean images of dev-train scenes. The **same unchanged
detector** (the starter's detector, called v1) runs after each of them. Because the detector
re-normalises its input, a difference in score comes from the enhancer and not from a change in
detector settings.

A fixed threshold can favour one enhancer by chance, because enhancement changes the contrast of
the peaks. We therefore add a **threshold-free comparison**: for every enhancer, the full
precision-recall curve of the detector's candidates and its average precision. An enhancer that
only shifts the operating point does not gain average precision.

We also add a **spacing-adaptive detector (v2)** that scales its windows with the estimated
lattice spacing. Its thresholds are tuned on dev-calib raw images only, so that no enhancer
receives a detector tuned in its favour.

### Where the errors come from

For every reference column of an evaluation scene we record what happened on the raw image and on
the enhanced image, and assign one label:

| Label | Meaning |
|---|---|
| detector limit | missed on the cleanest image of the scene: the detector, not the noise, is at fault |
| lost to noise | found on the cleanest image, missed on both noisy raw and enhanced images |
| rescued | missed on raw, found after enhancement |
| destroyed | found on raw, missed after enhancement |
| improved or shifted | found in both, position error better or worse by more than a margin |
| invented | false positive created by the enhancer |

### Bias, spread and the physical limit

For 12 evaluation scenes at three noise levels, the raw image is re-noised 20 times at the
measured noise level. Each column is measured repeatedly with and without enhancement, which
separates systematic error (bias) from random error (spread). The spread is compared with the
Cramer-Rao bound computed from a fitted Gaussian column model and the image noise. The bound
holds for unbiased estimators that use only the image; an estimator with a learned prior can go
slightly below it at the price of some bias.

### Learned detector track

As required, learned detectors are kept separate: an ensemble of three heatmap U-Nets trained on
dev-train scenes, and the published ParticleLocSeg localisation network used unchanged as a
declared external model (weights verified by MD5).

## 4. Part two: when can the output be trusted?

### Image confidence

`image_confidence` is a calibrated estimate of the probability that the image meets the official
criterion, F1 >= 0.8. The features need no reference coordinates: agreement between the
detections on the raw and on the enhanced image, stability under a flip and under a small
re-noising, consensus between several enhancers, ratio between the detected count and the count
expected from the lattice spacing, regularity of nearest-neighbour distances, crowding,
signal-to-noise ratio and estimated noise.

When dev-calib has at least 20 failures and 20 successes, the model is a logistic regression
followed by isotonic calibration fitted on out-of-fold scores, with folds grouped by scene.
Otherwise, a ridge regression of logit(F1) is turned into a probability with its out-of-fold
residuals. Both refer to the official criterion F1 >= 0.8.

### One-sided domain guard

An image whose noise is above the 99th percentile of development, or whose spacing or contrast is
below the 1st percentile, gets its confidence capped at 0.5 and is flagged. An image that is
easier than development is reported but not penalised.

### Certified acceptance threshold

We certify a threshold with **Learn-then-Test** on scene-level losses, using a betting p-value
(Waudby-Smith and Ramdas). The statement is: with probability at least 95 percent, the failure
rate among accepted images is at most the target. Section 7 explains how this rule was changed
after the first run.

### Column confidence

For each detected column we give the probability that it is a true column (gradient-boosted
trees with isotonic calibration) and a 90 percent bound on its position error (quantile
regression with split-conformal correction). We also list missing-column candidates.

### How trust is evaluated

Besides the official reliable yield, we report AURC and excess AURC, AUGRC (Traub et al.,
NeurIPS 2024), the AUROC of failure detection, reliability diagrams and the Brier score. Every
headline number carries a 95 percent interval from a scene bootstrap.

## 5. Transfer

After the freeze, the whole system is applied unchanged to the experimental set and to Wei, with
a tolerance sweep, an estimate of the annotation floor and, for Wei, results per material, errors
in nanometres image by image and the 0.5 angstrom criterion of the original benchmark.

## 6. Results of the final run

Final run on Kaggle (Tesla T4, about 6.6 hours), with every fix of section 7: 6000 ladder images,
the 10 experimental images and the 94 Wei images, everything frozen on dev-calib before
evaluation. All summary files are in `reports/final/` and the figures in `reports/final/figures/`.
Intervals are 95 percent scene-bootstrap intervals (label groups for Wei); F1 is pooled over all
columns. The first run (section 7) gave the same conclusions; its files are in `reports/run1/`.

### 6.1 Reproduction of the starter

Using the starter's own code, every published number is recovered to the fourth decimal:

| Set | Raw F1 / error (px) | Gaussian F1 / error (px) |
|---|---|---|
| Ladder-30 test (252 images) | 0.8429 / 0.7285 | 0.9692 / 0.4541 |
| Ladder-30 validation (108 images) | 0.8075 / 0.7532 | 0.9797 / 0.4727 |
| Experimental (10 images) | 0.9436 / 0.4103 | 0.9274 / 0.2609 |

### 6.2 Same fixed detector before and after enhancement (ladder, 4848 evaluation images)

The main track was chosen on dev-calib before evaluation: supervised U-Net + detector v1
(dev-calib F1 0.971).

| Enhancer | F1 [95 % interval] | Mean error (px) | Failure rate (F1 < 0.8) | Average precision (threshold-free) |
|---|---|---|---|---|
| raw | 0.829 [0.819, 0.838] | 0.738 | 27.4 % | 0.853 |
| supervised U-Net | **0.975** [0.970, 0.979] | **0.329** | 1.7 % | **0.920** |
| Noise2Void U-Net | 0.970 [0.966, 0.974] | 0.351 | 1.9 % | 0.917 |
| Gaussian | 0.959 [0.955, 0.963] | 0.467 | 2.7 % | 0.904 |
| BM3D | 0.942 [0.938, 0.946] | 0.664 | 5.2 % | 0.885 |
| median | 0.927 [0.922, 0.931] | 0.601 | 11.8 % | 0.899 |
| total variation | 0.918 [0.913, 0.923] | 0.676 | 9.3 % | 0.871 |
| non-local means | 0.916 [0.912, 0.920] | 0.714 | 12.6 % | 0.864 |
| wavelet | 0.906 [0.901, 0.912] | 0.694 | 11.9 % | 0.846 |

**Interpretation.** On simulated images every enhancer raises F1 for the fixed detector, and no
interval overlaps with raw. The threshold-free average precision ranks the methods the same way,
so the gains are not an artefact of the detector's fixed threshold. The learned denoisers are
clearly best, both in F1 and in position error (0.33 px against 0.74 px). Figure
`fig1_enhancement.png` shows that the gap opens with noise: all methods are equal at the highest
signal, and raw falls below F1 = 0.8 from noise level 8.

### 6.3 Where the gain comes from (error attribution, detector v1)

Percent of reference columns of the evaluation scenes:

| Enhancer | rescued | destroyed | improved position | invented | raw false positives removed |
|---|---|---|---|---|---|
| supervised U-Net | 5.3 | 2.3 | 35.2 | 0.1 | 27.7 |
| Noise2Void U-Net | 5.0 | 2.7 | 34.4 | 0.2 | 27.5 |
| Gaussian | 4.3 | 3.0 | 24.0 | 0.2 | 26.7 |
| BM3D | 2.2 | 2.3 | 4.5 | 0.2 | 25.5 |
| non-local means | 1.1 | 2.8 | 1.5 | 0.3 | 22.8 |
| total variation | 2.1 | 3.8 | 4.5 | 0.4 | 22.5 |
| median | 4.8 | 4.2 | 19.0 | 4.9 | 26.5 |
| wavelet | 2.3 | 6.9 | 5.8 | 2.3 | 26.4 |

On raw images the detector makes false detections amounting to 30.7 percent of the reference
columns. **For the classical denoisers (BM3D, non-local means, total variation, wavelet), the F1
gain comes almost entirely from removing these false detections: they destroy as many true
columns as they rescue, or more, and barely improve positions.** Only the learned denoisers and
the Gaussian filter rescue more columns than they destroy and improve a large share of positions.
The median and wavelet filters invent columns (4.9 and 2.3 percent). What enhancement mostly
helps is the precision of a weak detector; only some enhancers help the measurement itself.

### 6.4 Precision of positions against the Cramer-Rao bound

Median over columns detected in at least half of 20 re-noisings of 12 evaluation scenes:

| Noise level | Method | Bias (px) | Spread (px) | Cramer-Rao bound (px) | Spread / bound |
|---|---|---|---|---|---|
| 3 | raw | 0.120 | 0.497 | 0.146 | 3.40 |
| 3 | BM3D | 0.113 | 0.467 | 0.145 | 3.22 |
| 3 | Gaussian | 0.081 | 0.232 | 0.144 | 1.60 |
| 3 | supervised U-Net | 0.106 | 0.150 | 0.145 | 1.04 |
| 6 | raw | 0.165 | 0.742 | 0.249 | 2.98 |
| 6 | supervised U-Net | 0.112 | 0.243 | 0.244 | 1.00 |
| 9 | raw | 0.207 | 0.970 | 0.404 | 2.40 |
| 9 | BM3D | 0.194 | 0.919 | 0.401 | 2.29 |
| 9 | supervised U-Net | 0.129 | 0.385 | 0.391 | 0.98 |

**Interpretation.** On raw images the starter's detector has a spread 2.4 to 3.4 times the
physical limit of the data. The supervised U-Net brings it to the limit (ratio 0.98 to 1.04);
BM3D barely moves it. The gain of the best enhancer is therefore mostly that it compensates a
sub-optimal position estimator: it does not create information. A ratio slightly below 1 is
possible because the U-Net is a biased estimator with a learned prior; its bias, about 0.1 px,
is reported with it. The re-noising model reproduces the real F1 of each level within a few
points (`bias_variance_fidelity.csv`), which supports using it for this analysis.

### 6.5 Measure on raw with a learned detector

| Track | F1 [95 % interval] | Mean error (px) |
|---|---|---|
| ParticleLocSeg network on raw | **0.993** [0.991, 0.994] | **0.279** |
| heatmap U-Net ensemble on raw | 0.991 [0.988, 0.993] | 0.374 |
| best fixed-detector track (supervised U-Net + v1) | 0.975 [0.970, 0.979] | 0.329 |

For both learned detectors, **raw input is the best input**: every enhancer placed before them
lowers F1 slightly. Enhancing the image is useful for a weak fixed detector, not for a strong
learned one. The ParticleLocSeg network was published by the authors of the dataset, so this
result belongs to the separate learned track.

### 6.6 Knowing when it fails (ladder, evaluation scenes)

| Track | Failure rate | AUROC, our confidence | AUROC, starter prominence | AUGRC, ours (oracle) | AUGRC, starter |
|---|---|---|---|---|---|
| raw + v1 | 27.4 % | **0.993** | 0.611 | 0.0389 (0.0375) | 0.1148 |
| Gaussian + v1 | 2.7 % | 0.934 | 0.305 | 0.0021 (0.0004) | 0.0185 |
| supervised U-Net + v1 (main track) | 1.7 % | 0.914 | 0.398 | 0.0015 (0.0001) | 0.0103 |
| ParticleLocSeg on raw | 0.6 % | 0.998 | 0.992 | 0.00003 (0.00002) | 0.00006 |

For the fixed detector, the starter's prominence score ranks failures at chance level or worse
(AUROC 0.17 to 0.61 across enhancers); our confidence reaches 0.91 to 0.99. On raw images, where
failures are frequent, its AUGRC is within 4 percent of the oracle (figure `fig2_trust.png`,
panel a).

**Calibration.** The probability P(F1 >= 0.8) has an expected calibration error of 0.007 for
detector v1 over 43 632 image and method pairs (4093 failures), 0.003 for the heatmap ensemble
and 0.001 for ParticleLocSeg. The column-level 90 percent error bound covers 89.9 percent of true
columns for v1 (90.1, 90.6 and 89.9 percent for v2, heatmap and ParticleLocSeg), and the column
probability has an expected calibration error of 0.001.

**Official selective points:**

| Coverage | Main track: accepted failure rate | Main track: reliable yield | raw + v1: reliable yield |
|---|---|---|---|
| 25 % | 0.0 % | 0.250 | 0.250 |
| 50 % | 0.08 % | 0.500 | 0.499 |
| 75 % | 0.17 % | 0.749 | 0.717 |
| 100 % | 1.73 % | 0.983 | 0.726 |

**Certified acceptance rule.** On the 66 dev-calib scenes, Learn-then-Test certified the 10
percent target (p = 0.005 at the selected threshold) and not the 5 percent target (p = 0.10 to
0.12), as expected from the number of scenes. The frozen rule accepts images with confidence at
least 0.50. On the 404 evaluation scenes it accepts **98.7 percent** of images with an accepted
failure rate of **1.2 percent**, well within the certified 10 percent, for a reliable yield of
0.975. The guarantee is conservative because it holds without any assumption on how failures
are distributed across scenes.

**Domain guard.** On evaluation scenes, which come from the same simulator, the unguarded
probability ranks failures slightly better than the guarded confidence (AUROC 0.914 against
0.906 on the main track): the guard costs little in domain. On Wei it helps (section 6.8).

### 6.7 Transfer to the experimental images (10 images, frozen system)

| Track | F1 [95 % interval] | Mean error (px) | F1 at 0.5 px tolerance |
|---|---|---|---|
| raw + v1 | 0.944 [0.932, 0.954] | 0.410 | 0.647 |
| supervised U-Net + v1 (main track) | 0.949 [0.934, 0.960] | **0.247** | 0.874 |
| Noise2Void U-Net + v1 | 0.948 [0.936, 0.958] | 0.228 | |
| Gaussian + v1 | 0.939 [0.927, 0.948] | 0.263 | 0.833 |
| BM3D + v1 | 0.943 [0.931, 0.953] | 0.400 | |
| ParticleLocSeg on raw | 0.963 | 0.170 | 0.916 |
| heatmap ensemble on raw | 0.964 [0.947, 0.977] | 0.299 | 0.875 |

**Interpretation.** On real images, detection (F1 at 2 px) gains nothing from enhancement: every
interval overlaps raw. Localisation does gain: the learned denoisers and the Gaussian filter
reduce the mean error from 0.41 px to 0.23 to 0.26 px, and the effect is clearest at a strict
tolerance (F1 0.87 against 0.65 at 0.5 px). The median distance between a reference column and a
Gaussian fitted at that reference is 0.147 px, so errors below about 0.15 px cannot be resolved
by these references. With ten images from few acquisitions, these intervals describe this set
only. No image fails (F1 < 0.8) on this set, so the confidence cannot be evaluated on it.

### 6.8 Transfer to the Wei benchmark (94 images, 64 label groups, frozen system)

| Track | F1 [95 % interval] | Mean error (px) | Failure rate | F1 at 0.5 angstrom |
|---|---|---|---|---|
| raw + v1 | 0.286 [0.221, 0.379] | 0.993 | 79.8 % | 0.408 |
| supervised U-Net + v1 (main track) | 0.533 [0.439, 0.644] | 0.709 | 62.8 % | 0.657 |
| Gaussian + v1 | 0.591 [0.505, 0.686] | 0.762 | 55.3 % | 0.700 |
| BM3D + v1 | **0.689** [0.628, 0.752] | 0.786 | 51.1 % | |
| BM3D + v2 (spacing-adaptive) | 0.718 [0.664, 0.774] | 0.653 | 61.7 % | |
| ParticleLocSeg on raw | 0.675 [0.596, 0.754] | **0.580** | 60.6 % | **0.761** |
| heatmap ensemble on raw | 0.653 [0.560, 0.739] | 0.592 | 62.8 % | 0.704 |

**Interpretation.** Wei is far from the development data: real images of 25 materials and
orientations, with sizes and spacings outside the ladder. Every system degrades strongly, and
the ranking changes:

* The supervised U-Net, best on simulated data, is only third with the fixed detector on Wei.
  BM3D, which makes no assumption learned from the simulator, transfers best (0.689). A method
  selected on simulated scenes is not automatically the best on real images, which is why the
  transfer is reported separately and nothing is retuned on it.
* The spacing-adaptive detector v2 helps on Wei (0.718 with BM3D) where spacings vary, while it
  does not help on the experimental set.
* Results vary widely by material (`reports/final/wei/per_material.csv`): with the main track,
  from F1 0.94 on BN and 0.91 on InGaN down to 0.11 on Al2O3 and 0.13 on 4H-SiC; SrTiO3, with 37
  images, reaches 0.67.

**Does the confidence still know when it fails?** Yes, as a ranking, but not as a calibrated
probability:

* Failure-detection AUROC on Wei is 0.98 for the main track (0.95 for raw + v1, 0.90 for
  ParticleLocSeg).
* On the main track, keeping the 25 percent most confident images gives an accepted failure rate
  of 4.2 percent, against 62.8 percent over all images.
* The domain guard flags 22 percent of Wei images as harder than any development image, and here
  it improves the ranking (AUROC 0.983 against 0.968 without it).
* The probabilities are optimistic on Wei for some tracks: for raw + v1 the mean announced
  probability is 0.41 while only 20 percent of images succeed. The certified threshold must not
  be used on such images: the guarantee only covers scenes like dev-calib scenes, and the
  accepted failure rate at the frozen threshold is 17 percent on Wei for the main track.

The honest summary for a user is: on new kinds of images, use the confidence to sort and to flag
images for inspection, not as a calibrated probability, and recalibrate on a few labelled images
of the new domain before relying on the acceptance rule.

## 7. What the first run taught us, and what changed

The first complete run (files in `reports/run1/`) gave the same picture on the ladder and the
experimental images, within the bootstrap intervals. It exposed three problems, all fixed before
the final run:

1. **The acceptance rule could not certify anything.** A distribution-free guarantee at the scene
   level needs at least about log(1/delta)/alpha scenes even when no scene fails: about 60
   scenes for a 5 percent target at 95 percent confidence, and more in practice. With 52 scenes
   and a Bonferroni correction over 15 thresholds this was out of reach, and the threshold 1.0
   (where the confidence saturates) accepted too few images to carry any evidence. Changes,
   decided from this arithmetic and from a simulation on resampled first-run data, not from the
   final evaluation:
   * fixed-sequence testing from the strictest to the loosest threshold, which is valid because
     the thresholds are ordered, without the Bonferroni division; the degenerate threshold 1.0
     is removed;
   * two pre-registered targets, 5 percent then 10 percent, with the error budget split between
     them; the frozen rule is the smallest target that can be certified;
   * 70 percent of development scenes for calibration (66 scenes) and 30 percent for training
     the networks (30 scenes). The networks lost nothing measurable (supervised U-Net F1 0.976
     with 44 training scenes, 0.975 with 30).
2. **The Wei transfer ran out of GPU memory.** Batches held 32 images whatever their size; Wei
   images are up to about ten times larger than ladder images. Batches now hold a fixed number
   of pixels.
3. **Long runs are now resumable.** A failing secondary analysis is recorded in
   `results/errors.json` instead of stopping the run, and the notebook archives its state so
   that a later run can resume without recomputing BM3D. The final run recorded no error.

## 8. Main conclusions

1. **Enhancement helps a weak fixed detector, mostly by removing its false detections.** On
   simulated data every enhancer raises F1 (raw 0.83, enhancers 0.91 to
   0.98), but classical denoisers
   destroy as many true columns as they rescue. Only learned denoisers and the Gaussian filter
   improve the measurement, and the supervised U-Net brings the position spread to the
   Cramer-Rao limit of the raw data instead of three times above it.
2. **A good estimator on raw data makes enhancement unnecessary.** Learned detectors on raw
   images reach F1 0.99 and are not improved by any enhancer placed before them.
3. **On real images the picture is mixed.** On the experimental set enhancement does not change
   detection but improves localisation; on Wei the method best on simulated data is not the best,
   and every method degrades strongly.
4. **The system knows when it fails.** The calibrated confidence ranks failures far better than
   the starter's score (AUROC 0.91 to 0.99 against 0.17 to 0.61), is calibrated within about 1.5 percent
   on in-domain data, and comes with a certified acceptance rule that keeps 98.7 percent of
   images with 1.2 percent failures. Out of domain it still ranks failures well but is no longer
   calibrated, which the domain guard partly flags.

## 9. Limits

* Scores measure agreement with reference coordinates, which carry their own annotation error;
  they are not physical atomic positions.
* The ladder is procedural and not calibrated in electron dose.
* Ten experimental images do not establish robustness, and Wei images share labels within
  groups, so 94 images are not 94 independent acquisitions.
* The certified threshold is valid for scenes like dev-calib scenes, not for new microscopes or
  materials.
* BM3D is licensed for non-commercial use; this work is research only.

## 10. How to reproduce

Open the notebook with the Kaggle badge in the README, enable Internet and a GPU, and run all
cells (about 6 hours on a Tesla T4, mostly BM3D on 4 CPU cores). Locally:
`pip install -e "starter[synthetic,wei]" -e ".[dev]"`, then `python -m trust118.run_all --stage all`.
The option `--max-scenes 3` gives a quick run in separate folders.
On Modal (GPU and 32 CPU cores, about 3 hours), `modal run --detach scripts/modal_run.py::main` runs the
same commit and `modal run scripts/modal_run.py::download` fetches the results.

**Reproducibility evidence** (`reports/reproducibility/`). The development stage was rerun independently
on Modal (NVIDIA L4) and compared with this Kaggle run (Tesla T4): the same main track, the same certified
acceptance rule, and identical F1 and error for all 14 tracks that do not use a network trained in the run;
the learned tracks differ by at most 0.0012 F1. A 3-scene run repeated from scratch on two machines gives
the same F1 for all 21 such tracks on the ladder, experimental and Wei sets, and at most 0.005 F1 difference
for the learned ones, whose GPU training is not bit-exact. The starter's published numbers are matched on
both platforms.
