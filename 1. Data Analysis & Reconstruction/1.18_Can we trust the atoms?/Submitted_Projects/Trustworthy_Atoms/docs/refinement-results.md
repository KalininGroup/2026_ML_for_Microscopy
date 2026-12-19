# Raw-seeded refinement on ParticleLocSeg

Download and prepare the experimental images using the data guide, then run:

```bash
python -m atoms_challenge.cli demo
python -m atoms_challenge.cli baseline --data data/prepared/experimental --out outputs/experimental
python -m atoms_challenge.stability --validation-data data/prepared/demo --test-data data/prepared/experimental --out outputs/stability-experimental
```

The refinement starts from the official raw detector. It replaces a raw
coordinate with the coordinate from Gaussian sigma 1 px when the two detections
match one-to-one within 1 px and refinement does not crowd another seed. The
coordinate count is preserved. The final score uses the official 2 px matching
radius. The method uses no external training data or models.

| Method | Detections matched / extra / missed | F1 | Mean matched error (px) |
|---|---:|---:|---:|
| Raw | 677 / 56 / 25 | 0.9436 | 0.4103 |
| Gaussian | 651 / 51 / 51 | 0.9274 | 0.2609 |
| Raw-seeded refinement | 677 / 56 / 25 | 0.9436 | 0.2808 |
| Gaussian tuned on the procedural demo | 437 / 36 / 265 | 0.7438 | 0.2137 |

These are exploratory results on the ten released experimental images. Detector
settings for the exploratory tuned Gaussian were selected on two procedural
demo scenes, which are a software fixture and are separate from the experimental
images. The tuned model's low localization error accompanies poor recall.
An independent experimental cohort is needed to confirm the refinement gain.

The confidence score summarizes how many raw detections have nearby Gaussian
counterparts and how far the counterparts moved. It measures agreement and has
not been calibrated as a probability. All ten refined images exceed the
official image-failure threshold of F1 0.8. Therefore the experimental run
cannot show whether confidence identifies failures at that threshold.
The report includes the coverage curves, and the worst-image figure marks
missed and extra detections relative to the approximate reference.

## Frozen readout audit

Run both checks with the same version of the readout:

```bash
python -m atoms_challenge.audit --data data/prepared/experimental --out outputs/audit-experimental
python -m atoms_challenge.audit --data data/prepared/experimental --out outputs/audit-stress --stress
```

On the ten original images, raw and refined coordinates match exactly the
same 677 reference columns at the 2 px tolerance. None enters or leaves the
matching set and 25 are missed by both. On those shared columns, mean error
drops from 0.4103 to 0.2808 px. The mean coordinate movement is 0.2445 px.
See the [per-image table](../results/experimental-paired-columns.csv).

The stress audit applies eight deterministic perturbations per original
image, in addition to the original view. It uses additive Gaussian noise,
row-wise offsets and blur, without moving the reference grid. The 90 views
represent ten source images and do not represent 90 independent acquisitions
or a calibrated STEM noise model. The refinement rule stays fixed.

At F1 < 0.8, 59 of 90 stress views fail. At 80% coverage the agreement score
and the raw detector's local prominence score both accept 41 failures out of
72 views (56.9%). Uniform random selection is expected to accept 47.2
failures (65.6%). At 50% coverage both scores accept 14 failures out of 45
views (31.1%). These results show value over random selection in this stress
test, without an observed advantage over prominence. The random row is an
exact expectation, not a draw. See the [coverage table](../results/stress-risk-coverage.csv).

## Scene-held-out adaptive audit

```bash
python -m atoms_challenge.audit --data data/prepared/experimental --out outputs/audit-stress-crossfit --stress --crossfit
python -m atoms_challenge.audit --data data/prepared/experimental --out outputs/audit-original-crossfit --crossfit
```

The adaptive audit uses two ridge predictions of the achieved F1, one for the
raw-seeded refinement and one for the official Gaussian detector. Inputs are
raw–Gaussian agreement, peak prominence, relative roughness, directional
gradient imbalance and nearest-neighbor spacing variability. Standardization
and regression for each held-out source scene use only the other source
scenes, including when the held-out scene has multiple perturbed views. The
method selects the higher predicted F1. That value also ranks the selected
frames for review. It is a score for ordering frames, without probability
calibration. The audit emits adaptive coordinates and per-frame scores.

| Evaluation | Raw-seeded refinement F1 | Gaussian F1 | Adaptive F1 |
|---|---:|---:|---:|
| 90 stress views | 0.6024 | 0.7240 | 0.7272 |
| 10 original images | 0.9436 | 0.9274 | 0.9427 |

For the adaptive detector, at 50% stress coverage, the learned ranking admits
0 failures among 45 accepted views, raw prominence admits 6, and uniform random selection is
expected to admit 21. At 80% coverage the corresponding counts are 24, 25 and
33.6 among 72 accepted views. Applying only the learned ranking to the previous
fixed refinement still admits 41 failures at 80% coverage, the same as its
other rankings. The improvement comes primarily from changing the detector on
stress views, and the gain over using Gaussian everywhere is small.

These are exploratory, scene-held-out results within one collection. The
original-image F1 favors the frozen raw-seeded method. The stress views are
correlated and generated artificially. This experiment does not establish
transfer to a new instrument, material, or physical dose series.

[Stress detection](../results/adaptive-stress-detection.csv) ·
[Stress risk and coverage](../results/adaptive-stress-risk-coverage.csv) ·
[Original-image detection](../results/adaptive-original-detection.csv)

## Frozen model transfer to new procedural scenes

```bash
python -m atoms_challenge.audit --data data/prepared/experimental --out outputs/audit-crossfit --stress --crossfit
python -m atoms_challenge.transfer_fixture --out data/prepared/procedural-transfer
python -m atoms_challenge.audit --data data/prepared/procedural-transfer --out outputs/transfer-benchmark --training-rows outputs/audit-crossfit/frames.csv
python -m atoms_challenge.cli evaluate --data data/prepared/procedural-transfer --predictions outputs/transfer-benchmark/adaptive_predictions.csv --out outputs/transfer-rescored
```

The deployment-style check fits one model on the 90 ParticleLocSeg development
views. It saves the feature standardization, model parameters and target order
to JSON. The new evaluation data contain 24 independently generated square,
triangular and dislocated interface lattices, with five conditions per scene.
Conditions include shot noise, row and column offsets, and defocus with noise.
The evaluation labels are used only for scoring. The grouped guard rejects
overlap with the training scene IDs. The simulator operates in image space,
so this experiment does not validate transfer to another microscope.

The adaptive method reaches **F1 0.5822**, compared with **0.5574** for Gaussian
and **0.5248** for raw-seeded refinement. It finds **261** more true columns
than Gaussian, with **71** more false detections. Mean matched error is
**0.4743 px**, versus **0.4719 px** for Gaussian. The official scorer reproduced
these results from the exported coordinates. At 80% coverage, predicted quality
and agreement each retain 72 failing views, prominence retains 73, and random
selection is expected to retain 76.8. The aggregate detection improvement did
not produce a better ranking than agreement at this coverage.

[Detection](../results/transfer-detection.csv) ·
[Conditions](../results/transfer-by-condition.csv) ·
[Risk and coverage](../results/transfer-risk-coverage.csv) ·
[Trained parameters](../results/transfer-quality-model.json)

## Model audit

The saved model can be evaluated on an unlabeled two-dimensional image:

```python
from atoms_challenge.audit import infer_quality, load_quality_model

model = load_quality_model("results/transfer-quality-model.json")
xy, method, quality_score = infer_quality(image, model)
```

The loader rejects incompatible feature or target order, malformed or
non-finite parameters, and non-positive scaling factors. Inference rejects
empty or non-finite images, preserves finite arithmetic for extreme image
intensities, and returns zero confidence when neither detector finds a column.
Zero confidence is a review signal; empty scenes may be legitimate. The score
is a ranking estimate, without a probability-of-success interpretation.

Regression checks cover grouped label exclusion, train/evaluation group
overlap, exact recovery of exported predictions after loading a model,
scoring coverage, malformed model parameters, and invalid or constant input.
The checked procedure also reproduced the published experimental baselines
and the 120-view transfer tables. The audit also fingerprints original pixels and image shape before adding
stress perturbations. It rejects exact copies assigned to different groups
during cross-fitting or shared across training and evaluation. Historical
training CSVs without fingerprints are checked by group ID only. Pixel hashes
cannot identify a related crop, rescaled image, or separate acquisition of
the same physical region.

Detector selection compares unconstrained ridge predictions before bounding
the reported confidence. This avoids artificial ties when both predictions
fall outside the F1 range. On the stress audit this corrected one decision and
changed pooled F1 from 0.7275 to 0.7272. The original-image and procedural transfer
tables reproduced, as did the stress risk–coverage table.

The CPU detector now evaluates connected peaks inside their bounding boxes
and checks neighboring spatial buckets during nonmaximum suppression. In a
local comparison, all exported arrays and scores matched exactly for 60
seeded images. On one 768 × 768 noise image with 7,377 peaks, detector time
fell from 10.56 s to 0.25 s. This measures peak detection alone. Coordinate
matching still uses a dense assignment matrix for crowded frames.

## Reused fields of view and line-offset correction

```bash
python -m atoms_challenge.overlap --reference data/prepared/experimental --candidate data/prepared/procedural-transfer --out outputs/overlap-screen.csv
python -m atoms_challenge.transfer_fixture --seed 2071218 --out data/prepared/procedural-stripe-holdout
python -m atoms_challenge.stripe_audit --data data/prepared/procedural-stripe-holdout --model results/transfer-quality-model.json --out outputs/stripe-holdout
python -m atoms_challenge.cli evaluate --data data/prepared/procedural-stripe-holdout --predictions outputs/stripe-holdout/predictions.csv --out outputs/stripe-rescored
```

The overlap screen compares normalized pixel patterns under translation.
It flags a smaller crop inside a larger view or a shifted repeat capture
of the same size, and discounts competing peaks on periodic textures. It
creates review candidates rather than merging data automatically. Tests
cover gain, offset, small read noise, translation and periodic ambiguity.
No candidates were flagged in the 1,200 ParticleLocSeg-to-procedural
pairs. The search assumes a common pixel scale and orientation, and cannot
rule out related views with rotations, scale changes, or strong distortion.

At 80% coverage on the previous procedural test, the original detector had
only 24 successful views. The observed 72 failures among 96 accepted views
therefore equaled the best possible result for that detector, even with access
to the labels. Improving the detector was necessary to lower this floor.

The new gate subtracts rapidly varying additive row or column offsets only
when one direction dominates. Its settings were selected on the previous
procedural fixture. The frozen model and fixed gate were then checked on
24 new procedural scenes with five conditions each. Pooled F1 increased
from **0.5690** to **0.6164**, and mean matched localization error fell from
**0.4667** to **0.3554 px**. At 80% coverage, accepted failures dropped
from **74 to 56 of 96**. Both rankings reach the best possible count for
their respective detections on this fixture. On the ten original
ParticleLocSeg views the gate never fired and the frozen model's F1 remained
0.9368. The gate addresses synthetic line offsets. Performance on a
different instrument remains unverified.

[Detection by condition](../results/stripe-holdout-detection.csv) ·
[Risk and attainable coverage](../results/stripe-holdout-risk_coverage.csv) ·
[Overlap screen](../results/overlap-screen.csv)

### Official ParticleLocSeg noise ladder

The full 1,052,906,581-byte archive was assembled from HTTP byte ranges and
verified against the starter's pinned MD5 `5ead6d36c9a12de27d9cc72bd96057a6`.
The official importer prepared all 6,000 views. The comparison uses all
4,848 test views from 404 scene groups under the starter's deterministic
split. The 1,152 validation views were not used to fit either method.

```bash
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source simulated_SSIM_test_set.pkl --out data/prepared/ladder-full
python -m atoms_challenge.stripe_audit --data data/prepared/ladder-full --model results/transfer-quality-model.json --out outputs/stripe-official-ladder
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-full --predictions outputs/stripe-official-ladder/predictions.csv --out outputs/stripe-ladder-rescored
```

The frozen adaptive method reached **F1 0.9519** and the stripe-aware method
reached **0.9510**. At the nominal 80% coverage, both retain **52 failing
views among 3,879 accepted views**. The baseline has 130 failures at full
coverage, and random selection would retain an expected 104.0 of them at
the same coverage. The stripe gate triggered on four views and reduced
full-coverage performance on this benchmark. Keep correction as an optional
mode for datasets with line offsets. The noise ladder is procedural, which
limits what this comparison establishes about transfer to another microscope.

[Official ladder detection](../results/stripe-official-ladder-detection.csv) ·
[Official ladder risk and coverage](../results/stripe-official-ladder-risk-coverage.csv)

## Scientific evidence audit

The full ladder comparison includes the official raw and Gaussian detectors.
Each interval resamples 404 source scenes, carrying all 12 associated views
together. The 1,000 draws use a fixed seed and preserve the pairing between
methods. These descriptive 95% bootstrap intervals describe variability
within this cohort. They do not measure transfer to another microscope or
uncertainty due to reference-label error. The report also gives mean F1 by
view and by scene, since pooled F1 weights images with more reference or
predicted columns more heavily.

| Official test policy | F1, full coverage | Failed accepted views at about 80% |
|---|---:|---:|
| Raw, baseline score | 0.8288 | 928 / 3,879 |
| Gaussian, baseline score | 0.9558 | 117 / 3,879 |
| Adaptive detector, learned score | 0.9519 | 52 / 3,879 |
| Gaussian, learned score | 0.9558 | 52 / 3,879 |
| Adaptive detector with stripe correction | 0.9510 | 52 / 3,879 |

The paired adaptive-minus-Gaussian F1 difference is **−0.0040**
(scene bootstrap interval **−0.0055 to −0.0027**). Choosing Gaussian
coordinates and applying only the learned rank keeps those same Gaussian
detections, while reducing accepted failures from 117 to 52 relative to the
Gaussian baseline score. The paired reduction is 1.68 percentage points
(scene bootstrap interval 1.13 to 2.17 points). Its accepted failure rate is 1.34%, compared with
2.60% expected from uniform random acceptance. The scene bootstrap interval
for the improvement over random is **0.83 to 1.67 percentage points**.
Nine of the 567 views with a score at least 0.9 still fail the image-level F1
criterion. The score is a ranking estimate. The top-80% threshold in this
retrospective audit depends on the cohort and should not be used as a
universal operating threshold.

To obtain fixed Gaussian detections with their learned quality rank:

```python
xy, method, quality_score = infer_quality(image, model, detector="gaussian")
```

This policy is supported for the released synthetic ladder. On the ten real
ParticleLocSeg views the raw-seeded refinement remains the stronger F1
choice at 2 px, with fewer missed columns than Gaussian. Rescoring at
1, 2 and 3 px confirms the trade-off depends on the tolerance. The raw-seeded
F1 at 1 px is 0.9240 against 0.9017 for raw; at 2 and 3 px the two methods
tie. The matching radius is in image pixels. The experimental release does
not supply pixel calibration for comparison in physical units.

Localization alone can miss errors in distances between columns. Among
482 reference nearest-neighbor edges matched by both methods, raw-seeded
refinement reduced mean absolute spacing error from **0.3793 to 0.2499 px**.
The remaining 32 of 514 edges lacked shared endpoints and remain in the
coverage denominator. These are 2D reference spacings, not validated
strain, physical bond lengths, or changes in atomic occupancy.

On the 24 procedural stripe scenes the paired F1 gain of correction is
**0.0474** (scene bootstrap interval **0.0387 to 0.0565**). On the official
noise ladder it remains an opt-in method. The external experimental Wei
cohort has not been evaluated. The evidence supports cohort-specific method
choice, with review for low-confidence measurements.

```bash
python -m atoms_challenge.cli baseline --data data/prepared/ladder-full --out outputs/fundamental-ladder-baseline
python -m atoms_challenge.stripe_audit --data data/prepared/ladder-full --model results/transfer-quality-model.json --out outputs/fundamental-fixed-gaussian --include-gaussian-ranked
python -m atoms_challenge.evidence --frames outputs/fundamental-ladder-baseline/per_image.csv outputs/fundamental-fixed-gaussian/frames.csv --baseline gaussian --out outputs/fundamental-ladder-evidence
python -m atoms_challenge.structure_audit --data data/prepared/experimental --predictions outputs/experimental/predictions.csv outputs/stability-experimental/predictions.csv --out outputs/fundamental-spacing.csv
```

[Ladder detection and intervals](../results/evidence-ladder-detection.csv) ·
[Ladder reliability and cutoff ties](../results/evidence-ladder-reliability.csv) ·
[Stripe detection and intervals](../results/evidence-stripe-detection.csv) ·
[Stripe reliability](../results/evidence-stripe-reliability.csv) ·
[Experimental tolerance sensitivity](../results/evidence-experimental-tolerance.csv) ·
[Experimental spacing and coverage](../results/evidence-experimental-spacing.csv)

## Locked review threshold and domain shift

The top-80% comparison is retrospective: a score cutoff chosen separately on
each test batch cannot be deployed on a single incoming image. To measure a
fixed decision rule, the Gaussian ranking model stays frozen and candidate
thresholds 0.50–0.95 are assessed on the 96 official validation scenes.
A scene fails if at least one of its accepted views has F1 below 0.8. The
rule chooses the highest-coverage threshold whose one-sided binomial upper
bound is at most an illustrative 10% scene-risk budget, with Bonferroni
adjustment for the ten candidates. This analysis assumes independent,
exchangeable source scenes within the specified cohort. If no threshold
qualifies, every view goes to review.

The validation-selected threshold **0.75** was written to disk before test
images were scored. On the 404 official held-out scenes it accepted 2,847
of 4,848 views (58.7%); 37 accepted views failed in 8 of 404 accepted scenes
(1.98%; one-sided 95% upper bound 3.54%). These estimates apply to the
released ParticleLocSeg synthetic sampling protocol and the specified
scene-level endpoint.

As a domain-shift diagnostic, forcibly applying the same threshold to the
separate procedural stripe cohort accepted 43 of 120 views, with 29 failed
accepted views in 19 of 24 scenes. A common numerical score threshold did
not transfer. The deployment helper therefore returns a review decision
when the caller cannot verify the policy's cohort and model identifiers.
An identifier is a provenance requirement, not an image-based detector
of an unfamiliar microscope or artifact.

```bash
python -m atoms_challenge.operating_point --data data/prepared/ladder-full --model results/transfer-quality-model.json --cohort-id particlelocseg-ladder:5ead6d36c9a12de27d9cc72bd96057a6 --out outputs/locked-operating-point
```

[Validation thresholds](../results/operating-point-validation.csv) ·
[Locked test result](../results/operating-point-test.csv) ·
[Domain-shift diagnostic](../results/operating-point-domain-shift.csv) ·
[Scoped policy](../results/operating-point-policy.json)

## External experimental transfer to Wei

Wei et al. report experimental HAADF-STEM acquisition on a probe-corrected
FEI Titan at 200 keV at UW–Madison. This is a separate experimental cohort.
Their labels are manually located and refined with a Gaussian fit, and are
approximate references. The experiments do not isolate microscope effects
from material, scale, acquisition, or labeling differences. [Wei paper](https://arxiv.org/abs/2207.10173)

The input was downloaded from the file URL published by MDF
for DOI `10.18126/E73H-3W6N`. The current HTTPS response was 233,921,879 bytes
with SHA-256 `1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f`,
matching the previously audited snapshot. Its SHA-512 is
`282fafe832ac466c6fd9c5a6b7a3861b0efdbe7ceee31247cb8850252387663f29e316df432848483b71772f5dc031954ad354a797c3568f0e0951c2db16d204`.
The MDF file index lists 234,937,363 bytes and a different SHA-512
(`7970c2075684af2bba809324e337f56e65325aab1b597eaf2ea4a6f4d2fa22ee13f738f425f031ff8deb2958b774fdc10954e716a92a173675c5c5741fdd632b`).
Therefore these results are for the observed snapshot and cannot be
attributed to the indexed byte version. The importer used `/raw`, omitted
the ten known coordinate-to-image mismatches, and kept all remaining
94 experimental views in evaluation. They form 64 exact-label groups.
Distinct label groups are not proof of distinct physical acquisitions.
[MDF catalog](https://acdc.alcf.anl.gov/mdf/detail/foundry_wei_atom_locating_benchmark_v1.1/) ·
[File URL published by MDF](https://data.materialsdatafacility.org/foundry/foundry_wei_atom_locating_benchmark_v1.1/wei_atom.h5)

### Frozen model and fixed threshold

| Method | Pooled F1 at 2 px | False positives | Missed columns | Views with F1 below 0.8 |
|---|---:|---:|---:|---:|
| Raw | 0.2862 | 119,975 | 16,117 | 75 |
| Raw-seeded refinement | 0.2932 | 119,302 | 15,444 | 73 |
| Frozen Gaussian with learned ranking | 0.5828 | 38,627 | 9,664 | 53 |
| Frozen adaptive | 0.5829 | 38,624 | 9,663 | 53 |
| Physically scaled Gaussian (exploratory) | 0.7819 | 14,266 | 6,380 | 42 |
| Scale and local background correction (exploratory) | 0.7824 | 15,555 | 5,515 | 38 |

The original fixed 0.75 threshold would accept 42/94 views, of which
22 fail. Those failures occur in 13 of the 27 accepted label groups.
For example, the frozen detector scores a garnet frame (`wei-0262`) at
0.848 despite an image F1 of 0.087. The operational policy correctly
accepts zero Wei images automatically because its cohort ID excludes Wei.
The separate exploratory detectors emit no calibrated acceptance score.

### Diagnostics and repair

All 94 images have a pixel calibration, ranging from 2.70 to 43.82 pm/px.
A fixed 2 px match spans different physical distances. Both 2 px and a
descriptive 50 pm sensitivity check are reported, as well as mean per-view
matched error in nm. The latter remains conditional on matched columns.
The 50 pm summary is a macro mean of per-view F1; it is not directly
comparable to pooled 2 px F1.

The strongest failure signal was over-detection at high pixel sampling:
frozen Gaussian F1 was 0.3587 on 33 views at or below 12 pm/px, versus
0.8876 on 17 above 20 pm/px. Because these bands also differ in specimen and
conditions, this comparison alone does not identify a causal scale effect.
A controlled algorithm change on the same images used 16 pm smoothing and
64 pm minimum peak separation with bounded pixel settings. Its performance
improved to 0.7674 in the fine-pixel band and 0.7819 overall, with 24,361
fewer false positives than frozen Gaussian. Removing a broad additive
background reduced misses further at the expense of additional false
positives. The mean per-view F1 at 50 pm was 0.7463 for frozen Gaussian,
0.8456 for physical scaling, and 0.8501 with background correction. No
Wei labels were used to fit parameters. The two variants are exploratory
and need independent experimental confirmation before any replacement or
recalibration decision.

Large real images also exposed the cost of dense assignment. Above the
allocation threshold the scorer now stores only admissible local edges
plus one unmatched edge per prediction. It preserves the same
maximum-cardinality, minimum-distance objective. The official scoring
entry point reproduced the frozen Gaussian counts and F1 on all 94 views
after the change.

```bash
python -m atoms_challenge.cli prepare-wei --source data/raw/wei_atom.h5 --sha256 1734e92c976bc18369fd47bd1b2ab038ccf03c7b661d77167fa0d250d223312f --out data/prepared/wei-experimental
python -m atoms_challenge.wei_transfer --data data/prepared/wei-experimental --model results/transfer-quality-model.json --policy results/operating-point-policy.json --out outputs/wei-transfer --exploratory
python -m atoms_challenge.cli evaluate --data data/prepared/wei-experimental --predictions outputs/wei-transfer/predictions.csv --method gaussian_ranked --out outputs/wei-rescore
```

[Detection by material and scale](../results/wei-detection.csv) ·
[Frozen threshold transfer](../results/wei-threshold.csv) ·
[Per-image measurements](../results/wei-frames.csv)

### Material-held-out detector selection on Wei

The experiment compares nine fixed detector settings. For each held-out
material family it selects the setting using only other families and drops
any reference group shared with the held-out family from development.
The selection objective weights distinct reference-coordinate groups
equally. Families merge acquisition orientations and layer counts like
WS2 and WS2_1L. This is an internal comparison of a previously examined
cohort. Another experimental collection is needed to validate a frozen
choice. The score threshold from ParticleLocSeg remains scoped to its
original cohort.

Every fold selected the same setting: subtract slowly varying local
background, smooth with a target width of 28 pm, use a minimum peak
separation of 85 pm, and apply a normalized threshold of 0.18. Pixel
settings are bounded as documented in the implementation. Compared with
the previous local-background method, pooled F1 at 2 px increased from
**0.7824 to 0.8836**. False positives fell from **15,555 to 6,549** and missed
columns fell from **5,515 to 3,866**. Views below F1 0.8 fell from **38 to 22**.
At 50 pm the mean view F1 increased from **0.8501 to 0.8724**. Exported
coordinates reproduce the counts with the official localization scorer.
A constant score in that export satisfies the scorer format only.

```bash
python -m atoms_challenge.wei_grouped --data data/prepared/wei-experimental --out outputs/wei-grouped
python -m atoms_challenge.cli evaluate --data data/prepared/wei-experimental --predictions outputs/wei-grouped/predictions.csv --out outputs/wei-grouped-rescore
```

[Detector comparison](../results/wei-grouped-comparison.csv) ·
[Per-view held-out results](../results/wei-grouped-selected.csv)

### Follow-up on the 22 low-F1 Wei views

The per-view audit preserves the 2 px scoring rule and uses a separate 4 px
diagnostic to distinguish displacement-sized errors from absent peaks.
The 22 views belong to 10 exact-label groups. Six are low-contrast
SrTiO3 or WS2 acquisitions (metadata contrast below 0.08). Nine others
are the progressive SrTiO3 blur series. For the blur series, most missed
columns still have no prediction within 4 px. Five failing views reach
F1 0.8 if scored at 4 px, illustrating that threshold sensitivity explains
only part of the failures. For several other materials with many isolated
misses, closer spacing and lower thresholds recover some weak peaks.
Six views could reach 0.8 if a preset were chosen with knowledge of the
reference. This is an upper bound for the tested choices, without a
validated rule for making those choices on unlabeled frames.

Exploratory extra smoothing for source-measured contrast at most 0.08
increased pooled F1 from 0.8836 to **0.8929**, cut false positives from
6,549 to **5,806**, and reduced failures from 22 to **21**. It improved
wei-0000 from 0.719 to 0.833 and worsened the severe wei-0128 case from
0.467 to 0.450. The rule was formulated after inspecting these data, so
it is reported as a targeted repair experiment and does not replace the
frozen detector. A learned per-image selector lowered F1 to 0.8692.
Selecting its switching margin in nested material folds recovered
0.8836 when rounded, with 22 failures. Its score retained 10 failures at
about 80% coverage, versus an expected 17.8 under random selection on Wei.

External experimental transfer used the ten real ParticleLocSeg images.
The new candidates, selector, and score here use no ParticleLocSeg labels
for fitting or selection. The ParticleLocSeg cohort was used in older
project experiments, so this is new-model holdout evidence on a previously
examined experimental cohort. No exact or translation/crop matches were
flagged across 940 image pairs. Physical scale is absent per image. A fixed
native-grid implementation of the Wei detector reached F1 0.7695 with six
failed views, and the Wei-trained variant selector chose the same detector.
Its top eight retained four failures, versus 4.8 by random selection.
The established raw-seeded refinement fallback reached F1 0.9436 with no
views below 0.8. The Wei-fitted predicted F1 for that fallback had
Spearman correlation **−0.709** with measured F1 on these ten images.
Since there were no failures for the fallback, this sample cannot measure
its ability to reject failures. These scores remain research outputs
without an automatic acceptance threshold.

```bash
python -m atoms_challenge.failure_audit --wei data/prepared/wei-experimental --wei-source data/raw/wei_atom.h5 --external data/prepared/experimental --out outputs/failure-audit
```

[All 22 failure diagnoses](../results/wei-failure-diagnostics.csv) ·
[Low-contrast repair trial](../results/wei-low-contrast-trial.csv) ·
[Wei rank audit](../results/wei-failure-guarded-ranking.csv) ·
[External rankings](../results/particlelocseg-wei-rank-transfer.csv) ·
[External fallback measurements](../results/particlelocseg-wei-fallback-per-image.csv)

### Wei confidence revision and a new experimental Sm-BFO test

The revised score predicts the binary outcome F1 >= 0.8 for the fixed Wei
detector. Inputs include image and detection statistics and agreement
across nearby peak settings. Training weights give each repeated
reference group equal total weight. All scores used for Wei evaluation
exclude the scored material family and shared reference-coordinate
groups from fitting. On the same frozen Wei detections, the previous
ranking retained 5 failures at 50% coverage and 10 near 80%. The revised
ranking retains 2 and 8, respectively. The empirical threshold grid chose
**0.75** using a 10% failed-view budget and at least 15 accepted views.
It accepts 71/94 Wei views with 7 failures in out-of-fold predictions.
These are within-cohort estimates without an external risk guarantee.

Weights, detector settings and threshold were frozen in commit
`32cc37c` before scoring the external data. The test uses two newly
downloaded, checksum-verified experimental HAADF-STEM acquisitions
`Sm_0_1` and `Sm_20_0` from the published Ghosh et al. dataset.
The fitted `xy_atms` coordinates were deduplicated by `atmindex`.
A fixed geometric rule takes four nonoverlapping 256 px crops from each
acquisition. A four-pixel crop-edge exclusion applies to predictions
and annotations. Published coordinate alignment was checked against raw
image peaks without using detector output. All crops have a pixel size
of 15.625 pm. Fitted coordinates are reference measurements and the
eight crops represent two source acquisitions. [Zenodo data](https://zenodo.org/records/4555979) ·
[Acquisition and fitting paper](https://www.nature.com/articles/s41524-021-00613-6)

At the official 2 px tolerance the frozen Wei detector achieved
**F1 0.9359**, versus **0.8505** for Gaussian smoothing with fixed pixel
settings on the same crops. It matched 1,277 annotated columns, with
15 excess detections and 160 missed columns in the scored interiors.
All eight crops passed F1 0.8, but the frozen 0.75 threshold accepted
**zero**. Scores were 0.150–0.275. The largest negative contribution
came from lower agreement with a stricter alternate peak detector
(the feature was 6.42 Wei standard deviations below the Wei mean).
Lower detection density also decreased the model score. These are
model contributions, not evidence that the external detections were
unreliable. This external sample has no failed views, so it establishes
over-rejection, without testing failure rejection sensitivity. The
threshold was not tuned on Sm-BFO.

```bash
python -m atoms_challenge.wei_confidence --data data/prepared/wei-experimental --out outputs/wei-confidence-v2
python -m atoms_challenge.smbfo_transfer --source-dir data/raw/smbfo --artifact results/wei-confidence-v2.json --out outputs/smbfo-frozen
```

[Wei ranking](../results/confidence-v2-wei_rank.csv) ·
[Wei thresholds](../results/confidence-v2-wei_thresholds.csv) ·
[Sm-BFO detection](../results/smbfo-frozen-detection.csv) ·
[Sm-BFO threshold](../results/smbfo-frozen-threshold.csv) ·
[Score diagnostics](../results/smbfo-frozen-score-diagnostic.csv)
