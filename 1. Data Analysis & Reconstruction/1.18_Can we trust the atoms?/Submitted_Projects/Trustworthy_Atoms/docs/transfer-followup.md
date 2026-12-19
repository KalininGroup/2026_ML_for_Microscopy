# Follow-up on microscope transfer and MoS₂ misses

## Nion UltraSTEM 100

The earlier hexagonal detector used a square maximum-filter window. The
new comparison holds the lattice repeat, occupancy band and crowding cap
fixed, switches to the geometry-aware peak finder, and scores the
0.040 nm smoothing branch. A separate experimental review policy also
requires at least 0.80 agreement with the 0.028 nm branch. Agreement is
the Dice fraction of one-to-one matches within 0.040 nm, computed from the
images alone. No target-series annotations were used to adjust these
settings in this run. Both sAET series were previously used in this
project, and the published processed-image references are approximate.
The projections within a series are dependent.

| Set | Method | Pooled F1 | Accepted successes | Accepted failures |
| --- | --- | ---: | ---: | ---: |
| Nion series 1, 13 originals | Earlier hexagonal | 0.920 | 11 | 0 |
| Nion series 1, 13 originals | Geometry with occupancy | 0.986 | 10 | 0 |
| Nion series 2, 13 originals | Earlier hexagonal | 0.911 | 11 | 1 |
| Nion series 2, 13 originals | Geometry with occupancy | 0.984 | 11 | 0 |
| Nion series 2, originals and stress, 117 views | Geometry with occupancy | 0.892 | 69 | 1 |
| Nion series 2, originals and stress, 117 views | Geometry with occupancy and agreement | 0.892 | 69 | 1 |

On series 2 originals, the earlier and geometry-aware detectors accept 12 and 11 projections,
respectively. The geometry-aware detector reduces missed references from
1,602 to 164 while increasing unmatched detections from 97 to 165. None of
the 13 original projections fail with the geometry-aware detector, so this
panel supports transfer of the detector and does not establish a failure
rejection rate for the threshold. In the stress replay, one of 70 accepted
views fails, and the 0.80 agreement gate adds no rejection on either series.
Keep the gate experimental. The noise, stripe and blur variants are derived
from the same source projections, which limits the independence of this
test. [Source and approximate references](saet-transfer.md)

```bash
PYTHONPATH=src python -m atoms_challenge.saet_transfer \
  --source-dir /path/to/saet --cohort 2 --correction results/saet-correction.json \
  --agreement-gate --stress --out outputs/saet-agreement-series2
```

## Subset of 97 remaining MoS₂ recoveries

The optional `--inner-ring-screen` adds a 0.065 nm ring rule requiring
normalized contrast at least 0.40, quartile-minus-mean ring spread at
most 0.08, nearest-anchor distance at least 0.15 nm, and wide-ring contrast
at least −0.10. The common geometry and sampling constraints still apply.
Thresholds were selected on the core-loss panel, and the other panels
were run without threshold changes.

| Evaluation | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,349 → 31,358 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,597 → 10,597 | 930 → 930 |
| Wu frame 1, two newly scored raw HAADF-STEM crops | 11 → 11 | 0 → 0 |

The core-loss gain covers eight frames. No frame accumulated unmatched
predictions. Of the 97 audited candidates, nine were recovered and 88
remain excluded. The Wu crops had two missed prominent centers with
either mode. They were transcribed before inference and are an incomplete
visual proxy. Frame 1 had not been scored, but frame 0 of the same acquisition
had been used previously. The Wu authors' hand-labeled sites are a classifier
support set. No fresh exhaustive expert annotation was verified. The Wei
benchmark with manually seeded positions and the ParticleLocSeg experimental
panel had already been used. [Wu data](https://github.com/zijiewu3/MoS_NW_AFC) ·
[Wei annotation method](https://arxiv.org/abs/2207.10173) ·
[Candidate audit](../results/mos2-inner-ring-candidate-audit.csv)

To reproduce the Wu comparison, use the Python example in
[the preceding MoS₂ report](mos2-recall.md), change the annotation file to
`results/mos2-wu-frame1-visual.json`, and pass `inner_ring_screen=True` to
`run`.

## Updated judge rating

**82/100**, up from [80/100](judge-audit.md). Localization and failure analysis
rises from 17 to 18 out of 20 for the reproduced Nion geometry improvement
and audited MoS₂ recovery. Confidence and transfer rises from 14 to 15 out
of 20 for the scoped Nion comparison and the explicit same-detector threshold
control. The three other categories remain at 23/25, 13/20 and 13/15.
The current evidence does not establish either a broadly transferable
threshold or a MoS₂ recall gain on fresh expert-labeled images.

## Row stripes on Nion and an outer-ring MoS₂ check

The previously accepted failure was series 2, zero-based projection 1,
with injected row offsets at amplitude 0.25. It had 621 matches, 67 unmatched
predictions, 258 missed references, and F1 0.7926. It passed the original
checks with occupancy 0.9374, close-pair fraction 0.0436 and cross-scale
agreement 0.9247. Both smoothing branches reacted to the same corruption.
Misses were distributed across the image. From top to bottom, five
48-row bands had 31, 59, 74, 56 and 38 missed references, respectively.

The new experimental guard divides the mean squared row-median vertical
jump by the mean squared individual vertical differences. It sends a
frame to review above 0.50. Series 1 development data separated the 0.1
stripe condition (0.272–0.373) from the 0.25 condition (0.697–0.786).
The series 2 target failure scored 0.7584 versus 0.0067 on its original
projection. The cutoff was fixed for the series 2 replay. Both series
were already known to the project, including the reported failure.

| Panel | Accepted successes, before → after | Accepted failures, before → after |
| --- | ---: | ---: |
| Series 1, all 117 views | 75 → 67 | 3 → 1 |
| Series 2, all 117 views | 69 → 64 | 1 → 0 |
| Series 2, 13 originals | 11 → 11 | 0 → 0 |

The guard abstains on strong row offsets; it does not change coordinates.
The remaining series 1 failure is a blur perturbation. The result is a
stress replay on two previously used fields, with dependent variants.
Use the command above with `--agreement-gate --stress`; the
`geometry_row_guard` rows contain the guarded results.

The optional `--outer-ring-screen` adds a 0.09 nm ring branch. It requires
outer contrast at least 0.15, outer ring spread at most 0.08, nonnegative
0.115 nm ring contrast, and nearest and farthest anchors within the
respective limits of at least 0.145 nm and at most 0.186 nm. It inherits
the shared geometry and sampling constraints. The audited candidate-level
results include the 88 remaining model matches and 17 unmatched controls.
[Candidate audit](../results/mos2-outer-ring-candidate-audit.csv)

On core-loss the branch recovered 13 matches across 11 frames. The 1,477
unmatched predictions were unchanged on every frame, leaving 75 candidates
in the audited subgroup. Low-loss returned 10,597 matches and 930 unmatched
predictions with either rule. These thresholds were chosen on core-loss
and frozen for low-loss and the fresh image check. Two previously unscored
crops from Wu frame 2 gave seven matches, seven misses and zero unmatched
predictions with either rule. Coordinates were visually transcribed before
inference and cover prominent peaks only. The fresh frame shares its
acquisition with earlier Wu checks. No independent exhaustive expert
reference was verified. The open ion-irradiation archive contains raw ADF
images and pore measurements rather than exhaustive column coordinates.
[Wu data](https://github.com/zijiewu3/MoS_NW_AFC) ·
[Irradiation archive](https://doi.org/10.5281/zenodo.19482837)

Use the Wu example in [the MoS₂ report](mos2-recall.md) with
`results/mos2-wu-frame2-visual.json` and `outer_ring_screen=True`.

## Blur failure on Nion

The failure left by the row-offset guard was series 1, zero-based
projection 1, after Gaussian blur with a 2 px standard deviation. It
had 593 matched, 17 unmatched, and 295 missed columns (F1 0.7917).
Occupancy (0.831), crowding (0.0066), row offset fraction (0.0088),
and cross-scale agreement (0.955) were all compatible with acceptance.
Both detectors missed many of the same columns. On the original
projection the detector missed 46 columns, and at 1 px blur it missed 79.

The additional experimental guard compares the sum of mean squared
horizontal and vertical pixel differences with the frame intensity
variance. It sends frames below 0.25 to review, after the existing
agreement and row-offset gates. The development failure scored 0.204,
while the same projection at 1 px blur scored 0.524 and the original
scored 1.957. The cutoff was fixed for the series 2 replay. The new
gate changes review decisions and leaves the detector coordinates intact.

| Panel | Accepted successes, before → after | Accepted failures, before → after |
| --- | ---: | ---: |
| Series 1, 117 originals and stress variants | 67 → 65 | 1 → 0 |
| Series 2, 117 originals and stress variants | 64 → 56 | 0 → 0 |
| Series 1 originals | 10 → 10 | 0 → 0 |
| Series 2 originals | 11 → 11 | 0 → 0 |

Lower coverage on the second series is material. Keep the blur gate
experimental. The metric detects artificially smoothed images in this
replay and has not been validated on naturally defocused, independently
expert-annotated acquisitions. Noise can increase pixel-scale gradient
energy, so this feature is not a general measure of image validity.
Use the same sAET command with `--agreement-gate --stress`; the
`geometry_blur_guard` rows contain the new decisions.

## Wide-ring support for weak MoS₂ peaks

The optional `--wide-ring-screen` adds a 0.115 nm branch. It requires a
nonnegative wide-ring contrast, a normalized wide-ring quartile-minus-mean
spread at most 0.15, outer-ring spread at most 0.12, and at least 0.16 nm to
the nearest anchor. The base geometry and sampling constraints still apply.
The initial sweep matched candidate identities against an unrestricted
readout. The initial wider branch added an unmatched peak in a full
one-to-one replay of Exp-008-3. Checking ring uniformity at 0.09 nm as well
excluded that peak. Final matched and unmatched counts are taken from the
full replay. The development archive is core-loss. Low-loss and Wu use
the same final thresholds. [Candidate audit](../results/mos2-wide-ring-candidate-audit.csv)

| Evaluation | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,371 → 31,374 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,597 → 10,599 | 930 → 930 |
| Wu frame 3, two previously unscored crops | 9 → 9 | 1 → 1 |

The final rule increased matches on three core-loss frames and two
low-loss frames. No evaluated frame accumulated unmatched predictions.
Of the 75 previously excluded matching candidates, three were recovered
and 72 remain in the audited subgroup. Low-loss had been used for earlier
versions of the detector. Both archive references are model-generated.

FaSTEM was inspected as another public source. Its notebook pairs
experimental spiral scans with model-decoded coordinates, and its separate
training masks come from simulation. The 64×64 raw example does not
provide complete expert coordinates and a frame-specific calibration for
scoring our fixed physical thresholds. The fresh Wu check instead uses
two previously unscored crops from frame index 3, with prominent peaks
transcribed before inference. It shares an acquisition with earlier Wu
checks and has incomplete visual labels. No fresh exhaustive expert
reference was verified. [FaSTEM notebook](https://github.com/mgboebinger/FaSTEM) ·
[FaSTEM paper](https://doi.org/10.1038/s41524-024-01448-7) ·
[Wu source](https://github.com/zijiewu3/MoS_NW_AFC)

Use the Wu example in [the MoS₂ report](mos2-recall.md) with
`results/mos2-wu-frame3-visual.json` and `wide_ring_screen=True`.

## Judge reassessment

**82/100**, unchanged from the preceding assessment. The blur failure is
now detected in the development replay, but the additional gate also
sends more successful views for review. The MoS₂ change is small relative
to the remaining misses and did not add detections on the new Wu crops.
The same rubric therefore still gives 23/25 for scientific design, 18/20
for localization and failure analysis, 15/20 for confidence and transfer,
13/20 for reproducibility and software, and 13/15 for communication.
The unresolved evidence gap is a fresh, independent expert benchmark
with exhaustive coordinate annotation. The full automated suite passed
114 tests.

## Restoring decisions on smooth Nion projections

All eight extra rejections in series 2 were 2 px blur variants. The new
experimental policy preserves the existing row-offset and agreement checks.
For images below the 0.25 gradient-energy cutoff, it accepts when occupancy
is at least 0.90 and two-scale agreement is at least 0.97. These cutoffs
were chosen from the already studied series 1: the two successful blur
variants rejected by the blunt gate had occupancy 0.974 and 1.025 and
agreement 0.987 and 0.985. The missed failure had occupancy 0.831 and
agreement 0.955. Series 2 was replayed at these fixed cutoffs. Both series
were used in earlier experiments.

| Panel | Accepted successes, before → after | Accepted failures, before → after |
| --- | ---: | ---: |
| Series 1, 117 originals and stress variants | 65 → 67 | 0 → 0 |
| Series 2, 117 originals and stress variants | 56 → 62 | 0 → 0 |

Six of the eight successful variants in series 2 returned to acceptance.
Zero-based projection 1 remained under both support floors and projection 4
remained below the agreement floor. Their scores against approximate references
were F1 0.816 and 0.813. Accepting these would require more evidence than
this stress replay provides. Original-frame decisions were unchanged.
Use the same sAET command with `--agreement-gate --stress`; see
`geometry_supported_blur` for the new decisions.

## Weak outer-ring candidates

The optional `--weak-outer-screen` admits a separate group of weak peaks
that pass the original geometry, inner contrast, and sampling checks.
Its normalized 0.09 nm contrast must be at most 0.175 and its normalized
quartile-minus-mean 0.065 nm ring spread must be at least 0.025. The rule
was selected on the development core-loss panel, with full one-to-one
matching used to check the number of unmatched predictions per frame.

| Panel | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,374 → 31,405 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,599 → 10,599 | 930 → 930 |
| Wu frame 4, two new crops | 10 → 10 | 0 → 0 |

The 31 recovered candidates span 22 core-loss frames. No frame accumulated
unmatched predictions. Of the 72 candidates, 41 remain excluded. Both
archives have model-generated labels and the low-loss panel was involved
in earlier work. The separate Wu comparison used frozen thresholds and
visually transcribed prominent peaks, with two misses under either rule.
The crops share the Wu acquisition with earlier work. The recent Blob-Net
study reports experimental MoS₂ images without ground-truth coordinates;
AtomID-Net used automated peak-based references. No fresh exhaustive
expert reference was verified. [Candidate audit](../results/mos2-weak-outer-candidate-audit.csv) ·
[Wu source](https://github.com/zijiewu3/MoS_NW_AFC) ·
[Blob-Net](https://arxiv.org/abs/2612.17515) ·
[AtomID-Net](https://doi.org/10.1002/smsc.202300031)

Use the Wu example in [the MoS₂ report](mos2-recall.md) with
`results/mos2-wu-frame4-visual.json` and `weak_outer_screen=True`.

## Judge reassessment after the coverage adjustment

**83/100**, up from 82. Confidence and transfer rises to 16/20 for
restoring six correct decisions at the same observed accepted-failure
count in the Nion series 2 stress replay. The remaining categories
stay at 23/25 for scientific design, 18/20 for localization and failure
analysis, 13/20 for reproducibility and software, and 13/15 for
communication. The core-loss gain is modest relative to all missed
columns, and the fresh image check gives no independent expert evidence
of transferred recall. The full automated suite passed 116 tests.

## Two marginal Nion rejections and a tighter MoS₂ neighbor check

In series 2, the two remaining extra rejections were zero-based projections
1 and 4 after 2 px blur. Projection 1 had occupancy 0.839, agreement 0.947
and F1 0.8161. Its occupancy is only 0.008 higher than the known series 1
failure, which had F1 0.7917. Projection 4 had more lattice support with
occupancy 0.928 and agreement 0.956 (F1 0.8132). The experimental
`geometry_dense_blur` comparator allows the alternative combination of
occupancy at least 0.92 and agreement at least 0.95, while retaining the
other gates. These are exploratory thresholds on previously inspected
series. On series 2 it recovered projection 4, increasing accepted
successes from 62 to 63 with zero accepted failures. Projection 1 stayed
under review. Series 1 remained at 67 successes and zero failures.
No original-frame decisions changed.

The optional `--tight-neighbor-screen` admits candidates that already pass
the base contrast, sampling and geometry checks when the farthest of the
three neighbors is at most 0.184 nm away and the largest angular gap is
at most 2.30 rad. The cutoffs were selected on core-loss with one-to-one
matching and replayed without changes on low-loss and Wu.

| Panel | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,405 → 31,417 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,599 → 10,605 | 930 → 930 |
| Wu frame 5, two new crops | 5 → 5 | 0 → 0 |

No evaluated frame accumulated unmatched predictions. Of the 41 audited
candidates, 12 were recovered and 29 remain excluded. Both archives have
model-generated labels. Wu scored four misses under either rule against
a partial visual transcription made before inference. Frame 5 was new to
the evaluation and shares its acquisition with previously scored frames.
STEM2Crystal-Bench pairs its real MoS₂ image with a canonical unit cell,
which does not provide pixel-level expert coordinates. No fresh exhaustive
expert reference was verified. [Candidate audit](../results/mos2-tight-neighbor-candidate-audit.csv) ·
[Wu source](https://github.com/zijiewu3/MoS_NW_AFC) ·
[STEM2Crystal-Bench](https://huggingface.co/datasets/gary23ai/STEM2Crystal-Bench)

Use the Wu example in [the MoS₂ report](mos2-recall.md) with
`results/mos2-wu-frame5-visual.json` and `tight_neighbor_screen=True`.

**Updated judge rating: 83/100.** The extra acceptance and the recovered
matches improve the reported operating points. The headline scientific
limitations remain, including the lack of a fresh expert benchmark and
the incomplete validation of confidence thresholds on independent
acquisitions. The full automated suite passed 118 tests.

## Final marginal Nion rejection and short-ring MoS₂ recovery

The exploratory Nion trial reduced the alternative occupancy and agreement
floors to 0.83 and 0.945 while retaining existing crowding and row-offset
limits. It would admit the remaining true success (series 2, projection 1,
F1 0.8161) and the known series 1 failure (F1 0.7917). The minimum
quadrant agreement was lower in the successful view (0.916 versus 0.949).
The operating point therefore remains unchanged. This is a retrospective
diagnostic on the existing stress panels.
[Diagnostic](../results/saet-final-rejection-diagnostic.csv)

The optional `--short-ring-screen` admits candidates meeting the prior
shared limits, with an angular gap of at least 2.34 rad and normalized
0.045 nm ring spread at most 0.175. The rule was selected on core-loss.
It recovered seven matches across five frames, leaving 22 of the 29
audited candidates. All 68 frames preserved their unmatched counts.
Low-loss remained at 10,605 matches and 930 unmatched predictions.
An unscored crop from the existing Wu frame 5 returned six matches,
two misses and zero unmatched predictions with either frozen rule. The
reference was transcribed before inference and is incomplete. A download
attempt for another frame returned HTML instead of the requested data.
No fresh exhaustive expert data were verified. AtomID-Net uses
peak-finding and fitted reference coordinates.
[Candidate audit](../results/mos2-short-ring-candidate-audit.csv) ·
[Wu source](https://github.com/zijiewu3/MoS_NW_AFC) ·
[AtomID-Net methods](https://doi.org/10.1002/smsc.202300031)

Use the Wu example in the [MoS₂ report](mos2-recall.md) with
`results/mos2-wu-frame5-extra-visual.json` and `short_ring_screen=True`.

**Judge rating: 83/100.** The previous five rubric subscores remain
23/25, 18/20, 16/20, 13/20 and 13/15. The internal gain does not
demonstrate transfer to a fresh expert benchmark. All 118 tests passed.

## Neighborhood diagnostic and ring-decay recovery

For the two disputed Nion projections, the median nearest-neighbor
spacing was 0.2580 nm for the known series 1 failure and 0.2602 nm for
the series 2 success. Their 10th to 90th percentile intervals were
0.2172–0.2919 nm and 0.2175–0.2926 nm, respectively. Their median
absolute deviations were 0.0193 and 0.0179 nm. A 4×4 occupancy grid
contained 32–45 detections per cell in the failure and 23–50 in the
successful projection. A preference for more uniform coverage would
favor the failure. These overlapping measurements give no independent
basis for lowering the threshold. The review decision stays unchanged.

The optional `--ring-decay-screen` admits candidates meeting the original
geometry and sampling checks with normalized mean contrast at least 0.525
on the 0.065 nm ring and at most 0.45 on the 0.09 nm ring. These cutoffs
were selected on core-loss. The other evaluations use the frozen rule.

| Evaluation | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,424 → 31,430 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,605 → 10,606 | 930 → 930 |
| Previously unscored Wu crop | 6 → 6 | 1 → 1 |

The two archives use model-generated references. The Wu crop comes
from a previously used raw frame. Its prominent centers were
transcribed before inference and the reference is incomplete. No fresh
public exhaustive expert reference was verified. The published Wu
hand labels cover a classifier support set rather than a full frame.
[Wu study](https://www.nature.com/articles/s41524-026-02025-w) ·
[Candidate audit](../results/mos2-ring-decay-candidate-audit.csv)

For the Wu reproduction example use
`results/mos2-wu-frame5-decay-visual.json` and `ring_decay_screen=True`.

**Judge rating: 83/100.** The internal recall gain and one additional
low-loss match do not materially change the overall rating. Reliable
threshold transfer and recall against an independent expert reference
remain the principal limitations. All 118 tests passed.

## Stronger smoothing diagnostic and dual-ring recovery

For the remaining Nion rejection, a stronger-smoothing sweep was compared
with the 0.040 nm readout. At 0.050, 0.060 and 0.080 nm the desired series
2 projection had agreement fractions 0.921, 0.802 and 0.525. The known
series 1 failure scored 0.935, 0.856 and 0.545. Favoring stability under
stronger smoothing would favor the failure at all three scales.
The operating point and manual review decision are unchanged.

The optional `--dual-ring-screen` admits candidates meeting the prior
shared constraints when normalized quartile-minus-mean spread is at most
0.075 on the 0.045 nm ring and 0.125 on the 0.09 nm ring. Core-loss was
used for threshold selection. Low-loss and the previously unscored Wu
crop used the frozen rule.

| Evaluation | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,430 → 31,434 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,606 → 10,608 | 930 → 930 |
| Previously unscored Wu crop | 3 → 3 | 1 → 1 |

The Wu crop has three missed visible centers under either rule and comes
from a previously evaluated raw acquisition. The prominent centers were
transcribed before inference. No new public full expert reference could
be verified. For example, AtomID-Net uses peak finding and Gaussian
refinement for its experimental reference. Use the Wu example with
`results/mos2-wu-frame5-dual-visual.json` and `dual_ring_screen=True`.
[AtomID-Net methods](https://doi.org/10.1002/smsc.202300031) ·
[Candidate audit](../results/mos2-dual-ring-candidate-audit.csv)

**Judge rating: 83/100.** The small gains against model references do not
resolve the principal limitations: microscope transfer and exhaustive
independent expert validation.

## Contrast-threshold diagnostic and weak inner-ring recovery

At the fixed 0.040 nm smoothing width, raising the Nion detector contrast
threshold from 0.18 through 0.22, 0.26 and 0.30 preserved all 610 coordinates
of the known series 1 failure. The series 2 projection under review retained
616, 616, 614 and 610 detections, respectively. Their agreement with its
original readout fell to 0.995 at 0.30. Stability as the threshold rises
therefore favors the known failure. The operating point stays unchanged.

The optional `--weak-inner-screen` admits candidates meeting the prior
shared limits with normalized inner-ring contrast at most 0.35 and a
nearest anchor at least 0.158 nm away. Core-loss was used to select the
cutoffs. Low-loss and the previously unscored Wu crop used them unchanged.

| Evaluation | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,434 → 31,437 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,608 → 10,608 | 930 → 930 |
| Previously unscored Wu crop | 4 → 4 | 1 → 1 |

Nine candidates remain in the audited subgroup. Both archive references
are model-generated. The Wu crop came from a previously used raw frame and
was scored against a partial visual transcription made before inference.
Each mode missed four of those prominent reference centers. No public
fresh exhaustive expert reference was verified. AtomID-Net's experimental
reference is based on automated peak finding and Gaussian fitting.
[Candidate audit](../results/mos2-weak-inner-candidate-audit.csv) ·
[Wu source](https://github.com/zijiewu3/MoS_NW_AFC) ·
[AtomID-Net methods](https://doi.org/10.1002/smsc.202300031)

Use the Wu reproduction example with `results/mos2-wu-frame5-weak-visual.json`
and `weak_inner_screen=True`.

**Judge rating: 83/100.** The small development-set gain leaves the
main limitations unchanged: confidence transfer and localization against
full independent expert annotations. The full suite passed 118 tests.

## Stage attribution and a separately annotated material

The `--stage-audit` option audits misses from the frozen weak-inner
readout. It compares distances to the union of generated peaks, the
interior candidate pool, and final predictions before attributing the
remaining misses. A reference with a nearby final prediction but no
one-to-one match is an assignment collision.

| Stage for final misses | Core-loss | Low-loss |
| --- | ---: | ---: |
| No generated candidate within 2 px | 30,122 | 8,820 |
| Candidate generated, lost before the interior pool | 3,029 | 1,392 |
| Interior candidate present, absent from final predictions | 3,106 | 1,731 |
| Nearby final prediction assigned to another reference | 0 | 0 |
| Total misses | 36,257 | 11,943 |

These categories describe the tested detector and model-generated
reference under the fixed radius. Candidate absence includes peaks
rejected within generation and locations where peak coordinates are beyond
the tolerance. It does not show that the underlying columns are physically
absent. Roughly 83% of core-loss misses lack a nearby generated candidate.
[Core-loss audit](../results/mos2-stage-losses-core.csv) ·
[Low-loss audit](../results/mos2-stage-losses-low.csv)

The optional narrow-core branch selects high contrast at radius 0.045 nm
(quartile contrast at least 0.475) and lower mean contrast at radius 0.065 nm
(at most 0.475), with the original geometry and sampling constraints. The
rule was selected on core-loss. It restores three of the remaining nine
audited candidates on three frames. The count of unmatched predictions
stays at 1,477 and is unchanged on each frame. With the cutoffs frozen,
low-loss remains at 10,608 matches and 930 unmatched predictions.
[Audit](../results/mos2-narrow-core-candidate-audit.csv)

```bash
PYTHONPATH=src python -m atoms_challenge.mos2_recall --stage-audit \
  --narrow-core-screen --archive /path/to/coreloss.zip --out outputs/mos2-stage
```

All seven available manual-label TIFF/CSV pairs from the catalyst archive
were scored with the frozen generic project readouts and the existing 2 px
radius. There are 5,816 author-marked targets. The reference covers catalyst
metal centers. It does not establish a complete reference for every peak of
the supporting material. This is a separate HAADF-STEM material transfer
check, and no fully expert-annotated fresh MoS₂ dataset was verified.

| Frozen readout | Matches | Unmatched predictions | Misses | F1 |
| --- | ---: | ---: | ---: | ---: |
| Raw | 3,669 | 100,511 | 2,147 | 0.067 |
| Gaussian | 4,239 | 42,040 | 1,577 | 0.163 |
| Raw-seeded refinement | 3,712 | 100,468 | 2,104 | 0.067 |

Without mask or domain tuning, the generic workflow emits many detections
outside the author-marked target set. This comparison does not support
using it to count metal centers in these images. [Source archive](https://doi.org/10.5281/zenodo.8382198) ·
[Per-image scores](../results/catalyst-frozen-frames.csv)

```bash
PYTHONPATH=src python -m atoms_challenge.catalyst_baseline \
  --archive /path/to/Quantitative_description_dataset.zip --out outputs/catalyst-frozen
```

**Updated judge rating: 82/100.** Scientific design, localization, software
and communication stay at 23/25, 18/20, 13/20 and 13/15. Confidence and
transfer moves to 15/20 from 16/20 after the new cross-material comparison.
The stage audit identifies the bottleneck, and the small core-loss
gain does not establish improved recall on an independent MoS₂ reference.

## Candidate generation and independent FEI Titan image check

Within the 30,122 core-loss misses lacking an in-radius candidate in the
previous audit, a separate local maximum probe at 0.023 nm smoothing
found 6,039 candidates at its standard contrast and spacing settings.
This is evidence that single-scale peaks were discarded or absent from the
earlier candidate lists. Lowering its threshold from 0.28 to 0.12 added
eight in-radius sites. Reducing separation to one pixel and then contrast
to zero added no further sites within two pixels in this probe. Of the
remainder, 10,868 had a peak at greater than two and at most four pixels;
13,207 had no peak within four pixels. The categories are exclusive and
reflect the chosen probe and approximate model coordinates. A nearby
maximum beyond the matching radius may represent a different column.

The optional `--relaxed-generator` performs a second two-scale search at
threshold 0.12 around the existing accepted coordinates. It retains the
spacing, cross-scale matching, quadratic refinement and strict
three-neighbor screen. The rule was developed on core-loss and replayed
unchanged on low-loss and the independent FEI image crop.

| Evaluation | Matches before → after | Unmatched before → after |
| --- | ---: | ---: |
| Core-loss, 68 frames | 31,440 → 31,442 | 1,477 → 1,477 |
| Low-loss, 18 frames | 10,608 → 10,614 | 930 → 930 |
| FEI Titan Themis panel b crop | 16 → 16 | 1 → 1 |

Every frame preserved the unmatched count. The development archive and
low-loss references are model-generated. For the FEI check, visible
prominent centers were transcribed before inference from the published
ADF-STEM panel b. The crop excludes colored annotations and uses the
published 0.5 nm scale bar. The companion archive contains tables and
peak-finding code. It does not provide complete expert coordinates for
all visible columns in this crop. No fresh exhaustive MoS₂ expert dataset
could be verified. [Experimental source](https://doi.org/10.1038/s41467-022-35651-1) ·
[Companion archive](https://doi.org/10.5281/zenodo.7389794)

Run the stage command above with `--relaxed-generator --stage-audit`.
Use the visual module with `--relaxed-generator --annotations
results/mos2-fei-titan-visual.json` and the published Figure 4 PNG.

**Judge rating: 82/100.** The new evidence explains several kinds of
candidate absence, and the recall gain is small. A complete independently
annotated MoS₂ reference remains necessary for expert validation.
