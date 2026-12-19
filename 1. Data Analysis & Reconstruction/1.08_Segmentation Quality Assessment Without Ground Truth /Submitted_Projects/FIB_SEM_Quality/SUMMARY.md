# Segmentation quality assessment without ground truth

**Challenge 1.8 · Machine Learning for Microscopy Hackathon 3**

## The problem

Automated 3D segmentation is cheap. Checking it costs expert time, and at the
scale microscopy now runs nobody can look at everything. The challenge asks
for quality assessment without expert annotation, a ranking of each image's
candidate segmentations, a map of where a segmentation is probably wrong, and
a rule for deciding which data an expert opens first.

## The method, frozen before any data was scored

Each candidate segmentation gets one scalar `Q` in [0, 1], higher is better,
built only from the image and the candidate mask. Four components, equal
weight, each sign fixed in writing beforehand (team log, 19:33):

- **`bge` boundary gradient evidence.** A boundary an expert would draw sits
  on an intensity edge: mean rank of the image gradient under the boundary.
- **`cnr` class contrast.** The fraction of intensity variance the labels
  account for.
- **`rca` reverse classification.** Train a cheap pixel classifier on the
  candidate mask as if it were truth, test it on spatially held-out tiles of
  the same image. A mask the image cannot explain is not learnable.
- **`shp` shape and topology.** Object sizes, fragmentation and boundary
  smoothness against absolute priors.

The per-tile version of `bge` and the reverse-classifier's disagreement give
the **suspicion map**; the image-level `Q` gives the **review priority**.
Consensus agreement with the other candidates is reported but was fixed
**outside** `Q`: three of four candidates are model outputs, so a consensus
can be their shared error. `key.csv` is the held-out oracle, opened once at
20:29 to score the frozen method; no component, weight or threshold was chosen
with it and nothing was changed afterwards.

## Isomorphic source

Reverse classification accuracy (Valindria et al., arXiv:1702.03407, 2017;
accepted to IEEE Trans. Med. Imaging 2017) is the canonical no-ground-truth
quality predictor. Their reverse classifier is trained on the candidate mask
and tested against **reference images that have ground truth**. There is no
labelled atlas here, so the test set is held-out tiles of the same image: a
weaker test of a different thing, named after their idea rather than claimed
to be it.

## Result on the real data: the combined score failed

All 169 FIB-SEM images, 676 candidate masks of 1024 x 1536, zero flagged and
zero failed (`results/real_scores.csv`, `results/real_eval.json`). Chance
top-1 is 0.250; its standard error at n = 169 is 0.033.

| score | top-1 | z vs chance | pairwise | mean rank of proofread |
|---|---|---|---|---|
| **`Q`, the frozen method** | **0.219** | **-0.9** | 0.529 | 2.41 of 4 |
| `cnr` class contrast alone | 0.426 | +5.3 | 0.633 | 2.10 |
| `rca` reverse classification alone | 0.396 | +4.4 | 0.653 | 2.04 |
| `shp` shape and topology alone | 0.266 | +0.5 | 0.568 | 2.30 |
| `bge` boundary evidence alone | 0.219 | -0.9 | 0.515 | 2.46 |
| consensus agreement | 0.278 | +0.8 | 0.572 | 2.28 |
| always slot A, key-derived, not a method | 0.349 | +3.0 | n/a | n/a |

The frozen score sits below chance. Two of its four components are far above
it. The pre-registered rule was that a real top-1 below 0.250 is reported as a
failure with no sign flip, no swapped primary and no retuned weights. That is
what is reported.

**Why it failed, measured not guessed**
(`results/real_component_spread.json`). On the real data the four candidates
of an image are nearly the same mask: median consensus Dice 0.987. Each
component therefore varies far more between images than between the candidates
it has to separate. The ratio of within-image to between-image spread is 0.01
for `cnr`, 0.11 for `rca`, 0.31 for `bge`, 0.77 for `shp`. On the planted data
the same ratios run 1.47 to 1.99. Averaging four raw components that each
mostly encode *which image this is* gives a number that ranks images, not
candidates.

**Review triage still works, weakly** (`results/real_eval.json`). Spearman of
the mean model `Q` against the mean Dice-to-proofread is +0.246, n = 169.
Reviewing the 42 lowest-scoring images of 169 finds 16 of the 42 worst, a
recall of 0.381 against 0.249 at random.

**Correlation with agreement-based quality.** Spearman of `Q` against
Dice-to-proofread over the 507 model candidates is +0.264; `shp` reaches
+0.564 and `cnr` is slightly negative at -0.102. Consensus reaches +0.870, but
that is inflated by construction: a model candidate's consensus averages its
Dice to three other masks, one of which **is** the proofread mask. It is not
an independent grading result.

## The controls, run before the real data was touched

Simulated images with planted truth from `src/make_planted.py`
(`results/planted_battery.json`).

- **Monotonicity.** Six degradation families (dilate, erode, jitter, shift,
  false objects, class confusion) at five known amounts, n = 15 per family.
  Spearman of `Q` with degradation level: -0.956 to -0.982 on all six.
- **Recovery.** Four-candidate trials: easy tier 40/40 top-1; hard tier 22/40
  = 0.550 with pairwise 100/120. An independent re-draw from another seed
  gives 24/40 and 102/120 (`results/seed2/`).
- **Fails loudly.** Empty, constant, uniform-noise, shape-mismatched and
  non-finite inputs are each named and refused, 6 of 6; a clean twin in the
  same run is scored silently.
- **Nulls and fail-ability.** A duplicated candidate gets an identical `Q`
  (|dQ| = 0). Permuting the slot letters leaves the set of scores unchanged
  exactly, so the score cannot exploit slot position. The P1 and P2 criteria
  fire on both a constant scorer and a sign-flipped one, and the comparator,
  given a deliberately shuffled key, drops from 1.000 to 0.350.

Every control passed and the method still failed on real data. That is the
most useful thing in this entry: a control battery built on plausible
synthetic degradations does not establish that a no-reference score transfers
to real candidate masks that are nearly identical: each model candidate matches
the proofread mask at a median Dice of 0.9873 (n = 507 candidates, 169 images),
and the three models of an image differ by a median of 0.0104 in that Dice
(`results/real_candidate_agreement.json`).

## Hypotheses for the held-back set, measured after the key was opened

These are **not** results (`results/real_variants.csv`). They have no held-out
evidence behind them.

| variant | top-1 | z |
|---|---|---|
| within-image rank normalisation, then equal weights | 0.361 | +3.3 |
| the same without `shp` | 0.402 | +4.6 |
| `cnr` + `rca`, rank-normalised | 0.450 | +6.0 |

The first row is what the written plan of 19:33 specified, "a mean of
rank-normalised components". The code averaged raw values instead. The
mismatch was found and logged at 20:14, before the key was opened, but these
numbers were measured after it, so they sit here and not above. Rank
normalisation within an image is the obvious fix to the failure diagnosed
above, and the organisers' held-back 169 images are the place to test it.

## Limits

1. The combined score does not work on this data and is reported as such.
   Only `cnr` and `rca` separate from chance, at +5.3 and +4.4 standard errors.
2. The method is 2D. The cryoET and synchrotron-CT datasets were not touched.
3. The planted degradations are mine, and the transfer failure shows they did
   not represent how these three models actually differ.
4. `key.csv` was also opened at 19:30 to count how often each slot holds the
   proofread mask (A 59, B 35, C 34, D 41 of 169); the contact is logged. It
   forced one rule, that the score be slot-blind, which is tested, and gives
   the "always pick slot A" baseline of 0.349. It entered no component, weight
   or threshold.
