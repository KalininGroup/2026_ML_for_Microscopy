# v5 plan (written 2026-12-16, about 23:45 CST, before any v5 run)

Post-hoc, like v2–v4: designed after the v4 held-out results were seen. This file fixes
the new arms, the combinations, the rule that picks one, and the decision defaults
before any v5 number exists. Every candidate's held-out result will be reported,
whichever one is picked.

## Question

v4's error on a new specimen is mostly a bias shared by all seeds (4–5 pp between
specimens). Do a different encoder, a loss aimed at the area fraction, or combining the
pretrained arms cut that bias enough to accept more regions, or certify tighter
tolerances, without wrong stops?

## New measurement arms (5 seeds each, same folds, seeds, 1500 iterations as v4)

| Arm | Encoder | Shift pack | Area-fraction term | Compare with |
|---|---|---|---|---|
| D | MicroNet ResNet-50 (as C) | yes | w = 2 | C |
| E | DINOv2 ViT-B/14, self-supervised (`v5_models.py`) | yes | no | C (encoder only) |
| F | ImageNet→MicroNet ResNet-50 (as B) | no | w = 2 | B |

- **E stands in for an SEM foundation model.** The mixture-of-experts SEM model of
  Ahmed et al. (arXiv 2604.05960, ViT-MAE-Large + MoE) has no public weights or code.
  DINOv2 ViT-B/14 (Apache-2.0) is the closest public self-supervised transformer. Only
  the encoder changes relative to C: same decoder blocks and widths, fed by a simple
  feature pyramid from transformer blocks 3, 6, 9, 12; learning rates 1e-4 (pretrained)
  and 1e-3 (new); patch embedding initialised from the RGB filters as v4's first conv.
- **Area-fraction term (D, F).** Loss = BCE + Dice + w · mean over the batch of
  |mean(p) − mean(y)| on each training crop (soft predicted fraction against the label's
  fraction), w = 2, fixed now: a 5 pp crop error adds 0.1, about the Dice term late in
  training. The region's fraction is the mean of its crop fractions, so the crop-level
  L1 bounds the region-level error; a full-region pass per step would cost 4×.
- All arms also measure the held-out specimen on the other microscopes
  (`--test-extras`, as in `V4_INSTRUMENT_PLAN.md`).
- B and C are the reruns made for `V4_INSTRUMENT_PLAN.md` (`inst_v4B_s*`, `inst_v4C_s*`):
  the v4 configuration exactly, and they measured the other microscopes too.

## Candidates (CPU, no further training)

1. Single arms: B, C, D, E, F (5-model ensembles).
2. pool(B, C), pool(D, F), pool(B, C, D, E, F): the models of several arms as one
   ensemble. Its spread u then includes the disagreement between arms, so whether that
   disagreement flags bad measurements beyond seed spread is tested directly.
3. switch: for each view set, the single arm with the lowest training score for that
   view set, chosen per outer fold (for example B for BSE low alone and C once SE low is
   bought, if the training rows say so). Its training score is cross-validated inside
   the training rows: the arm is chosen on one training specimen's rows and scored on
   the other's, so it is not favoured by having picked the minimum.

## Selection rule (training rows only, per outer fold)

For each outer fold and candidate: mean |ensemble fraction − reference| in pp over that
fold's `cross_specimen` rows of `crossfit_training.csv` (a model trained on one training
specimen measuring the other; every view set). The lowest score is that fold's model;
ties within 0.05 pp go to the candidate with fewer models. Choosing per fold uses only
that fold's two training specimens. (v4 averaged over all folds' training rows, which
lets a fold's held-out specimen appear as a training target of another fold.)

## Decision layer

`decision_v4.py` unchanged: error model fitted on the chosen candidate's training rows of
the fold, S_TAU 4, A/W 0.2 (accept if P(within tolerance) ≥ 0.8), U_MIN 0.5, exact DP over
the 8 view subsets, λ = 0.01 as the headline.

## Reporting

1. Fixed view sets (BSE low; BSE low + SE low; all four), MAE for every candidate,
   including switch against "always B" and "always C".
2. Area-fraction term: MAE and IoU, D against C and F against B, as-cast specimen
   reported separately.
3. Stop rule at 5, 7.5 and 10 pp for every candidate: accepted out of 12, wrong stops
   (count and share of accepted), MAE of accepted, cost. Spearman of u against error.
4. Value of the planner: the chosen rule against v4's rule and against random
   targeting at the same cost: the chosen rule's final view sets are dealt to the 12
   regions at random (2,000 draws), so the total cost and the mix of views are identical
   and only which region gets which views is random; accept if P(within tolerance) ≥ 0.8
   under the same error model. (Uniform random view sets with rejection above the
   budget are infeasible: three of the four extra-view subsets contain a 26× view.)
5. Exploratory, descriptive only: SE-low benefit by etchant and by Detail/Overview on
   training rows, and by microscope and voltage on the instrument test.
6. The instrument test of `V4_INSTRUMENT_PLAN.md` for the chosen candidate.

## Kill rules

- If the smoke test (30 iterations, arms D and E) is not running by 01:30 CST, v5 is
  dropped.
- An arm whose five seeds have not finished by 07:00 CST is left out of every
  candidate, not reported on partial seeds.
- No threshold, prior, λ, weight or rule above changes after the first v5 result.

## Disclosure before commit

`combine_v5.py` was tested on the original v4 runs (arm A standing in for a v5 arm)
before this file was committed. That test printed held-out numbers for pool(B, C) and
switch built from the v4 runs. Nothing above was changed after that test.

## Amendment (2026-12-17 ~00:10 CST, after the instrument test of B and C, before any v5 result)

The instrument test (`V4_INSTRUMENT_PLAN.md`) failed for arm C: on new microscopes 11 of
47 accepted groups were more than 10 pp off. The worst ones share one mechanism: with
BSE low alone on an unfamiliar microscope, all five seeds agree on an all-or-nothing
mask (about 99 % carbide on the Zeiss Gemini, 0 % on the VEGA3), so the seed spread is at
its floor and the rule accepts. Added, and reported **next to** the planned results, not
instead of them:

- **Plausibility guard.** An accepted estimate below 2 % or above 98 % carbide is turned
  into an abstention. No region of this alloy is free of carbide or all carbide (the 12
  references span 19–62 %), so such an estimate is a failed segmentation. The thresholds
  are physical, not fitted. Because it was designed after seeing the instrument test,
  the guard is post-hoc for that test; the selected candidate is chosen without it.
- Code test of the guard: `combine_v5.py` was run on the B and C reruns. That run also
  wrote pool(B, C) and switch results to disk; only arm C's instrument numbers were
  displayed (10 pp: 47 accepted, 11 wrong without the guard; 41 and 5 with it), and the
  output was deleted unread.
