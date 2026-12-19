# v4 plan (written 2026-12-16, 19:00 CST, before any v4 run)

Post-hoc, like v2 and v3: designed after their held-out results were seen. This file
fixes the arms, the rule that picks one, and the decision-layer defaults before any v4
number exists. Every arm's held-out result will be reported, whichever one is picked.

## Question

v2's errors come from specimen shift with 8 labelled regions per fold, and more images of
the same regions did not help (v3). Does an encoder pretrained on 110k microscopy images
(MicroNet) cut the cross-specimen error, and does a calibrated decision layer then accept
regions without wrong stops?

## Measurement arms (code: `v4_encoders.py`, `evaluate_v3.py --arch/--weights/--shift`)

Everything not listed is v2 unchanged: 8-channel input, half resolution, view dropout,
v2 augmentation incl. BSE inversion, BCE + Dice, 1500 iterations, batch 8, crop 256,
4-flip TTA, the same calibration rows, bound and stop rule, starter crops only.

| Arm | Encoder | Weights | Shift pack |
|---|---|---|---|
| A | ResNet-50 U-Net | MicroNet (`jstuckner/microscopy-resnet50-micronet`, MIT) | no |
| B | ResNet-50 U-Net | ImageNet → MicroNet (`…-resnet50-imagenet-micronet`, MIT) | no |
| C | ResNet-50 U-Net | as A | yes |

- Learning rates: 1e-4 for the pretrained encoder, 1e-3 for the new first conv and the
  decoder (AdamW, one-cycle, weight decay 1e-4).
- First conv: the RGB filters are summed into one grey filter, given to each view
  channel at half weight; the four flag channels start at zero.
- Shift pack (arm C): RandConv on each present view (p = 0.5, k in {1, 3, 5, 7}, blend
  a ~ U(0, 1)) and a scale augmentation (square window of log-uniform side 0.5–2× the
  crop, capped by the region, resized to the crop), standing in for the 5.4× ratio between
  Detail and Overview magnification. Hole filling, listed in the research notes, is
  dropped: it could fill matrix enclosed by the carbide network and cannot be checked
  in time.
- Seeds 0–4 per arm, same seed scheme as v3 (100 s + {1, 2, 0}).

## Selection rule (training data only)

For each candidate (v2 from the five GPU seeds in `results_v3/runs/v2_s*`, A, B, C):
mean |fraction − reference| in pp over all `cross_specimen` rows of
`crossfit_training.csv` (every outer fold, view set and seed). These rows only use the
two training specimens of each outer fold. The candidate with the lowest value is the
recommended measurement model. Held-out (outer-fold) numbers play no part in the choice.

## Decision layer (on the chosen model's 5-seed ensemble; CPU, after the runs)

Defaults fixed now; sensitivity tables reported, never tuned on held-out folds.

1. Specimen-aware error model: e = b_specimen + σ_viewset · u · ε, with u the ensemble SD
   of the fraction, b ~ N(0, τ²), τ ~ HalfNormal(s_τ = 4 pp), ε ~ Student-t (4 df),
   fitted on training cross-fit rows. Accept when P(|e| ≤ tolerance) ≥ 1 − A/W with
   A/W = 0.2. Sensitivity: s_τ ∈ {2, 4, 8} pp.
2. Exact dynamic program over the 8 view subsets (BSE low always held) instead of the
   greedy order: terminal loss min(W·(1 − p_good), A), cost weight λ on a grid, reported
   as a cost–accuracy curve.
3. Specimen-level conformal bound (one score per calibration specimen) and conformal
   selection (Benjamini–Hochberg on p-values for "error > tolerance", q = 0.2), reported
   next to the model-based rule.

## Controls and reporting

- Training mean quoted as the starter's 14.26 pp (full-resolution labels).
- Equal-budget random upgrades at partial budgets, seeds 0–19: SE low added to k of 4
  regions per fold (k = 1, 2, 3), and the starter's BSE high on 2 of 4. The earlier random
  control shuffled all-four-view plans and was degenerate (all seeds identical).
- Risk–coverage curves at 5, 7.5 and 10 pp with oracle and random orderings.

## Kill rules

- If the smoke test is not running by 22:30 CST on 16 Dec, v4 is dropped.
- If the five seeds of an arm have not finished by 11:00 CST on 17 Dec, that arm is left
  out rather than reported on partial seeds.
- The decision layer is frozen at 13:00 CST on 17 Dec.

## Amendments (same evening, before any v4 result existed)

Both were made while building the decision layer on the existing v2 five-seed
ensemble (`results_v4/decision_v2_ensemble/`), whose held-out numbers were already known.

- Error model noise is Gaussian, not Student-t: with Gaussian noise the specimen bias
  integrates out exactly, so the posterior over (tau, s) is computed without
  approximation.
- Dynamic program: the first version predicted the seed SD after buying a view by the
  median training ratio, so buying a view never looked worthwhile and the rule abstained
  at once everywhere. The run version averages the expected loss over the training
  regions' ratios (as the research notes proposed). Defaults (s_tau, A/W, lambda grid,
  q) are unchanged.
- The equal-budget controls (`controls_v4.py`) were also run on the v2 ensemble.
