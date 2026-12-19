# E3 (reliability check): choices fixed before the first run on challenge data

Written 2026-12-14 23:40 EST (2026-12-15 04:40 UTC). `results/e3` did not exist. PREREGISTRATION.md section 7 leaves these points open; they were fixed in the build brief before any E3 number was seen. Already seen at this time: E1, the seed spread, E2 (fusion), the inner cross-fitted errors, and the looks listed in logs/proposed_deviations.md and results/other_sem.

- States scored: `bse_low`; `bse_low+se_low`; `bse_low+se_low+bse_high` (the preregistered order). The BSE-only state is run only if proposal P1 is approved.
- Target: absolute error (pp) of the fused estimate at the state.
- Form: ridge only (the "one score with a threshold" alternative is not used), with the starter QualityGate algebra.
- Selectable features: uncertain share, threshold sensitivity, boundary length, Soft Dice Confidence, test-time spread, |f_BSE - f_SE|, share of differing pixels. The starter's three features are comparison only, never selectable.
- Candidates: every single feature and every pair. Selection by leave-one-region-out error on the fold's 8 cross-fitted regions.
- Fallbacks: with one detector, the constant (mean cross-fitted error) unless a candidate is strictly better; with both detectors, |f_BSE - f_SE| alone unless a candidate is strictly better. Ties: fewer features, then a fixed order.
- Map features use the fused map; where fusion fell back to the mean of fractions, the mean of the feature over the per-view maps.
- Test-time spread: std of the 8 cached member fractions, averaged over the state's views.
- Soft Dice Confidence: 2*sum(p*y)/sum(p+y), y = 1[p > 0.5], 0 for an empty denominator.
- H4 comparison: |f_BSE - f_SE| alone against the starter's three features, both fitted per fold on the same 8 regions; measured by mean |predicted - actual error| and rank correlation on the 12 held-out regions.
- Primary: outer seed 0. Secondary: the same seed-0-fitted models applied to outer seeds 1 and 2.

## Addendum, 2026-12-15 00:37 EST (2026-12-15 05:37 UTC) (still before the first E3 run; `results/e3` did not exist)

An independent read-only audit of the E3 code found no leakage and no wrong number, and asked for these points to be written down:

- Boundary length is the number of 4-neighbour pixel pairs with different mask values divided by the number of pixels of the crop (boundary per image area), not per predicted carbide area. Every crop is 1024 x 1024, so this is a fixed multiple of the boundary-pair count.
- The leave-one-out score of a chosen model is the minimum over 15 candidates (one detector) or 28 (both detectors) on 8 points. It is a selection score and optimistic; it is not evidence that the model works. In simulation with pure-noise features, a feature model beats the constant in about 4 of 5 folds.
- Within one state, regions fused pixel-wise and regions that fell back to the mean of fractions have map features that are not strictly comparable. The mode counts are reported.
- For ranking, the within-fold rank correlation is the number to read; the pooled value mixes fold-level offsets.
- Hardening added before the run, no change to any definition: held-out labels can only be read through the guarded accessor in the scoring phase; the pre-scoring predictions are kept in their own file with SHA-256 hashes printed before scoring; a non-finite feature raises instead of predicting zero error.

## Addendum, 2026-12-15 00:46 EST (2026-12-15 05:46 UTC) (still before the first E3 run)

Deviation D1 (BSE-only arm) was approved, so the single E3 run scores four states: `bse_low`; `bse_low+se_low`; `bse_low+se_low+bse_high`; and `bse_low+bse_high` (for D1). Each state is selected and fitted independently, so the fourth state does not change the other three. This replaces the earlier line "The BSE-only state is run only if proposal P1 is approved".
