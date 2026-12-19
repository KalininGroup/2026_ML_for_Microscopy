---
id: T013
title: Combiner trained on copies, without the GT (FIB-SEM first, then 3D)
owner: max
status: done
branch: max/T013-combiner
depends: [T011, T015]
---

## Goal
Turn the quality features into one score per prediction. Weights may change from one prediction to the next with
the context (object size, contrast, dataset), and features may act together. The weights are learned from copies of
our own predictions (T015), never from the ground truth (GT) or `key.csv`. FIB-SEM comes first: it is scored on a
hidden set of 169 images, so the method must run as a script on unlabeled images. Old id C9.

Design: `notes/max_combining_draft.md` (copied from the T011 worktree, uncommitted; this copy is the one to keep
up to date).

## Done when
- `src/hack/common/combine.py`: fit on a copies table (see the draft for its layout) and score one feature row.
  `HistGradientBoostingClassifier`, shallow, `monotonic_cst=+1` on quality features, none on `ctx_` columns; NaN
  passed through (a feature that does not apply). The fitted model is saved and frozen.
- Checks: folds held out by `group` (every copy of a prediction stays in its prediction's fold), leave one copy kind
  or damage out, partial dependence plot per feature, and the same with equal weights (sam's `geomean`) for
  comparison.
- Cross-check: feature weights from how the features agree with one another, with no copies (spectral meta-learner
  or similar).
- `scripts/combine_scores.py` writes `scores.parquet` (CONTRACTS.md, method `combiner`) and, for FIB-SEM, the picked
  slot per image (highest score).
- `key.csv` and `scripts/evaluate.py` are run once at the end, only after max says so. Nothing is tuned after it.

## Notes
- Until T015 delivers copies, build against the 3D tables (`scripts/cryoet_features.py`, `placenta_features.py`,
  `placenta_damage_test.py` on main) and a small fake table in the draft layout. Results go to
  `$RESULTS_DIR/max/...` (shared folder, see CLAUDE.local.md).
- FIB-SEM features come from T011: `hack.features.fibsem_features.features(image, label, pixel_nm) -> dict`, pushed on
  max/T011-fibsem-rules and already in this branch (be6b82a). The full table is in $RESULTS_DIR/max/fibsem/features.parquet.
- `combine.py` is in common/: sam will use it for T010 weights in the morning. Keep its interface small and announce it.
- Old plan (picker trained on the key, compared with sam's random forest at 82%) is dropped: sam's 82% is only a
  reference, his forest was trained on the key.

## Progress (2026-12-16, max)
- Done: `src/hack/common/combine.py`, `src/hack/common/combine_checks.py`, `tests/test_combine.py` (8 tests on a fake
  table with known answers: monotone, NaN, save/load, context-dependent weight found, noise feature flat),
  `scripts/combine_scores.py` (`fit` / `score`), notebook `notebooks/max/07_combiner.py`.
- Equal weights: sam's log geomean does not fit FIB-SEM (features are penalties <= 0), so the baseline is
  `EqualRank` (mean percentile of each feature among the originals).
- Ran end to end on a scratch table only (60 images, label damages, group = image, no nuisance copies:
  `$RESULTS_DIR/max/scratch/`). Not results. It already shows the risk the checks are for: trained without a
  damage, the score misses it (blob of vacuum in lamella 0.99 -> 0.56, lamella grown into vacuum 0.85 -> 0.50),
  removed cracks are not caught even when seen (0.50), and the score is almost a step on `crack_outside_share`.
  Spectral weights disagree with the trained importances (rho -0.21).
- Next: T015's `fibsem_copies.parquet` (look-alike groups, image nuisances, misregistration, wrong image), then
  `fit` into `$RESULTS_DIR/max/combiner/fibsem/`, freeze, `score`. Key once, after max says so.

## Closed (2026-12-17, max)
Done: combiner, checks, frozen depth-2 models for the three datasets on the T015 copies, scores and FIB-SEM picks
(release results-2026-12-17; results in notes/max_T013_review.md and notes/walkthrough.html). The key has not been run.
What is left moves on:
- backup submission with the depth-2 model and sam's equal weights: T025;
- missing features: T027 (merged and removed vesicles), T029 (missing cracks); copies v2 and exam damages: T031;
- depth 3, comparison of all variants, selection rule written before the key, then the key once: T033.
