---
id: T007
title: Skeleton for the 3D ranking: ROI loader, feature table, evaluation
owner: max
status: done
branch: max/T007-skeleton
depends: []
---

## Goal
A minimal end-to-end pipeline that sam can build on: load one ROI (image, predictions, GT when there is one),
compute per-prediction features into one table, and score any ranking against the ground truth.

## Done when
- `src/hack/common/roi.py` has `load_roi(...)`, which returns the image, the predictions and the GT (if any) of one ROI, loading volumes one at a time through `hack.common.io.read_tiff`.
- `scripts/compute_features.py` writes `features.parquet` (one row per prediction) under `paths.results(...)`.
- `scripts/evaluate.py` reports, for each GT volume, Spearman rho and whether the top-1 pick is correct, judged by both Dice and object F1.
- Each script runs end to end on at least one cryo-ET tomogram with `uv run`.

## Notes
- Next after this: C7 structure features, then FIB-SEM C8/C9 from sam's RF notes.
- `common/roi.py` is a shared file: tell sam before it is merged.
- Pushed as PR #2 (2026-12-16), waiting for sam's review.
