---
id: T025
title: "Backup submission: one tool that writes the four deliverables, as a proof of concept"
owner: max
status: done
branch: max/T025-backup-submission
depends: [T010, T013]
---

## Goal
A complete hand-in made only from methods that exist today, so there is always something to submit while T027-T037
try to improve it. It is presented as a proof of concept: two methods per dataset, side by side, each with its
strengths and limits, and what a deeper model would need. Size: M (was S).

## Done when
- `scripts/deliverables.py` runs on our datasets and writes the four deliverables the organisers asked for to
  `$RESULTS_DIR/max/submission/backup/` (never in git):
  1. a quality score for every prediction (`1_assessment/`);
  2. a ranking of the predictions of each tomogram or ROI, both CSV layouts, and the FIB-SEM picks (`2_ranking/`);
  3. feature tables, maps of likely wrong regions, and their region lists (`3_quality/`);
  4. a review order of volumes or images with its reasons, and the regions to look at first (`4_review/`).
- Methods: cryo-ET and placenta `geomean` (T010, placenta = edge alone; default) and `combiner` (T013 depth 2, v1
  copies); FIB-SEM `combiner` (default) and `equal_rank`. The combiners are copied once into `models/`.
- `notes/max_poc.md`, one page, copied into the output as `POC.md`: each method with its strengths and limits
  (numbers from held-out copies only), and what deepening needs.
- No key and no GT anywhere: not to run, not to estimate, not to choose. The key run is done once, in T033.

## Notes
- The features come from the same code that made the training copies (`make_copies.py` adapters for 3D,
  `fibsem_features.run` for FIB-SEM). The `geomean` of the tool equals sam's `results/sam/global_score/scores.parquet`
  exactly, and the combiner scores and FIB-SEM picks equal `combiner/<dataset>/`.
- `write_ranking_csv.py` refuses to write unless every prediction file is covered exactly once; the tool goes
  through it.
- 3D maps: small fragments and small holes only (below 500 voxels for cryo-ET, 1000 for placenta), for the top
  prediction of each ROI. Larger holes are left out (placenta blood spaces). Full 3D maps are T035.
- `scripts/fibsem_errormaps.py` `run()` takes an optional output folder (default unchanged).
- The CSV layout (per ROI or per dataset) is still not confirmed by the organisers: both are written.
- `RESULTS_DIR` must be set in the shell (a `setx` made after the shell started is not seen); otherwise results
  go to `<worktree>/results`.
