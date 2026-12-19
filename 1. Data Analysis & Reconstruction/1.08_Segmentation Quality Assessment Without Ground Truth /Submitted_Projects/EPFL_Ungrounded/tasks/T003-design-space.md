---
id: T003
title: Design space, object-level tests, ranking CSV writer, 3D handoff
owner: max
status: done
branch: max/T003-design-space
depends: [T001]
---

## Goal
Map the ways to score a segmentation without ground truth, test the main ones on the cryo-ET and placenta volumes
that have ground truth, and hand the 3D side over to sam.

## Done when
- `notebooks/max/04_design_space`, `04b`, `04d_object_level`, `04f_continuity` run; findings in `04e_evening_discussion.md`.
- `scripts/write_ranking_csv.py` writes the ranking CSVs from a scores table.
- `docs/HANDOFF_3D.md` written for sam.

## Notes
- Task file written after the fact. Merged into main in c44868d.
