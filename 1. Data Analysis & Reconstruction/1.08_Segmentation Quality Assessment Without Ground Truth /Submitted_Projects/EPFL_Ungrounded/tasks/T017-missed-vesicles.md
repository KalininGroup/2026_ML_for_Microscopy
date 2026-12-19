---
id: T017
title: "Missed vesicles: search the image with the shell model"
owner: max
status: dropped
branch: max/T017-missed-vesicles
depends: [T008]
---

## Dropped (2026-12-16)
Outside the main scope: the task is to score the predictions, and finding vesicles that they miss was only meant for
the write-up. The ring search already done (`notebooks/sam/07_cryoet_lost_vesicles`) stays in use as `vesicle_recall`
in the global score (T010).

## Goal
Find vesicles that a prediction, or every prediction, misses. For the write-up: the ground truth itself misses
vesicles, so this cannot raise the score. Old id C5.

## Done when
- Candidate vesicle positions found in the image; per prediction, the share of candidates it covers.
- On the 5 ground-truth tomograms, candidates cover most ground-truth vesicles, and coverage tracks recall.

## Notes
- Hardest task; the images are noisy. Can start with a simple ring template on the averaged predictions.
- Only if time is left after T013.
