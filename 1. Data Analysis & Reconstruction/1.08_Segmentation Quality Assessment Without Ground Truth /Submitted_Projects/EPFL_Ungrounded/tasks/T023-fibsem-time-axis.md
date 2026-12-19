---
id: T023
title: "FIB-SEM time axis: order the repeat images of a lamella, milling context for cracks"
owner: max
status: dropped
branch: max/T023-fibsem-time-axis
depends: [T011]
---

## Goal
131 of the 169 images fall into 36 look-alike groups: repeat SEM images of the same lamella during polishing.
Within a group, put the images in time order from the images alone (a lamella only gets thinner, a crack only
grows), and see whether that context helps to judge cracks: a crack visible in a later image should already show
as a faint line in the earlier ones. Proposed, exploratory; not started.

## Done when
- First step: the question to the organisers (below) is sent, and the answer saved in docs/ORGANISER_ANSWERS.md.
- A time order within each look-alike group, from the images only, with a check by eye on a few groups.
- A note on whether the image sequence adds evidence for cracks beyond what one image gives (T011 checks 5-6).

## Notes
- Images only. Comparing a label with the labels of other images is agreement across images, and matching slots
  across repeat exposures is ruled out (T011 notes, notebook 01): close to a shortcut.
- Ask the organisers first whether the hidden test set holds new exposures of the same lamellae. If not, this
  cannot be used for the score, only for the write-up.
- Some repeats look almost identical (img_0002, img_0086), so the time steps may be small.

## Dropped (2026-12-17, at the freeze)
The first step was the question to the organisers: does the hidden test set hold new exposures of the same lamellae?
It was not in the email we sent them (docs/ORGANISER_ANSWERS.md), so it was never asked, and without the answer the
time axis could only serve the write-up. Not started; no code. Worktree removed at the freeze.
