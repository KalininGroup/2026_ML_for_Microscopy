---
id: T006
title: "Cryo-ET membrane contrast: does the label lie on dark wall?"
owner: sam
status: done
branch: sam/T010-combine-3d
depends: [T007]
---

## Goal
Score one cryo-ET prediction from the image, without ground truth (GT) and without the other predictions: is there dark
membrane under the label, with a lighter inside and outside? Old id C6, cryo-ET part.

The split with T008: T006 is the contrast of the image under the label. T008 is everything that needs the fitted shape:
where the wall should be, how thick it is, and which vesicles are missing.

## Done when
- `src/hack/features/cryoet_wall.py` holds the feature; `scripts/cryoet_features.py` computes it for all 47 tomograms
  without reading GT.

## Result
**`precision`**: how much of the label lies on dark wall. It is one of the four cryo-ET features of the score in T010.
- The image is first normalised slice by slice (local mean and local spread), so darker than around is negative.
- The contrast is put on a scale where the average wall centre is 1 and the average surroundings are 0. This scale is read
  along the circles fitted in T008, and `completeness` (T008) uses it too.

Explained and illustrated in `notebooks/sam/06_cryoet_wall_profile`.

## Notes
Moved from T010 on 2026-12-16, with the findings of notebook 06 that explain it.

- **The wall is clear only in averages**: over all vesicles it is a dark dip about 5 voxels wide, light on both sides.
  A single ray is too noisy.
- **Plain contrast under the label cannot rank the predictions**: the profile is nearly the same for all of them, GT
  included. What counts is how much of the label is off the wall.
- **What it sees** (CryoET024, normalised image, GT wall at about -0.79): added voxels are not dark (about 0), so they
  lower the precision. This is also the only feature that catches merged vesicles, which often fail the circle fit.
- **What it does not see**: peeled rims are half background (about -0.5), so losing them changes little. Lost arcs and
  lost vesicles are not its job: see `completeness`, `thickness` and `vesicle_recall` in T008.
- **Limit**: the scale comes from the prediction's own label, so a bad label can shift its own reference.
