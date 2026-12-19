---
id: T009
title: "Structure features: components, fragments, holes, foreground fraction"
owner: max
status: done
branch: max/T009-structure-features
depends: [T007]
---

## Goal
Cheap structure checks that work on every dataset (3D and FIB-SEM 2D): number of components, small fragments,
holes, foreground fraction. Each one scores a prediction from its own mask, without the ground truth and without
the other predictions. Old id C7.

## Done when
- The features live in `src/hack/features/structure.py` and work on 2D and 3D masks; `compute_features.py` uses them.
- They are computed on every ROI and described without the ground truth: what they find, whether they only measure
  size, what their error map shows over the image (`notebooks/max/05_structure_features`).
- An error map of small fragments and holes for one prediction.
- A short note of where they fit next to the image scores, with the ground truth only as a last check.

## Notes
- 2026-12-16: `agreement` (mean Dice with the other predictions) is removed from `compute_features.py` and the
  notebook: the organisers do not want the predictions combined. `evaluate.py` now says it is a last check, not
  something to tune on.
- T013 reuses these features on FIB-SEM.

## Results (2026-12-16)
Code: `src/hack/features/structure.py` (`structure_features`, `class_structure_features` for multi-class 2D labels,
`fragment_map`), used by `scripts/compute_features.py` (all 67 ROIs: `results/<user>/features/features.parquet`,
about 40 min, mostly placenta); `scripts/fragment_map.py` writes one error map as TIFF and PNG. Fragment threshold:
500 voxels (cryo-ET), 1000 (placenta), 50 pixels (FIB-SEM).

What they show, without the ground truth (notebook 05, sections 1-5):
- They recognise how a prediction was made, not how good it is. Every one of the 47 cryo-ET ROIs has exactly 2
  speckled predictions out of 8 (200-5000 holes, against fewer than 30 for the others, with an empty gap between).
  Placenta has 1-4 porous predictions per ROI (43 of 196, about 10 000-400 000 holes).
- They cannot say whether a piece is right. In cryo-ET a fragment is sometimes a speck on nothing (noise) and
  sometimes a cut arc of a real vesicle wall (CryoET001, same window in both predictions). In placenta the
  fragments are islands of "tissue" in the smooth intervillous space, and the holes are single-voxel pinholes
  (median hole size 1 voxel, about 1000 per slice): salt-and-pepper noise.
- Several follow size: `contrast` in cryo-ET almost entirely (-0.93 with foreground fraction), `obj_size_cv`,
  `n_holes` and `frag_voxel_share` about +/-0.7 (speckled predictions are always the 2nd-4th largest of 8).
- Next to the image scores: in placenta sam's edge score already ranks the porous masks last, so the flag adds
  nothing to the ranking. In cryo-ET they point at merged vesicles, the one error the wall profile cannot see, but
  need an image check first. On FIB-SEM they are one input of T013: "least vacuum" picks the proofread label in 47%
  of images (chance 25%), "least GIS" 40%, the rest 36% or less. Those two rules sort out particular models, so T013
  must test them with one model held out.
- Use: flags for the review queue, and a penalty or tie-break after the image scores, not a weighted term.

Last check against the ground truth (section 7): no structure feature ranks well in both datasets or picks the best
in more than 1 of 5 cryo-ET volumes; the one high value (`fg_fraction`, placenta, +0.74) is the size trap.

Follow-up, waiting for sam: check fragments and large objects against the rings from his ring search
(`notebooks/sam/07_cryoet_lost_vesicles`). A fragment on a strong ring is a small vesicle, one without is noise, and
an object holding several rings is a merge. Needs the ring search in `src/`.
