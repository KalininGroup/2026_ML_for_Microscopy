---
id: T008
title: "Vesicle shell model: fit per object, membrane along the shell"
owner: sam
status: dropped
branch: sam/T008-shell-model
depends: [T007]
---

## Dropped (2026-12-16)
No further work, for the four reasons explained under "Challenges" below:
1. the data does not match an ideal shell;
2. the fit depends on the label it judges;
3. some errors are hard to see in the image;
4. it is hard to validate.

The first version (circles per slice) is merged and stays in the global score (T010). The items under "Done when" and
"Next steps" were not done and are kept as a record.

## Goal
Check each predicted cryo-ET vesicle without ground truth (GT): does it look like an open shell, and does the image show
a membrane along it? Old id C4.

A first version exists: one circle per object and per slice, not a 3D shell. It is in
`src/hack/features/cryoet_wall.py`, explained in `notebooks/sam/06_cryoet_wall_profile` and `07_cryoet_lost_vesicles`,
and used in the global score (T010). This file describes it, lists its challenges and what was not done. The contrast
under the label (`precision`) is in T006.

## Done when
- Per prediction: the share of objects that fail the fit, for all 47 tomograms.
- Per object: centre, radius, thickness and fit residual, in voxels, and an error map that marks the implausible objects.
- A decision, written here, on whether the open 3D shell replaces the circles.
- One last check on the 5 GT tomograms, with the method fixed beforehand.

## Notes
### First version (moved from T010, 2026-12-16)
A circle is fitted to each object of 500 voxels or more, in each slice. It is kept if the radius is between 7 and 22
voxels and the label stays close to the circle (`MAX_RESIDUAL`, 2.5 voxels). Three features of the score in T010 come
from this shape model, all higher when better:
- **`completeness`**: how much of the dark wall along the fitted circles is labelled. It sees cut arcs.
- **`thickness`**: how much of the width of the dark line the label fills. It sees peeled rims.
- **`vesicle_recall`**: share of the strong dark rings of the image that have a label. It sees lost vesicles. The rings
  come from a search of the image with a ring template (radii 8 to 20 voxels), not from the label. T017 continues it.

`scripts/cryoet_features.py` computes them for all 47 tomograms (about 20 minutes) without reading GT.

### Challenges (2026-12-16)
Taken from the code and from the results in notebooks 06 and 07 and in T010. Nothing new was run.

The main one: the shell model checks whether an object looks like a vesicle, which is not the same as whether the
prediction is right.

**1. The data does not match an ideal shell**
- Missing wedge: the rings have no caps at the top and bottom, so a closed sphere is the wrong model. Circles per slice
  avoid this, but nothing checks that centre and radius change smoothly from slice to slice.
- Walls are only 4-5 voxels thick and a single ray is too noisy to read. The wall is clear only in averages, so a score
  per object, or an error map, is less reliable than a score per prediction.
- Irregular, partial or touching vesicles can fit badly even when they are correct.

**2. The fit depends on the label it judges**
- Merged vesicles often fail the circle fit (`MAX_RESIDUAL`, `RADIUS`) and drop out. Their missing wall is then not
  counted; only `precision` catches them.
- A vesicle that is lost entirely has no object to fit, so it costs nothing. `vesicle_recall` was added for this, but
  flags only 31 of the 74 lost vesicles.
- The contrast scale (dark wall = 1, surroundings = 0) is read around the prediction's own label, so a bad label can
  shift its own reference.

**3. Some errors are hard to see in the image**
- Peeled rims are half background. Losing them barely changes precision or completeness, but costs as much Dice as
  losing a whole arc. The thickness rule helps with Dice (mean rho 0.25 to 0.54), not clearly with object F1 (0.37 to
  0.40).
- Straight cell membranes match part of a ring, and weak vesicles cannot be told apart from the background.

**4. It is hard to validate**
- 5 GT tomograms with 8 predictions each: small changes in correlation mean nothing.
- The thickness rule and the ring cutoff (1.2) were chosen after seeing these 5 tomograms, so their gain is not tested
  on fresh data.
- The GT is a model output filtered by sphericity. Rewarding round shells may score well without being more correct.
- Dice and object F1 disagree: the global score has a mean rho of 0.67 with Dice and 0.44 with object F1, and picks the
  best prediction by Dice in 1 of 5 tomograms.

### Next steps, in order (not planned any more)
1. Report the share of objects that fail the fit, as a flag and not as a term of the score. Cheap, and it shows the
   merged vesicles.
2. Link the circles across slices into an open 3D shell: smooth centre and radius, no caps expected.
3. Before rejecting a merged object, try to split it into two or more circles. The ring search can help: an object that
   holds several rings is probably a merge (follow-up proposed in T009).
4. Soften `vesicle_recall`, for example by weighting each ring by its strength. In CryoET042, losing four strong
   vesicles takes 27 % off the score of pred 296, although it is among the best.

Fix each change before looking at the GT, and check it there only once.
