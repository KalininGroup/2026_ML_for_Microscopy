# 3D handoff: cryo-ET and placenta ranking (from max to sam)

Written 2026-12-16 for sam and his Claude sessions. It sums up what max found on the 3D data and what was discussed
about the shell model, edge evidence and connectivity, so sam can own the 3D side and decide how to do it. Everything
here is a finding or a suggestion, not an instruction.

Read first: `docs/ORGANISER_ANSWERS.md` (what the organisers confirmed on 2026-12-16).

## 1. The deliverable

- For each ROI, a ranked list of its predictions, best first. 47 cryo-ET ROIs with 8 predictions each, 20 placenta ROIs
  with 10 each. The organisers judge it against the 90% of ground truth they held back. The measure is not known.
- Format: a CSV with a single column, `file`. `scripts/write_ranking_csv.py` writes it from a scores table that follows
  CONTRACTS.md (`dataset, volume, pred_id, method, score`, higher is better). It writes one file per dataset by default,
  or one per ROI with `--layout per-roi`, because the layout is not confirmed yet. It refuses to write if a file has no
  score. `--placeholder` checks the format without any scores.
- The organisers do not want the predictions combined to rebuild the ground truth: "at odds with the purpose of the
  challenge". The real use case is a few predictions of mixed quality from real models, and a measure that picks the
  best one. So the method we present should score each prediction mainly against the image. Agreement between
  predictions is fine as a baseline.

## 2. Facts to build on

- **Voxel sizes**: cryo-ET 1.584 nm (binned 8 times), placenta 0.81 µm (not binned).
- **Cryo-ET labels** are open rings, without caps at the top and bottom (missing wedge). They are about 29 voxels
  (46 nm) wide, 16 slices tall and 4-5 voxels thick.
- **The cryo-ET ground truth is a model output**, filtered by sphericity and a minimum size to keep only whole,
  round vesicles. So the judge's ground truth lacks real but irregular or partial vesicles, and has dozens of
  1-50 voxel fragments per tomogram. A score that rewards round, complete shells is aligned with how the
  judge's ground truth was made.
- **Placenta**: label 1 = villous tissue. Label 0 = intervillous space, sample-preparation artefacts and non-tissue.
  Source BioImage Archive S-BIAD4303: **do not use its extra ground truth**, it is held back for judging.
- **How the predictions were made**: damaged versions of the ground truth, from synthetic damage or retrained models.
  In each cryo-ET ground-truth tomogram: 4 strict subsets of the ground truth, 2 strict supersets and 2 speckled.
  In placenta, 6 of 10 add nothing outside the ground truth. Identical files: WL010 (009=152, 081=087),
  WL011 (035=073), WL019 (017=030), so deduplicate before any agreement measure.
- **Ground truth for checking our methods**: cryo-ET 008, 020, 024, 030, 042; placenta WL011, WL019. That is 5 and 2
  volumes with 4-5 good predictions each, so any rank correlation is noisy. Report every volume, not just a mean.

## 3. The yardstick: Dice hides object errors

Judged by Dice, the three kinds of cryo-ET prediction look the same (mean 0.84). Judged by vesicles (26-connected
objects of 500 voxels or more, matched with IoU >= 0.5), each has its own signature:

| kind | Dice | object F1 | missed vesicles | merged vesicles | small fragments |
|---|---|---|---|---|---|
| subset | 0.845 | 0.819 | 3.7 (up to 14) | 0 | 94 |
| superset | 0.844 | 0.788 | 0 | 13.6 (up to 54) | 70 |
| speckled | 0.837 | 0.794 | 0 | 16.0 | 1034 |

The best prediction by Dice is not the best by object F1 in 3 of 5 tomograms. We do not know which one the organisers
use, so suggestion: check every method with both.

Code: `notebooks/max/04d_object_level.py` (`objects`, `compare`), on branch `max/T003-design-space`.

## 4. What has been tried

| idea | result | where |
|---|---|---|
| voxel agreement (mean Dice with the others) | separates good from bad; never picks the best by object F1 | `04_design_space`, `04d` |
| object F1 against the vote of the other predictions | best no-ground-truth method so far: mean rho 0.83, picks the best in 3 of 5 | `04d` |
| STAPLE, subsets, dropping the worst | no better than agreement; dropping the worst loses 4-11 whole vesicles | `04b`, `04d` |
| z-continuity of the label alone | runs backwards: the ground truth is the least continuous of all | `04f_continuity.py` |
| placenta: texture of the image inside the predicted background | tracks quality without ground truth, rho -0.83 (WL011), -0.55 (WL019) | `03_first_look_placenta` (`bg texture`) |
| placenta: tissue fraction | rho 0.95 / 0.75, but see the trap below | `03_first_look_placenta` |

Both agreement methods use the other predictions, so they are baselines, not the method to present.

## 5. Shell, edge, connectivity: what was discussed

**Shell model (cryo-ET, C4 in `notebooks/max/candidate_tasks.md`). Not started.**
- Per predicted object: fit a sphere (centre, radius) and a wall thickness, ignore the caps along z (missing wedge),
  and keep the fit residual. Per prediction: the share of objects that look like plausible vesicles (radius about
  20-30 nm, wall about 4-5 voxels, low residual). The implausible objects make an error map.
- Expected signatures: speckled predictions have many tiny objects; supersets have merged objects that do not fit
  one sphere; subsets have fewer objects (missed vesicles), which shape alone cannot see.
- Lesson from the continuity test: shape checked on the label alone measures how the label was made, not whether it
  is right. So check the shell against the image too: is there membrane signal along the fitted shell, and is the
  inside of the vesicle different from the wall?
- A step further, from the discussion: learn what a vesicle looks like from the population of objects in the same
  tomogram (25 to 214 vesicles each), and flag objects unlike the others. No ground truth needed.

**Edge evidence and region contrast (C6). Placenta has a working start.**
- Placenta: tissue is about 2.7 times more textured than the intervillous space. Smooth background and textured tissue
  are what a good prediction should give, which is what `bg texture` measures. Worth adding: texture inside the predicted
  tissue, and whether the boundary sits on an edge. Caution: label 0 also holds artefacts and non-tissue, which may be
  textured.
- Cryo-ET: the equivalent is membrane contrast under each ring (dark membrane against its neighbourhood, depending on
  contrast convention) and whether the boundary follows the membrane.
- Placenta ROIs differ a lot: WL011 is blurry, WL006/WL007 look very different, WL016 is mostly empty. A method tuned on
  WL011 and WL019 may not transfer, so look at the ROIs without ground truth too.

**Connectivity and fragments (C7). max writes the feature functions; usable from both sides.**
- Per prediction: number of components, number and share of small fragments, holes, foreground fraction. Cheap, and it
  catches speckled predictions directly. It is a real failure of real models too, so not a shortcut.

## 6. Traps

- **Bigger is better**: among predictions that only miss voxels, the largest is always the best by arithmetic. Tissue
  fraction in placenta ranks well for that reason. Using it as one feature is fine; presenting it as the method would
  win on this data and fail on real models.
- **Duplicates** inflate each other's agreement score: deduplicate.
- **Ties**: the CSV needs a full order. If the good predictions cannot be told apart, break ties with the image-based
  score, not by file id.
- **Memory**: placenta volumes are 537 MB each; load one at a time (`hack.common.io.read_tiff` memory-maps).

## 7. Suggested order

1. A first scores table from a baseline (voxel or object agreement) on all ROIs, through `write_ranking_csv.py`, so a
   valid submission exists early.
2. A small evaluation script: for the 7 ground-truth volumes, rho and top-1 against Dice and object F1, per volume.
3. Image-based scores: placenta texture and edges, cryo-ET membrane contrast and the shell model. Each must beat the
   baseline on step 2.
4. Combine into one score per prediction; error maps for the write-up and the review strategy.

## 8. Who does what (proposal, to confirm together)

- sam: the 3D side (C1 for 3D, C2, C4, C6, and the 3D part of C10).
- max: FIB-SEM (C8, C9), connectivity features (C7), the stress test with realistic damage (C3), the search for missed
  vesicles (C5, for the write-up: the ground truth itself misses vesicles, so it cannot raise the score) and the
  exploratory track (C11).

## 9. Still open with the organisers

The measure used to judge the rankings, whether error maps are judged, and the CSV layout (one file per ROI or one per
dataset).
