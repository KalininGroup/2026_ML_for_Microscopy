# Segmentation quality without ground truth: backup submission (proof of concept)

**In this repository:** every CSV, this README, `POC.md` and `manifest.json`. The error maps (743 TIFF files, 59 MB) and the parquet copies of the tables are in `submission-final.tar.gz` of the release https://github.com/CalamandMaxence/Hackathon_for_Microscopy_3/releases/tag/submission-2026-12-17; the frozen models are in `models/` at the top of the repository.

Made by `scripts/deliverables.py` (T025) at 2026-12-17 23:23, from commit 182f455 on branch `max/T021-freeze`.
Data: `$DATA_DIR`. No ground truth and no FIB-SEM key were read to make anything in this folder.
What each method does, what it is good at and where it fails: `POC.md`.

## Contents, by deliverable
| deliverable | where |
|---|---|
| 1. Automated quality assessment without GT | `1_assessment/<dataset>_scores.csv`: one score per prediction and method, higher is better, with its rank in its volume (1 = best) |
| 2. Ranking of all predictions per tomogram or ROI | `2_ranking/<method>/<dataset>_ranking.csv` (one file, ROIs one after the other, best first) and `2_ranking/<method>/<dataset>/<ROI>_ranking.csv` (one file per ROI), single column `file`. FIB-SEM: `2_ranking/<method>/fibsem_ranking.csv` (the four slots of each image) and `fibsem_picks.csv` |
| 3. Quality metrics and maps of likely wrong regions | `3_quality/<dataset>_metrics.csv`: every feature of every prediction (higher is better; `ctx_` columns describe the image, they are not quality). Maps in `3_quality/maps/<dataset>/<volume>_pred_<id>.tif` (float32, same shape as the prediction, 0 = confident), with region lists `3_quality/<dataset>_regions.csv` |
| 4. Strategy for prioritising expert review | `4_review/review_<dataset>.csv`: the expert list, one row per volume or image and flagged region of its picked prediction, in the order to look at them (tier, action, reason, region, its size and place). `4_review/volumes_<dataset>.csv`: one row per volume or image with the signals behind its tier. Rule below |

## Methods (all are always written; the default is used for the review list and the 3D maps)
| dataset | predictions | default | other (the review compares the default with the first one) |
|---|---|---|---|
| cryo-ET | 376 in 47 ROIs | `combiner_v2` | `geomean`, `combiner` |
| placenta | 200 in 20 ROIs | `equal_rank_v2` | `geomean`, `combiner` |
| FIB-SEM | 676 in 169 images | `combiner` | `equal_rank` |

## Review rule
Every score below is computed on one image and one prediction alone; no two masks are ever compared.

Which volume or image first, in three tiers:
1. **Check the label**: even the best prediction scores in the lowest fifth of the dataset, so the label itself
   probably needs fixing. Lowest best score first.
2. **Choose between two predictions**: the score cannot choose. Either the best two scores are nearly tied (the gap
   is in the smallest third of the dataset), or the two scoring methods pick different predictions. Volumes with
   both signals first, then the smallest gap. The two scores compared are scores of the same labels, not the labels
   with each other.
3. **Spot check**: the rest, lowest best score first.

`action` says what to do and `reason` gives the numbers. Inside each volume or image, look at the flagged regions of
the picked prediction, by group and then largest first. FIB-SEM groups: first the regions found from the label alone
(layer order, cracks outside the lamella, stray pieces, forbidden neighbours), then those where the label disagrees
with the nearby image (edge offset, dark slits with no crack label), and last those where a class looks unlike
itself (appearance), which often comes from the image rather than the label. Cryo-ET groups: first the object
shape (objects wider than one vesicle, slices where no circle fits, small fragments and holes), then the label
against the dark vesicle wall (label off the wall, wall left unlabelled, strong rings with no label, and T019's
objects unlike the tomogram's typical vesicle), and last T019's objects with a faint wall, which may well be right.
Placenta: small fragments and holes and boundary stretches with a weak edge together, largest first (putting the
fragments first did worse than random order on damaged copies; one weak-edge region can be a whole boundary
surface, so its size says little about where to look). Scores used: cryo-ET `combiner_v2` (compared with `geomean`), placenta `equal_rank_v2` (compared with `geomean`), FIB-SEM `combiner` (compared with `equal_rank`).

## Maps
- FIB-SEM: all labels. Each pixel counts the checks that flag it (T011: layer order, cracks outside the lamella,
  stray pieces, forbidden neighbours, class appearance, edge offset; T029: dark slits with no crack label).
- Cryo-ET and placenta: the prediction ranked first in each ROI by the default method (maps of every prediction:
  `scripts/errormaps_3d.py`). Each voxel counts the T035 checks that flag it; each region in the list names its check.
  Cryo-ET: label off the dark vesicle wall (`precision`), dark wall left unlabelled along a fitted circle
  (`completeness`), objects wider than one vesicle (`oversized`), slices where no circle fits (`fit_fail`), small
  fragments and holes (`fragment`), strong dark rings of the image with no label (`missed_ring`). Placenta: boundary
  stretches with a weak grey-level edge (`weak_edge`), small fragments and holes (`fragment`). Small means under 500 voxels (cryo-ET) or 1000 (placenta). Larger
  enclosed spaces are left out: in placenta they are mostly blood spaces, in cryo-ET vesicle lumens.

## Rerun
    uv run python scripts/deliverables.py --out submission
Slow stages are cached here; add `--redo` to recompute them. The combiners used are the frozen copies in `models/`.
