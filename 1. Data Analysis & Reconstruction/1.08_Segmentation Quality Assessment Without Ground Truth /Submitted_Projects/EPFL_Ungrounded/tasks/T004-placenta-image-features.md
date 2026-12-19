---
id: T004
title: "Placenta image features: boundary on an edge, tissue and background texture"
owner: sam
status: done
branch: sam/T010-combine-3d
depends: [T007]
---

## Goal
Score one placenta prediction from the image, without ground truth (GT) and without the other predictions: does its
boundary sit on an image edge, and is its tissue more textured than its background? Old id C6, placenta part.

## Done when
- `src/hack/features/placenta_image.py` holds the features; `scripts/placenta_features.py` computes them for all 20
  volumes without reading GT (40 s).
- Each feature has been through the damage test, and it is written here which ones go into the score.

## Result
- **`edge` is the placenta score** used in T010: grey-level change on the predicted boundary, divided by the same after
  moving the boundary by 8 voxels.
- **`texture_ratio` is only a warning**, outside the score: tissue texture / background texture. A ratio of 1 or less
  means that the tissue is no more textured than the background (`placenta_texture_warnings.csv`).

Explained and illustrated in `notebooks/sam/05_placenta_texture_contrast`.

## Notes
Moved from T010 on 2026-12-16. `geomean` in the tables is the first placenta score, the geometric mean of both features.
It has been replaced by `edge` alone.

### First version, 2026-12-16
The notebook's texture contrast is a difference and can be negative, which a geometric mean cannot use; the ratio was
chosen before looking at the results.

Spearman rho on the two GT volumes (10 files each, identical copies included):

| | WL011 bg Dice | WL019 bg Dice | WL011 Dice | WL019 Dice |
|---|---|---|---|---|
| `geomean` | 0.01 | 0.61 | 0.37 | 0.70 |
| `edge` alone | 0.01 | 0.76 | -0.59 | 0.48 |
| `texture_ratio` alone | 0.27 | 0.41 | 0.72 | 0.55 |
| `size` | 0.23 | 0.02 | 0.90 | 0.57 |

- With `geomean`, the best prediction comes first in both volumes. The rest of the order is weak in WL011: 190, the
  worst, is 2nd.
- Texture prefers large masks, and `geomean` inherits part of that (mean rho with size 0.50 over the 20 volumes).

### Damage test, 2026-12-16
`scripts/placenta_damage_test.py` (3 min): 36 predictions of the 18 volumes without GT, each damaged in six ways. Share of
copies whose value drops at the strong level; the pass rule (80 %) was fixed before the run.

| damage | edge | texture ratio | geomean |
|---|---|---|---|
| tissue patches missing | 100% | 94% | 97% |
| tissue patches added | 97% | 81% | 89% |
| boundary moved inwards (6 voxels) | 100% | 100% | 100% |
| boundary moved outwards (6 voxels) | 86% | **3%** | **42%** |
| speckle | 100% | **50%** | 97% |
| mask shifted sideways (12 voxels) | 94% | **67%** | 92% |

- **Edge passes all six. Texture ratio fails three**, and for a mask that is too large it goes the wrong way: it rises by 38 %
  (median). The geomean inherits this and rises by 6 %, so it rewards masks that are too large.
- Likely reason, not tested: growing the mask takes the textured rim next to the tissue out of the background, so the
  background that is left looks smoother.
- Edge is weak on a small outward move (2 voxels: drops in 56 % of the copies). No feature here sees that error.
- The test says whether a score reacts to one error at a time. It does not say how to rank different errors, and the
  predictions are already imperfect, so some damages may repair them.
- Five corrected texture measures were tried on the same damage (strips next to the boundary, comparison with a moved
  copy, match between mask and texture map). All of them still go up when the mask is too large.
- **Decision (sam): edge alone is the placenta score.** A quality metric must drop when the mask gets worse, and texture
  does not.

### Limits
- In blurry volumes such as WL011 even good masks have an edge score close to 1, so the ranking is less sure there.
- WL006 and WL007 still need a human look (listed in T010): the first version put the 8 masks with little tissue above
  the 2 that fill the volume. If the dense material is tissue, that order is wrong.
