# Proof of concept: segmentation quality without ground truth

Made with `scripts/deliverables.py`. One command writes all four deliverables for the three datasets (see the
README of the output folder). Every score is computed from **one image and one prediction**. Making a score never
reads the other predictions, the ground truth (GT) or the FIB-SEM key. Each dataset gets two or three methods, side
by side; one is the default. This page says what each method does, how the default was chosen, and what the key and
the GT said once the choice was fixed.

## The methods
**Features.** These are measurements of a prediction against its image, each oriented so that higher is better:
- Cryo-ET: dark membrane on the vesicle wall (precision), wall completeness and thickness, recall of the rings found
  in the image, and (v2) objects wider than one vesicle, slices where no circle fits, and strong rings with no label.
- Placenta: the image edge under the mask boundary.
- FIB-SEM: 66 checks on layer order, cracks outside the lamella, stray pieces, the look of each class, the offset
  between label edges and image edges, and (v2) dark slits in the lamella that no label calls a crack.
- Both 3D datasets also get counts of fragments and holes.

**`geomean`** (cryo-ET, placenta). Geometric mean of the image features, all weighted equally (placenta: the edge
score alone). Nothing is fitted. Two cryo-ET settings were chosen after looking at the GT tomograms (T010).

**`combiner`** (all three datasets). A small gradient-boosted model (trees of depth 2) that learns to tell our own
predictions apart from copies we damaged on purpose: label damages (holes, blobs, grown or shrunk classes, deleted
cracks), misalignment, or a label taken from another image. Copies where only the image changed count as good. A
better feature value can never lower the score. `combiner` is fitted on the first set of copies (v1);
**`combiner_v2`** on the second (v2: the new features above, no trace of how copies were blurred, and the placenta
fragment share as context instead of quality).

**`equal_rank`**, **`equal_rank_v2`**. The mean percentile of each feature among our own predictions (v1 or v2
copies). No learning, so it cannot fit a damage.

## How the default was chosen
The choice used only damaged copies, never the GT or the key:
- We tried a deeper model (depth 3) and the v2 copies: six candidates per dataset (`equal_rank`, depth 2 and depth 3,
  each on v1 and v2).
- The exam damages, three per dataset, were never used in training: a boundary made rough with the same area, one
  class dropped (FIB-SEM: the GIS layer or the vacuum windows; 3D: all objects in a region), and (cryo-ET) a vesicle
  labelled as a filled disk.
- The rule was written down before any exam result was seen: the highest held-out accuracy on the exam damages
  (how often a prediction scores above its own damaged copy). The simpler candidate wins unless a more complex one
  is better by more than one standard error.

| dataset | default | exam accuracy | next best | what it means |
|---|---|---|---|---|
| cryo-ET | `combiner_v2` | 0.98 | `equal_rank_v2` 0.92 | the v2 features catch removed and merged vesicles |
| placenta | `equal_rank_v2` | 0.64 | depth-3 combiner (v1) 0.64 | no learned model beat plain equal ranks by more than its error |
| FIB-SEM | `combiner` | 0.59 | depth-3 combiner (v1) 0.57 | v2 and depth 3 did not help |

- Depth 3 never helped on the exam damages, on any dataset.
- Some damages no method catches:
  - FIB-SEM vacuum windows folded into the background: every method rates the damaged label better (accuracy
    0.01-0.15), since nothing is left to disagree with the image;
  - placenta objects removed from a region: no feature moves.

## What the key and the GT said (run once, after the choice was committed; nothing changed after)
**FIB-SEM, against `key.csv`** (169 images). How often each method picks the proofread label of the four slots:
- the default combiner: **28.4%** (48 images; 95% interval over the 74 look-alike groups, 19.7-37.9%);
- equal ranks: 33.7%;
- for reference: chance 25%; the label that agrees most with the other three, 28-36%; a forest trained on the key,
  82%.

So no method beats chance by more than the spread between groups. Most wrong picks go to one model's label
(`model_1`): our features separate good labels from poor ones, but not the proofread label from the best model.

Read after the key check, to understand the misses (`scripts/fibsem_model_closeness.py`; nothing was chosen from it):
- `model_1` is the model label closest to the proofread one: 0.33% of pixels differ on average (`model_2` 0.44%,
  `model_3` 0.87%; mean class Dice 0.971, 0.967, 0.950), and it is the closest model in 104 of 169 images.
- The default picks the proofread label or `model_1` in **74.6%** of images (95% over groups 64.7-84.3%, chance 50%);
  equal ranks 79.9% (69.7-88.6%). So in practice the score picks the best-performing model's label, not the
  expert's correction of it.

**3D, against the GT** (cryo-ET 5 tomograms, placenta 2 ROIs, 8-10 predictions each). Spearman rho between score and
Dice, mean over volumes:

| dataset | default | rho with Dice | top-1 right | geomean | v1 combiner |
|---|---|---|---|---|---|
| cryo-ET | `combiner_v2` | 0.41 | 2 of 5 | 0.67 (1 of 5) | 0.32 (0 of 5) |
| placenta | `equal_rank_v2` | -0.12 (background Dice 0.32) | 0 of 2 | -0.05 (0.38) | -0.05 (0.40) |

- Cryo-ET: the v2 copies improve on the v1 combiner, as the exam damages said. But the plain geometric mean, which
  the choice rule did not include, ranks better by Dice. By object F1 the depth-3 models rank best (0.53-0.54
  against 0.43 for the default). Five small volumes cannot separate differences of about 0.1.
- Placenta: two GT volumes separate nothing. No method ranks tissue Dice the right way round.

## Deliverables and their limits
- **Ranking**: every method, in both CSV layouts. The organisers have not confirmed which layout they want.
- **Scores**: the methods often disagree on which prediction is best. The default and the method it is compared with
  pick differently in 36 of 47 cryo-ET ROIs, 18 of 20 placenta ROIs and 43 of 169 FIB-SEM images. Without GT we
  cannot say which is right, so disagreement is a signal in the review order.
- **Maps and review order**: described in the README. The 3D maps are drawn for the prediction the default ranks
  first.

## How the data biases this
The predictions are not independent models. Every 3D prediction is a degraded copy of the GT (synthetic damage or a
retrained model, organisers' answer); every cryo-ET GT tomogram has 4 strict subsets, 2 strict supersets and 2
speckled predictions; the four FIB-SEM labels differ on about 0.5% of pixels. Our training copies are damaged the same
way, so the learned scores are tuned to this kind of error and may do worse on independent models. The best
predictions of a volume are within 0.02-0.05 Dice of each other, so their order is close to noise for any method.

## What we would do next
- A feature for a class that the image shows but the label leaves out (the vacuum blind spot).
- Add `geomean` and object-level features to the FIB-SEM and cryo-ET candidates of the next choice, and decide that
  before looking at the GT again.
- The FIB-SEM pick needs features that tell a careful human label from the best model's label. The current ones
  only tell good from poor.
