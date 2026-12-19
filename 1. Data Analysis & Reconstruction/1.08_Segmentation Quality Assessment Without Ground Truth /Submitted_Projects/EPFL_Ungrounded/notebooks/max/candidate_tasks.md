# Candidate tasks for subject 1.8 (max's draft, for comparison with sam's)

Status: draft for discussion, nothing claimed. Ids are C1..C10 here; real task ids (max odd, sam even)
are given once we agree the split. Background: `notebooks/max/04_design_space` (pipeline, design-space
grid, caveats, measures M1-M12, evaluation E1-E4, risks R1-R10).

## Decisions to take together first
1. **Scope**: one frame on all three datasets ("three kinds of evidence, where each works"), or focus on
   one dataset and do the others at a minimum?
2. **What we build**: quality signals and error maps. Better segmentations only as a means (a reference
   to compare against).
3. **Split**: by dataset, by kind of evidence, or foundation + one dataset each.
4. **Contracts**: is `score(image, label) -> float` enough? Agreement needs all predictions of a volume,
   and error maps need a per-voxel output. Proposal: `score_volume(image, preds) -> (scores, maps)`.
   The review-priority output needs a CONTRACTS.md entry.

## The tasks

Size: S = up to 2 h, M = half a day, L = more. Priority: 1 = needed for anything else, 3 = if time.

| id | task | dataset | measures | priority | size | depends |
|---|---|---|---|---|---|---|
| C1 | Evaluation harness and loaders | all | E1-E4 | 1 | M | - |
| C2 | Agreement baseline and disagreement maps | all | M1-M3 | 1 | S | C1 |
| C3 | Stress test: realistic damage of the GT | cryo-ET, placenta | - | 3 | M | C1 |
| C4 | Vesicle shell model: fit per object | cryo-ET | M7 | 2 | M | C1 |
| C5 | Missed vesicles: search the image with the shell model | cryo-ET | M8 | 3 | L | C4 |
| C6 | Edge evidence and region contrast | placenta first, then all | M4, M5 | 2 | M | C1 |
| C7 | Fragments and connectivity | all | M9, M11 | 2 | S | C1 |
| C8 | FIB-SEM rules: layer order and class appearance | FIB-SEM | M6, M10 | 2 | M | C1 |
| C9 | FIB-SEM picker with group-wise validation | FIB-SEM | M12 | 2 | M | C2, C7, C8 |
| C10 | Combine signals, review strategy, final figures | all | M12, E4 | 1 (late) | M | C2 + at least two of C4-C9 |

### C1 Evaluation harness and loaders
- **Goal**: one way to load (image, predictions, GT) for each dataset, and one way to evaluate any score
  or error map, so every idea is measured the same way.
- **Output**: loaders in `src/hack/common/` (shared, announced); a script that reads a method's
  `scores.parquet` and error maps and prints E1 (rho per volume), E2 (top-1 pick and Dice lost),
  E3 (average precision of error maps), E4 (review curve).
- **Done when**: the agreement baseline (C2) is evaluated on all GT volumes and the 169 FIB-SEM images
  with group-wise folds.
- **Note**: deduplicate placenta predictions; report placenta Dice for both classes.

### C2 Agreement baseline and disagreement maps
- **Goal**: the reference every other method must beat.
- **Output**: `scores.parquet` rows for method `agreement` and `vote_dice`; disagreement maps (share
  of predictions that disagree with the vote, per voxel).
- **Done when**: evaluated by C1 on all three datasets, numbers in the notebook.

### C3 Stress test: realistic damage of the GT
- **Goal**: show whether a signal catches errors that agreement cannot (R1).
- **Output**: a set of damaged GT copies (one region removed from every copy, boundary shifted
  everywhere by 1-2 voxels, two vesicles merged) and the scores of each method on them.
- **Done when**: a table "which method detects which damage", for at least agreement and one other method.

### C4 Vesicle shell model: fit per object
- **Goal**: an object-level check that needs no labels: does each predicted vesicle look like an
  open spherical shell?
- **Output**: per object: centre, radius, thickness, fit residual; per prediction: share of plausible
  objects; an error map that marks implausible objects. All in voxels (R7).
- **Done when**: on the 5 GT tomograms, the share of implausible objects is lower for good
  predictions, and the speckled predictions stand out.
- **Note**: model the missing wedge as missing caps along Z (R6).

### C5 Missed vesicles: search the image with the shell model
- **Goal**: find vesicles that a prediction (or every prediction) misses: the only signal for shared errors.
- **Output**: candidate vesicle positions from the image; per prediction, the share of candidates it covers.
- **Done when**: on GT tomograms, candidates cover most GT vesicles, and coverage tracks recall.
- **Risk**: hardest task; images are noisy. Can start with a simple ring template on the averaged predictions.

### C6 Edge evidence and region contrast
- **Goal**: check each label against the image: is the boundary on an edge, do the two sides look different?
- **Output**: per-boundary-voxel edge score (error map) and per-prediction contrast and texture scores.
- **Done when**: evaluated on placenta (where texture already works), then tried on FIB-SEM and cryo-ET.

### C7 Fragments and connectivity
- **Goal**: cheap structure checks for all datasets: number of components, small fragments, holes,
  foreground fraction.
- **Output**: per-prediction features and an error map of small fragments.
- **Done when**: evaluated on all three; we know where each feature helps and where it is an artefact
  of how the predictions were made.

### C8 FIB-SEM rules: layer order and class appearance
- **Goal**: use what a lamella image must look like: allowed neighbours between classes (GIS at the
  front of the lamella, cracks inside it, vacuum outside) and each class having a consistent appearance.
- **Output**: per-label rule violations (count and map) and per-class appearance scores.
- **Done when**: we know how often each rule is broken by proofread vs model labels on the 169 images.

### C9 FIB-SEM picker with group-wise validation
- **Goal**: pick the proofread label per image, and score every label, from the C2, C7 and C8 features.
- **Output**: a picked slot per image and a score per label; accuracy with folds grouped by lamella.
- **Done when**: accuracy is reported with its spread over folds, against the 25% chance level and the
  36% agreement baseline.
- **Note**: no matching of slots across repeat exposures (R4); no use of Zenodo record 21804785.

### C10 Combine signals, review strategy, final figures
- **Goal**: one score and one error map per prediction from the signals that worked, and a review
  queue: which volumes first, then which regions.
- **Output**: final `scores.parquet`, error maps, review queue, and the figures for the talk (including
  the design-space grid with real results filled in).
- **Done when**: E1-E4 reported per dataset against the agreement baseline.

## How to compare with sam's list
For each of sam's ideas, mark which C task it overlaps, or add it as a new row. Then pick, per person,
one foundation or dataset line, and leave priority 3 tasks for after the first sync.
