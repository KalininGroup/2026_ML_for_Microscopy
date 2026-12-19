# sam


## 2026-12-15 - Ways to score segmentation quality without ground truth (subject 1.8, expected output 1)

Question: given an image and a predicted label, how good is the label, without GT?
GT is used below only to check the scores. Tests were run in memory on the 5 CryoET and 2 placenta volumes
with GT, and on all 169 FIB-SEM images. No script is saved yet, so treat the numbers as a first pass.

### Short answer

1. **CryoET and placenta: build a consensus from all predictions, then score each prediction by its Dice with it.**
   This is the best method tested. The number of votes needed for the consensus has to be set per dataset.
2. **FIB-SEM: train a small classifier on label features, using `key.csv`.** Agreement alone is not enough there.
3. **Add image and shape checks as a second opinion.** They are weak for ranking, but they do not depend on
   the other predictions, so they can catch a mistake that all predictions share.

### The options

| # | method | what it needs | result on our data | use it for |
|---|---|---|---|---|
| 1 | Dice with a consensus (vote cut per dataset) | several predictions | best in 3D, see below | main 3D score |
| 2 | Mean Dice with the other predictions | several predictions | good on CryoET, poor on placenta | baseline |
| 3 | STAPLE (weights each prediction by its estimated reliability) | several predictions | worse than method 1 with a good cut | not worth pursuing in its plain form |
| 4 | Image evidence: does the label follow the image? | one prediction | weak for ranking | shared errors, error maps |
| 5 | Shape and size rules | one prediction | flags specific errors only | error flags |
| 6 | Classifier or regressor trained on labels of known quality | some GT or `key.csv` | strong on FIB-SEM, with a caveat | main FIB-SEM score |
| 7 | Reverse classification accuracy (RCA) | a few GT volumes | not tested | independent check in 3D |
| 8 | Compare with a separately trained model | a model or training time | not tested | independent check |

### 1-3. Consensus scores in 3D

Spearman = does the score rank the predictions as the true Dice does (1 = same order).
Dice is on vesicles for CryoET and on background for placenta (tissue fills 85% of the volume, so tissue Dice
is high for almost any mask). Duplicate placenta predictions were removed first.

| score | CryoET, mean Spearman (5 volumes) | WL011 | WL019 |
|---|---|---|---|
| Dice with consensus, at least half of the votes | **0.91** | 0.77 | 0.38 |
| Dice with consensus, at least 2 votes | 0.39 | **1.00** | **1.00** |
| Mean Dice with the other predictions | 0.82 | 0.65 | 0.27 |
| Dice with STAPLE | 0.61 | 0.60 | 0.38 |

- **CryoET:** the half-vote consensus has Dice 0.98-0.99 with GT; the best single prediction has 0.88-0.90. Dice with
  the consensus is within 0.01 of the true Dice on average, so it estimates quality as well as rank.
- **Placenta:** predictions mostly miss tissue, so the cut must be low. With 2 votes the consensus reaches 0.94 and 0.98.
- **The weak point is choosing the cut.** We know 2 is right for placenta because we looked at the GT, on two volumes only.
  Trying to choose it from the image (first vote level that looks more like foreground than background)
  worked on 6 of 7 volumes and failed on WL019. This is the main open problem for 3D.
- **The predictions look like altered copies of the GT.** That makes consensus unusually strong here. Real models
  trained on the same data can share mistakes, and consensus cannot see those.

### 4. Image evidence

- CryoET: membrane is dark, so compare the smoothed intensity inside the label with that just outside it.
- Placenta: tissue is textured and blood space is smooth, so the background of a good label should be smooth.
- FIB-SEM: label borders should sit on image edges.
- Tested as one number per prediction: Spearman from -0.19 to 0.19 on CryoET, 0.82 on WL011, 0.33 on WL019. On FIB-SEM,
  edge strength picks the proofread label no better than chance. The CryoET version compared against the whole
  background; a thin shell around each label is the obvious improvement.

### 5. Shape and size rules, from the papers

- **Vesicle size:** mean diameter 45.4 +/- 2.2 nm, per-tomogram averages 41.2-51.2 nm (Glynn 2025). At the paper's bin-8
  pixel size (1.584 nm) that is about 29 voxels (26-32). Our files store no voxel size, so confirm it with the organisers.
- **Do not expect full spheres.** The missing wedge lowers sphericity, and the labels have no top or bottom caps.
- **Partial vesicles may be missing on purpose:** the paper removes them with sphericity and size thresholds.
- **FIB-SEM:** one connected lamella-GIS-crack object is expected; the paper reclassifies cracks outside it as vacuum.
  Weak spots it reports: the GIS-lamella border, lipid droplets labelled as holes, and small cracks (IoU just over 0.6,
  against over 0.9 for the other classes). Report cracks separately and measure sizes in nm.
- **Placenta:** straight or blocky edges are a sign of patch artefacts. The GT has them too.
- **All:** thousands of tiny components means speckle noise.

### 6. FIB-SEM: trained classifier

Task: pick the proofread label among 4 (chance 25%). Near-identical scenes were kept in the same fold.

| score | picks the proofread label |
|---|---|
| Best single measure (fewest connected parts) | 34% |
| Agreement with the other three labels | 29-34% |
| Random forest on area, shape, agreement and edge features, compared within each image | **82%** |

- **Caveat: part of this is recognising the three models, not judging quality.** Class areas alone give 74%. With
  one model hidden during training (3 candidates, chance 33%), accuracy drops from 85-89% to 75%, 52% and 68% for
  models 1, 2 and 3. Model 2, the closest to the proofread label, is wrongly picked 43% of the time.
- So ask whether the hidden test set uses the same three models. If not, expect results closer to the second set of numbers.
- The organisers prefer a score of likely accuracy. A regressor that predicts mIoU with the proofread label would give that.
- Agreement is still useful for **which image to review**: agreement between the three models follows their true mean
  quality across images (Spearman 0.91).

### 7-8. Worth trying next for independence

- **RCA:** train a small model on one image using the predicted label as if it were true, then test it on the GT volumes.
  A bad label trains a bad model. Reported to work on medical scans; with 2-5 GT volumes it will be noisy here.
- **Separate model:** both 3D datasets come from Volume Segmantics (U-Net) pipelines and the CryoET paper shares its
  trained model. It is only independent if it did not produce the GT or the predictions.

### Rules and questions for the organisers

- FIB-SEM: using the source dataset (Zenodo 21804785) to identify the proofread labels is **not allowed**.
- S-BIAD4303 holds published placenta segmentations that may include our GT. Ask before using it.
- Ask: voxel sizes; how the predictions were made; are the hidden FIB-SEM models the same three?

### Sources and what was read

- Glynn et al. 2025, 10.1016/j.crmeth.2025.101080 (CryoET): segmentation passages of the full text, PMC12296509.
- Glen et al. 2026, 10.64898/2026.09.20.752565 (FIB-SEM): full-text page, partly as a summary; figures not seen.
- S-BIAD4303 (placenta): study record, partly as a summary. It gives 0.81 um voxels and no accuracy metric.
- RCA: arXiv 1702.03407. STAPLE: PMC1283110. Trained error maps (SegQC): arXiv 2411.07601. Search summaries only.

### Handoff

- Done: literature read, scores 1-6 tested once. Nothing committed.
- Next: (1) script for the consensus score writing `scores.parquet`; (2) a GT-free rule for the vote cut; (3) FIB-SEM
  regressor tested with one model hidden.
- Gotchas: FIB-SEM files are under `data/s1_fibsem/data/data/`, one level deeper than `data.csv` says. `uv` is not on
  the Git Bash path here (`~/.local/bin/uv.exe`). `score(image, label)` in CONTRACTS.md cannot hold a consensus
  score, which also needs the other predictions: to agree with max.

## 2026-12-15 - Pruning and error checks on the 3D consensus (notebooks/sam/04_prune_and_error_checks)

- Removing the lowest-ranked predictions mostly hurts: CryoET rank 0.91 to 0.66 when one is removed, because errors that add and
  errors that miss cancel in the vote. Remove only clear outliers (score below 75% of the median).
- Specks and small holes: repairing them or adding them to the score does not help. Keep them as labels for the reviewer.
- Next: use image checks on the disputed voxels to choose the vote cut without GT. Placenta needs it most (rank 0.58 at
  half of the votes, 1.00 at 2 votes).
