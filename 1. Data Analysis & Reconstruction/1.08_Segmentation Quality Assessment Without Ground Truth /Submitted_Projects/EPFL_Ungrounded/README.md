# Segmentation quality without ground truth

Hackathon for Microscopy 3, challenge 1.8 (Rosalind Franklin Institute): rank the segmentation predictions of a
microscopy image or volume, and point at the places where they are likely wrong, without ground truth.

- **Video (2 min):** https://drive.google.com/file/d/1OZrwa6FoEs9ZsYFYhE7u4fK8cS5mg6Of/view?usp=sharing
- **Project summary (2 pages):** [docs/SUMMARY.md](docs/SUMMARY.md), also in the project's Drive folder: https://drive.google.com/drive/folders/1oA_LRWBxmVql5-DP1L1_OULbfJ66ztJv
- **Full method notes and every number below:** [notes/max_poc.md](notes/max_poc.md)
- **Team:** Maxence and Samuel

## In one paragraph
For each prediction we measure how well it agrees with **its own image**. Is the label on the dark vesicle membrane
(cryo-ET)? Does its boundary follow an image edge (placenta)? Are the layers of the lamella in the right order, and do
the cracks look like cracks (FIB-SEM)? A prediction is never compared with the other predictions, with the ground truth
or with the FIB-SEM key, so the score works the same on a volume that has a single prediction. A small model combines
the measurements into one score. It learned to tell our predictions apart from copies we damaged on purpose. The same
checks, done voxel by voxel, give maps of likely errors. The scores and maps then give an order of review for an
expert. Everything runs from one command.

## Results
We wrote down and fixed the method choices using only damaged copies. Then we read the FIB-SEM key and the
ground-truth (GT) volumes **once**, and changed nothing after.

| dataset | what we checked against | result | for comparison |
|---|---|---|---|
| FIB-SEM (169 images, 4 labels each) | pick the proofread label (`key.csv`) | **28%** (95% interval over groups of repeat images: 20-38%) | chance 25% |
| FIB-SEM | pick the proofread label **or `model_1`**, the model closest to it | **75%** (65-84%) | chance 50% |
| cryo-ET (5 GT tomograms, 8 predictions each) | rank correlation with Dice | **0.41**, best prediction found in 2 of 5 | plain geometric mean of the same features: 0.67 |
| placenta (2 GT volumes, 10 predictions each) | rank correlation with Dice | **-0.12**: no method separates the predictions | nothing we tried does better |
| all three | a prediction scores above its own damaged copy, for damage kinds never used in training | cryo-ET 0.98, placenta 0.64, FIB-SEM 0.59 | chance 0.50 |

What this means:
- **FIB-SEM: the score finds the best labels, but cannot tell the expert's label from the best model's.**
  - All four labels of an image are very close: they differ on about 0.5% of pixels.
  - `model_1` is the model label closest to the proofread one. On average 0.33% of its pixels differ, against 0.44%
    and 0.87% for the other two models, and it is the closest in 104 of 169 images.
  - Our default picks the proofread label or `model_1` in 75% of images, well above the 50% of chance. The two
    weaker models get the other quarter.
  - Picking the proofread label itself, which is what the challenge scores, is no better than chance.
  - The 75% figure was computed after the key check, to understand the misses. The method was not chosen to reach it.
    Script: `scripts/fibsem_model_closeness.py`.
- **Cryo-ET works moderately.** The simple unweighted mean of the same features beats our learned score. We report it
  as it came out, rather than switch after seeing the GT.
- **Placenta is not solved.** Two GT volumes cannot separate any method, and no feature reacts when whole objects are
  removed from a region.
- **Known blind spot:** on FIB-SEM, when the vacuum windows are merged into the background, every method rates the
  damaged label higher. Nothing is left in the label to disagree with the image.

### A caveat about the data
We asked the organisers how the 3D predictions were made. Their answer: "the variations are reduced in quality from
the ground truth. Each variation is different, using a mixture of synthetic modifications or retrained deep learning
models. The volumes without ground truth were made in the same way." In the volumes with GT, they look like the GT
with one kind of damage added: every cryo-ET GT tomogram has 4 predictions that are strict subsets of the GT, 2 strict
supersets and 2 speckled ones, and placenta predictions carry punched-out squares, discs or noise blobs. So they are
not the outputs of a few independently trained models, as a lab would have. The four FIB-SEM labels
also differ only by thin lines along class boundaries and small crack blobs. This biases the results in two ways:
- **We made our training copies the same way** (holes, added blobs, speckle, shifts), so our learned scores are tuned
  to this kind of error. They may do worse on predictions from truly different models, which make different and more
  plausible mistakes.
- **The differences between good predictions are small and partly noise.** The four best cryo-ET predictions of a
  tomogram are within 0.02-0.05 Dice of each other, so for any method their order is close to a coin toss. The test
  sets (5 and 2 GT volumes) are too small to separate methods that differ by about 0.1 in rank correlation.

For the same reason, methods that compare predictions with each other would look very strong here: voting rebuilds the
GT to Dice 0.95-0.99. The organisers called this "at odds with the purpose of the challenge", since the real use case is
"a few predictions (of various quality) and then a metric of some kind that chooses the best of these". We did not
use it. Our full exchange with them is summarised in [docs/ORGANISER_ANSWERS.md](docs/ORGANISER_ANSWERS.md).

## What the code produces
`scripts/deliverables.py` writes the four expected outputs. It computes every method side by side, with the default
listed first:

| folder | content |
|---|---|
| `1_assessment/` | a quality score for every prediction (`<dataset>_scores.csv`) |
| `2_ranking/<method>/` | the predictions of each tomogram or ROI, best first; for FIB-SEM, the four slots of each image ranked, and the pick |
| `3_quality/` | every quality feature of every prediction; error maps of the top-ranked prediction (`maps/`, float32 TIFF, 0 = no check flags the voxel); the list of flagged regions |
| `4_review/` | which images or volumes an expert should look at first and why (`volumes_<dataset>.csv`), then which regions inside them (`review_<dataset>.csv`) |

**Our outputs** for the 236 images and volumes are in [submission/](submission/) (all the CSVs; start with its README).
The error maps are TIFF files, too large for git, and are in `submission-final.tar.gz` of the release
https://github.com/CalamandMaxence/Hackathon_for_Microscopy_3/releases/tag/submission-2026-12-17.

The review order has two levels:
1. **Images or volumes.** First those where even the best prediction scores low. Then those where the two best
   predictions are nearly tied, or where two of our methods disagree on the best one. These checks compare scores,
   never labels.
2. **Regions inside each one.** The regions flagged by the error maps, ordered by kind of check and size.

The default methods are cryo-ET `combiner_v2`, placenta `equal_rank_v2` and FIB-SEM `combiner`.
[notes/max_poc.md](notes/max_poc.md) explains how they were chosen.

## Run it
Requirements: Python 3.11 or later, and [uv](https://docs.astral.sh/uv/). The data needs about 14 GB of disk.

```bash
git clone https://github.com/CalamandMaxence/Hackathon_for_Microscopy_3.git && cd Hackathon_for_Microscopy_3
uv sync                                         # exact environment from uv.lock
export DATA_DIR=$HOME/data                      # where the data goes (default: ./data)
uv run python scripts/download_data.py s1       # the three challenge datasets from Zenodo
uv run python scripts/deliverables.py --jobs 12 --out my_results
```
The full run takes about 20 minutes on 12 cores; the 3D error maps take most of it.
- Add `--dataset fibsem` (or `cryoet`, `placenta`) to run one dataset.
- Add `--limit 3` for a quick check.
- The frozen scoring models are in `models/` (1.3 MB), so nothing needs training.

**On new data, such as the held-back FIB-SEM test set.** Put the data in a folder of its own, in the same layout as the
released data, and point `DATA_DIR` at it. `deliverables.py` never reads `key.csv`, so the test set doesn't need one.
```bash
# <TEST>/s1_fibsem/data.csv, labels.csv and the files they point to (data/hackathon/...)
DATA_DIR=<TEST> uv run python scripts/deliverables.py --dataset fibsem --out test_results
# picks: test_results/2_ranking/combiner/fibsem_picks.csv
```
New cryo-ET or placenta volumes work the same way, in `<TEST>/s1_cryoet/{image,segmentations}/` or
`<TEST>/s1_placenta/{image,segmentations}/`. FIB-SEM takes about 5 s per image per core.

To check the methods against the key and the GT yourself, use `scripts/fibsem_key_check.py`, `scripts/evaluate.py` and
`scripts/fibsem_model_closeness.py`. To run the tests, use `uv run --with pytest pytest`.

## Limitations and next steps
- **FIB-SEM.** Our features tell good labels from poor ones, but not a careful human label from the best model's. A
  few proofread examples would help a lot: a classifier trained on the key reaches 82%. That number is not comparable
  with ours, because the classifier sees the answers. The obvious next step is a small labelled set, gathered through
  the review list.
- **Blind spots.** Two kinds of error go unseen: a class that the image shows but the label leaves out (FIB-SEM vacuum),
  and objects removed from a region (placenta). Both need a feature that searches the image for what should be
  labelled.
- **Damage-trained scores only know the damage we invented.** Making the training copies from real model outputs
  (several architectures or checkpoints) would tie the scores less to the way this challenge degraded the GT.
- **Too little GT to choose between methods.** With 5 and 2 GT volumes, differences of 0.1 in rank correlation are
  within the noise. Trusting any ranking method needs more GT volumes, or predictions from independent models.
- **Other datasets.** The framework is generic: image-based checks, damaged copies, and a choice rule fixed before
  looking at the GT. Most checks are specific, though (vesicle membrane profile, lamella layer order). Edge alignment,
  fragments and holes transfer as they are. A new modality needs its own few checks of what a correct label looks like.
- **What the scores mean.** They rank the predictions of one image or volume. They are not an estimate of Dice, and
  scores from different volumes cannot be compared.

## Work before the official start
The hackathon started on Tuesday 2026-12-15 at 15:00 CET. Before that, we only prepared:
- we downloaded the data;
- we set up the repository: environment, path and TIFF-reading helpers, the download script, and the working rules
  for the team and for our coding agents;
- we looked at the data of several candidate challenges. Overview notebooks on 2026-12-14 are not in the repository;
  their findings are in `docs/SUBJECTS.md`. The first-look notebooks `notebooks/max/01-03` were committed before 15:00
  on 2026-12-15.

These describe the data: classes, sizes, how the predictions differ, and how often agreement between labels finds the
FIB-SEM proofread label. No quality check, model or result of this submission was written before the start. The git
history gives the exact times.

## Data and credits
- Data: the three challenge datasets prepared by Michele Darrow, Mark Basham and Angus Kirkland (Rosalind Franklin
  Institute), Zenodo records [24786597](https://zenodo.org/records/24786597) (FIB-SEM),
  [24830753](https://zenodo.org/records/24830753) (cryo-ET) and [24831145](https://zenodo.org/records/24831145)
  (placenta). The cryo-ET ground truth comes from Glyn et al. 2025, Cell Reports Methods; the placenta volumes from
  BioImage Archive S-BIAD4303. We did not use the extra ground truth of S-BIAD4303, nor the public FIB-SEM source
  record, as the organisers asked.
- Code: our own, on the open-source Python libraries listed in `pyproject.toml` (NumPy, SciPy, pandas,
  scikit-image, scikit-learn, tifffile and others). No pretrained models are used: the only fitted models are the
  small ones in `models/`, trained on our own damaged copies.

## Repository map
| path | content |
|---|---|
| `scripts/deliverables.py` | the one command that writes all outputs |
| `src/hack/features/` | the quality checks (`fibsem*.py`, `cryoet_*.py`, `placenta_image.py`, `structure.py`), the error maps, the review order |
| `src/hack/common/` | data loading, paths, the damage functions for the training copies, the combiner |
| `scripts/` | training copies (`make_copies.py`), model fitting and selection (`combine_scores.py`, `compare_variants.py`), damage tests, key and GT checks |
| `models/` | the frozen scoring models used for the submission |
| `notebooks/max/`, `notebooks/sam/` | exploration, each notebook with a plain-text `.py` twin, numbered in the order the work was done |
| `tasks/` | one file per task: goal, rule written before the run, results as they came out |
| `docs/` | the challenge, the organisers' answers, the plan; `docs/WORKFLOW.md` explains how two people worked in one repo |
| `notes/` | running notes and the proof-of-concept write-up (`notes/max_poc.md`) |
