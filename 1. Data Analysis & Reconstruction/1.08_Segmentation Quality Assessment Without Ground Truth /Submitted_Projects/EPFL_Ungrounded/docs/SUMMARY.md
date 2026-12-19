# Segmentation quality without ground truth

Hackathon for Microscopy 3, challenge 1.8. Team: Maxence and Samuel.
Code: https://github.com/CalamandMaxence/Hackathon_for_Microscopy_3 · Video:
https://drive.google.com/file/d/1OZrwa6FoEs9ZsYFYhE7u4fK8cS5mg6Of/view?usp=sharing

## The question
Given an image or a volume and a few segmentation predictions, which prediction is best, where is each one likely
wrong, and what should an expert check first? The three datasets: 47 cryo-ET tomograms of synaptic vesicles (8
predictions each, 5 with ground truth), 20 synchrotron CT volumes of placenta (10 predictions each, 2 with ground
truth), and 169 FIB-SEM images of lamella milling (4 labels each, one proofread by an expert).

## Our approach
**One rule: a score may read one image and one prediction, nothing else.** It never reads the other predictions, the
ground truth (GT) or the FIB-SEM key. A score built this way also works when a lab has a single prediction, and it
cannot simply reward the majority.

1. **Checks of what a correct label looks like in the image.**
   - Cryo-ET: the label sits on the dark membrane ring, the wall is complete and has the right thickness, and no strong
     ring in the image is left unlabelled.
   - Placenta: the tissue boundary follows an image edge.
   - FIB-SEM: 66 checks, including the order of the layers, cracks outside the lamella, the look of each class, and dark
     slits that no label calls a crack.
   - All datasets: fragments and holes.
2. **One score from many checks.** We damage copies of our own predictions on purpose (holes, blobs, grown or shrunk
   classes, misalignment, a label from another image), and change only the image in others (noise, blur, contrast),
   which must not lower the score. A small gradient-boosted model (depth 2, monotone in every check) learns to tell
   the originals from the damaged copies. A version without learning (the mean percentile of each check) runs
   alongside it.
3. **A choice made before looking at the answers.** Six candidate scores per dataset were compared on "exam" damages
   never used in training, under a rule written down in advance. Only then did we read the key and the GT, once, and
   we changed nothing after.
4. **Error maps and a review order.** Each check, done voxel by voxel, gives a map. The review list orders volumes
   first (low best score, near ties, methods that disagree), then the flagged regions inside each.

## Results
| dataset | measured against | our default | reference |
|---|---|---|---|
| FIB-SEM | picks the proofread label | 28% (20-38%) | chance 25% |
| FIB-SEM | picks the proofread label or `model_1` | 75% (65-84%) | chance 50% |
| cryo-ET | rank correlation with Dice, 5 volumes | 0.41; best found 2/5 | unweighted mean of the same checks: 0.67 |
| placenta | rank correlation with Dice, 2 volumes | -0.12 | no method separates them |
| all | scores above its damaged copy, unseen damages | 0.98 / 0.64 / 0.59 | chance 0.50 |

Intervals are 95% bootstrap over groups of repeat images of the same lamella.

- **FIB-SEM.** The score finds the good labels but cannot single out the expert's.
  - The four labels of an image differ on only about 0.5% of pixels.
  - `model_1` is the model closest to the proofread label (0.33% of pixels differ, against 0.44% and 0.87%).
  - Our pick is the proofread label or `model_1` three times out of four; the two weaker models get the other quarter.
  - In practice it selects the best-performing model, not the expert's correction. We computed this after the key
    check, to understand the misses.
- **Cryo-ET.** The learned score works moderately, and the simplest score (an equal-weight mean) did better. We kept
  our pre-registered choice and report both.
- **Placenta.** Not solved. Two GT volumes cannot tell any method apart.
- **Error maps.** In a test on damaged copies, the maps flag damaged voxels at least twice as often as undamaged ones,
  for every kind of damage, with one exception: strong speckle on placenta, which they detect but cannot localise.
  Changes to the image alone add flags to at most 0.2% of the voxels near the label.
- **Review order.** On FIB-SEM, the damaged spot is in the first 10% of the list in 68% of damaged copies (31% at
  random). On 3D volumes it gains less, because damage spreads over the whole volume.

## How the data shapes these results
The organisers told us the 3D predictions are "reduced in quality from the ground truth", by "a mixture of synthetic
modifications or retrained deep learning models", and that the volumes without GT were made the same way. In the
volumes with GT, each looks like the GT with one kind of damage added (cryo-ET: 4 subsets of the GT, 2 supersets, 2
speckled). Three consequences:
- Our training damages resemble the organisers' damages, so our scores may look better here than they would on
  independent models.
- The best predictions of a volume differ by 0.02-0.05 Dice: their order is close to noise for any method.
- Comparing predictions with each other would rebuild the GT almost perfectly (Dice 0.95-0.99). That is why the
  challenge forbids it, and why we never used it.

## Limitations and ways forward
- **Expert-level FIB-SEM picks need expert examples.** A classifier trained on the key reaches 82%, against our 28%
  without it. A few dozen proofread images, collected through our own review list, are the cheapest gain.
- **Blind spots.** Our checks see errors in what is labelled, not what is missing: FIB-SEM vacuum merged into the
  background, placenta objects removed from a region. A search of the image for structures the label omits would
  close this.
- **Realistic training errors.** Copies damaged by hand only teach the damage we invented. Outputs of several real
  models (different architectures, training stages) would make better training and test material.
- **More ground truth, or other datasets.** Five and two GT volumes cannot separate methods that differ by 0.1 in rank
  correlation. Some parts transfer to new modalities as they are: the framework (image checks, damaged copies, a rule
  fixed before the GT) and the generic checks (edge alignment, fragments, holes). The specific checks (membrane
  profile, layer order) must be rewritten for each new structure.
- **Scores are relative.** They rank the predictions of one volume and do not estimate Dice. Calibrating them across
  volumes would let a lab decide when no prediction is good enough.

## Reproducing
`uv sync`, download the data with `scripts/download_data.py s1`, then `scripts/deliverables.py` writes all four
outputs (scores, rankings, error maps with region lists, review order) in about 20 minutes on 12 cores. The frozen models ship in
the repository, so new images (for example the held-back FIB-SEM set) need only the same folder layout. The README
gives the details.
