# Answers from the organisers, subject 1.8 (received 2026-12-16)

The organisers will also post these answers in the challenge Slack channel.

## What they said

**How the 3D predictions were made (cryo-ET and placenta).** Every prediction is a worse version of the ground truth.
Each one is different and comes from either synthetic damage or a retrained deep learning model. The volumes without
ground truth were made the same way. Combining the predictions to rebuild the ground truth "is at odds with the purpose of
the challenge". In real use, a lab has a few predictions of mixed quality and needs a measure that picks the best one,
for example to train another model or to proofread by hand.

**How the cryo-ET ground truth was made.** It is a deep learning output, not hand-drawn. Part of the data was segmented with
pseudo-labelling, a model was trained on that, and the model then segmented all tomograms. The output was filtered
by a sphericity threshold and a minimum size, to drop partly segmented vesicles. The open caps come from the missing wedge.
So the ground truth can miss vesicles, and some real vesicles were removed because they were not round or complete enough.
Reference: Glyn et al. 2025, "A generalizable and targeted molecular biopsy approach for in situ cryogenic electron
tomography of vitreous brain tissue", Cell Rep Methods.

**Voxel sizes.** Cryo-ET: 15.84 Å (1.584 nm) per voxel, binned 8 times from the original. Placenta: 0.81 µm, no binning.

**Placenta source.** Confirmed: BioImage Archive S-BIAD4303. Label 1 = villous tissue. Label 0 = intervillous space,
sample-preparation artefacts and non-tissue regions. **Do not use the extra ground truth from S-BIAD4303**: it is
held back for judging.

**How cryo-ET and placenta are judged.** The organisers hold back 90% of the ground truth for both. We submit a CSV that
ranks the segmentation variants **within each ROI** (best first), not one ranking across all ROIs. The CSV has a single
column header, `file`. The hackathon also asks for a short video, a Google Drive document describing the work, and a
link to the code.

## What they did not answer
- The measure used to judge a ranking (rank correlation with Dice, top-1, or something else).
- Whether error maps are judged at all, or in what format.
- How the hidden FIB-SEM test set is scored. We did not ask: our email only stated our understanding (the aim is to
  pick the proofread label), and they did not correct it. Whether the test set holds new exposures of lamellae we
  already have (T023) was never asked.
- The exact CSV layout: one file per ROI, or one file with the ROIs in blocks. A file with only a `file` column cannot
  say where one ROI ends unless the file names carry the ROI, which they do (for example `WL011_...`). Worth confirming.

## Submission form (read 2026-12-17)
Each submission needs a short video (about 2 minutes), a 1-2 page project summary, and a **publicly accessible** link
to the final code (a specific GitHub commit, a ZIP or a notebook) with a README. No pull request is needed: the
organisers archive the code on the hackathon GitHub and credit the team. The form does not ask for a script to run on
the hidden FIB-SEM set, or for a CSV layout. We ship both CSV layouts, and the README explains how to run the code on
new images in the same folder layout, without `key.csv`.

## What this changes for us
- **Ranking by agreement with the other predictions is weaker than it looks here.** Our agreement scores benefit from the
  damage being added to one shared ground truth. The organisers want a measure that would work on a few real models. We can
  still report agreement as a baseline, but the main method should score each prediction on its own, using the image
  (for example tissue texture in placenta, ring shape and membrane contrast in cryo-ET).
- **Voting to rebuild the ground truth is off the table** as a method, even though it reaches Dice 0.95-0.99.
- **Cryo-ET ground truth is incomplete on purpose.** A prediction that finds a real but unlabelled or non-spherical
  vesicle is penalised. Scoring with the image should not count this as an error, and the write-up should say so.
- **Physical units.** The cryo-ET rings, about 29 voxels wide, are about 46 nm across, which matches synaptic vesicles
  (about 40-50 nm). Vesicle size and wall-thickness priors can now be set in nm.
- **Deliverable.** A script in `scripts/` that writes the ranking CSV per ROI, plus the video and Google Drive document.
  Error maps are for the write-up and review strategy, not for scoring, unless the organisers say otherwise.
