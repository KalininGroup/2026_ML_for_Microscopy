# 1.11 · Lung basement membrane segmentation

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L186-L203) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Reserved** · [Frane](../../team/FRANE.md) · P2 · high effort · Held

Segment basement membranes in lung micrographs and quantify thickness, gaps and continuity.

[Baseline](../../tasks/1.11/baseline) · [Solutions](../../tasks/1.11/solutions) · [Data](../../tasks/1.11/data) · [Frane](../../tasks/1.11/solutions/frane) · [bio-seg notes](../../shared/bio-seg/BASELINE.md) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

**Local evidence** · Frane’s ensemble averaged 0.6782 Dice on nine TEM masks. External SBF-SEM check fell to 0.0422.

The best single TEM model scored 0.6738. The six-model ensemble reached 0.8231 centerline Dice. The separate four-model test on another microscope failed, making those morphology estimates unreliable.

No independent review in this snapshot.

## Scoring

Frane reports Dice for mask overlap and clDice for centerline agreement across eight grouped folds. The independent microscope check uses a separate model and one mask.

## Data and access

The tracked outputs contain nine TEM mask evaluations and one external labelled SBF-SEM case. Frane owns the work and controls the run artifacts.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-11) · [Submission checklist](../../SUBMISSION.md)

Read the mean and per-image entries in ens_all.json and the external test in final_measurements.json. Leave training and data handling with Frane.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.11 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Reserved for Frane. Do not duplicate his runs or report the external morphology measurements as validated.

## Delivery requirements

Frane retains the masks and measurement handoff. Separate the TEM performance from the failed external check.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
