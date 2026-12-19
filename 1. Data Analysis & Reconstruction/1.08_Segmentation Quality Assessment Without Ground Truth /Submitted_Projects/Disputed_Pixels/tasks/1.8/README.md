# 1.8 · Rank segmentation quality

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L139-L158) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P0 · medium effort · Replayed gain

Score and rank all candidate segmentations within each image or volume using information available at prediction time. Flag probable errors and prioritize expert review.

[Baseline](../../tasks/1.8/baseline) · [Solutions](../../tasks/1.8/solutions) · [Data](../../tasks/1.8/data) · [Research](../../tasks/1.8/research) · [bio-seg notes](../../shared/bio-seg/BASELINE.md)

**Local evidence** · Karla ranked 1,252 masks across 236 cases. On the reserved subset the learned ranker reduced mean Dice loss from 0.0958 to 0.0047 across two cryoET volumes, increased loss from 0 to 0.0493 on one placenta volume, and selected 42 of 44 proofread SEM masks versus 7 of 44 for the baseline.

On WL019 the revision moved mask 020 from tenth to first, raising Dice from 0.8867 to 0.9359. Inspection of WL019 informed the rule. WL011 remained at 0.8459 against a best available 0.9119. Relative to the frozen learned ranker, Dice fell by 0.0740 on CryoET024 and 0.0983 on CryoET030. All SEM choices were preserved (42/44 reserved and 159/169 public proofread masks first). Among unlabeled volumes the first choice changed on 22/42 cryoET and 5/18 placenta cases. The mini produced four-way rankings and an inspection viewer. A risk queue surfaced 23 mistaken choices in 34 reviews versus 17.30 expected at random on the same exposed 2D cases. Actual corrections and time savings remain unmeasured. Two-box and 34-case review settings, evaluation caps, synthetic targets and the later aggregate-only scope were historical run choices. See the input audit for hosts, evidence and organizer clarifications.

[Current restart brief](../../tasks/1.8/RESTART.md) · Pre-restart review [01](../../archive/swarm/karla-reports/reviews/01.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Evaluate proofread first-choice accuracy on the public SEM set. On 3D cases with a released reference, compare the predicted order with measured mask quality per volume. Report labeled coverage and keep organizer-held performance open. Supervised training on released labels is permitted for all three datasets.

## Data and access

Karla holds the extracted 169-image SEM dataset with four masks per image, index CSVs and public key. The organizers hold a further 169 SEM cases for judging. Both 3D archives are on Karla. Vesicle cryoET has 47 volumes, 376 predictions and five references. Placenta CT has 20 volumes, 200 predictions and two references. See the input audit for paths and verification.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-8) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.8 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the Karla followup-297bee64-volume-mask-ranking project, follow REPLAY.md. REPORT.md records all three datasets and FIRST_REVIEW.md explains the original inversion. Exported ranks for all 1,252 masks survived two order shuffles and 12 original Hillclimb checks reproduced.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.8 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The frozen and revised rankings and first-review images are ready for owner review. The case-specific placenta repair regressed on two labeled cryoET volumes.

## Delivery requirements

Provide per-case quality scores and complete rankings, potential error locations and expert-review priorities. Export 3D candidate filenames best first within each ROI in CSV with the single header file.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
