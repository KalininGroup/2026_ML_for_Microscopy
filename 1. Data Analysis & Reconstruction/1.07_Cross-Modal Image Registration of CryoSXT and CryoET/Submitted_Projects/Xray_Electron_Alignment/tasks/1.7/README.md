# 1.7 · Align X-ray and electron volumes

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L118-L137) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P1 · high effort · Negative

Find corresponding regions in cryogenic X-ray and electron tomograms and align them in three dimensions.

[Baseline](../../tasks/1.7/baseline) · [Solutions](../../tasks/1.7/solutions) · [Data](../../tasks/1.7/data) · [Research](../../tasks/1.7/research) · [registration notes](../../shared/registration/BASELINE.md) · [Shared registration](../../shared/registration/scripts/rfi_match.py)

**Local evidence** · All 50 distinct electron volumes were attempted on Karla. Every placement remains unresolved. The 51 archive entries retain both Position 023 aliases, whose physical slab remains unknown.

Mean native-grid structural similarity was 0.05858 for proposals, 0.05818 for fixed centers on the same target and 0.05770 for wrong depth. The eligible slab beat an unrelated slab on both organizer metrics in 17 of 50 equal-budget comparisons. The 47 volumes held out before parameter freeze share the three slabs with development. Hillclimb reproduced their saved scores. Earlier headers-only rules, synthetic targets and time, download and start limits were team choices.

[Current restart brief](../../tasks/1.7/RESTART.md) · Pre-restart review [06](../../archive/swarm/karla-reports/reviews/06.md) · blocked or inconclusive.

## Scoring

The RFI starter applies a 3D transform, then compares projected central depth bands using structural similarity and absolute difference. Its example expects an affine matrix per higher-resolution volume. Report the quality and confidence of each placement. A correct slab label alone leaves its position and depth open.

## Data and access

All six organizer ZIPs from Zenodo 25072419, 25104872 and 25104929 are present on Karla. The public cache contains the three X-ray volumes, three X-ray mosaics and three electron search maps. All three of those ZIPs matched the publisher MD5 and passed a fresh ZIP integrity check. Slabs 10, 11 and 15 contain 10, 23 and 18 electron volume entries. Their current file sizes match the earlier verified transfer receipts. See data/karla-inventory.json for the six paths and checks. The old HTTP 403 concerned a download attempt and no longer describes data availability. Position 023 has identical SHA-256 in slabs 11 and 15. Preserve both archive entries and flag its physical slab assignment as unresolved.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-7) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.7 --details`. [Replay files and scope](reproduction/)

**Original run notes**

Follow REPLAY.md in the cross-modal-registration project on Karla. The final audit checked 251 proposal and control scores on both grids, all transforms and 50 registered views. Frozen score tables and the audit receipt are linked in the evidence record.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.7 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Retain the provisional transforms and their uncertainty. All volumes have final dispositions. The physical correspondence and the slab for Position 023 remain unresolved.

## Delivery requirements

The local evaluation is complete with all 51 entries, provisional matrices, control scores and registered views. Zero placements have sufficient support for a claimed correspondence.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
