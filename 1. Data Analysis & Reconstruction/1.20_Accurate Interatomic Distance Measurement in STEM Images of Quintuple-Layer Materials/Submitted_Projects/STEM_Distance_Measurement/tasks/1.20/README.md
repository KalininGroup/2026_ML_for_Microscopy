# 1.20 · Measure interatomic distances in STEM

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L338-L351) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P0 · medium effort · Preliminary

Measure whether localization pulls outer selenium toward adjacent indium, then quantify consequences for all three layer-resolved distances.

[Baseline](../../tasks/1.20/baseline) · [Solutions](../../tasks/1.20/solutions) · [Data](../../tasks/1.20/data) · [Research](../../tasks/1.20/research) · [recon-a notes](../../shared/recon-a/BASELINE.md)

**Local evidence** · On 800 exposed organizer beta frames, mean outer-Se error toward In on clean and high-noise images was +9.151 and +5.114 pm for Atomap, +0.663 and +0.870 pm for refined Atomap, and −0.170 and +0.047 pm for equally refined U-Net. Both U-Net intervals included zero.

The reviewer reproduced all 800 frame scores, all 1,000 TIFF hashes and detector coordinates from images on 16 frames. Common-pair spacing errors on 121,358 of 122,455 eligible pairs were 5.3711, 1.3413 and 1.0047 pm respectively. No untouched beta cases. The older synthetic target, download restriction, lead-start and compute-minute limits were internal.

[Independent synthetic review](../../tasks/1.20/solutions/metrology/evidence/audit/summary.csv) · Separate from the archived review counts.

## Scoring

Match columns within 0.5 Å. Compare mean and standard deviation of errors in picometers against Atomap under identical scoring, including missed and extra columns.

## Data and access

The linked Drive lists one training archive. The mini and Karla have the 1,000 beta-phase TIFFs, coordinates, metadata and recipe. The proposal describes alpha-phase A and B evaluation images and separate training patches. Those evaluation images, their references and a dedicated shared distance scorer were not located. The GitHub starter is a SrTiO₃ U-Net example.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-20) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.20 --details`. [Replay files and scope](reproduction/)

**Original run notes**

Use RESULTS.md in the mini run se-bias-20261217T164050Z and REVIEW.md in its sibling independent review directory. Replay includes matches, three spacing classes, directed site errors and grouped intervals.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.20 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Keep organizer alpha A/B evaluation and its official scorer open until recovered.

## Delivery requirements

Directional bias, same-code spacing errors and independent replay are complete for the released beta training images. The separate alpha evaluation remains open.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
