# 1.19 · TileBac membrane image assessment

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L309-L336) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · unknown effort · Preliminary

Locate apparent gaps in bacterial inner and outer membranes and quantify their count, missing length, distribution and measurement reliability on TileBac cryo-EM images.

[Baseline](../../tasks/1.19/baseline) · [Data](../../tasks/1.19/data) · [Research](../../tasks/1.19/research) · [bio-seg notes](../../shared/bio-seg/BASELINE.md)

**Local evidence** · Both membranes were assessed on 342 annotated quadrants across 19 stitched fields. No reviewed site showed two distinguishable membrane ends. Biological gap counts, missing lengths and whole-membrane continuity remain undetermined.

The 52 baseline quadrants contained 188 inner and 209 outer weak-signal intervals spanning 9.78 and 10.46 µm. In 290 additional quadrants the corresponding counts were 1,659 and 1,533 over 89.26 and 87.23 µm. A 102.1 nm inner interval had unresolved ends. A 971.4 nm outer-mask closure followed a crop edge. All four historical mask-overlap values reproduced. Six outputs matched byte for byte in the fourth-field replay. A narrower search radius generalized poorly there, so the six-pixel baseline was retained. The historical single-fetch, model-loading and compute limits were internal.

[Current restart brief](../../tasks/1.19/RESTART.md) · Pre-restart review [09](../../archive/swarm/karla-reports/reviews/09.md) · blocked or inconclusive.

## Scoring

Report gap locations, counts, lengths and continuity, with per-image overlays. Region IoU measures mask overlap. No verified independent break annotations or official break scorer were found. Treat ambiguous sites explicitly.

## Data and access

All 16,743 release paths passed checksum verification on Karla, including 44 model checkpoints. Six checkpoints were run. The 52 benchmark quadrants cover three fields and the additional 290 cover 16 other fields. Training and validation quadrants in the survey provide descriptive evidence. Flagella were outside the approved scope.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-19) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.19 --details`. [Replay files and scope](reproduction/)

**Original run notes**

On Karla use REPLAY.md in tilebac-membranes. REPORT.md gives counts, traced lengths, exclusions and uncertainties. review/independent/report.md documents the fourth-field replay. Run artifacts and scan-derived overlays remain private on Karla.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.19 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Retain the private weak-signal survey and crop-edge review. Biological gap measurements remain unresolved.

## Delivery requirements

Private analysis complete with inner and outer signal measurements, spatial summaries, review overlays and replay. No biological gap count or missing-length estimate is supported.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
