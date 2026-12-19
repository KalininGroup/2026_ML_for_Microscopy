# 1.24 · Track MoS₂ defects across voltages

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L401-L414) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P1 · high effort · Preliminary

Correct scan drift, track individual defects and extract current versus voltage relative to the surrounding film.

[Baseline](../../tasks/1.24/baseline) · [Solutions](../../tasks/1.24/solutions) · [Data](../../tasks/1.24/data) · [Research](../../tasks/1.24/research) · [data-access-b notes](../../shared/data-access-b/BASELINE.md)

**Local evidence** · All 328 organizer scans were recovered and decoded. Both repeats support 107 of 246 site–bias–sweep measurements. The independent pixel sampler reproduced all 214 released readings.

For sites A and B in the 85 nm field, both directions were supported at 21 and 16 biases respectively. Cross-sweep displacements agreed to a median 0.52 nm at 16 biases. Registration used visible sites because topography did not independently validate a field-wide transform. For site C the broad-feature fit supported 14 descending biases and the ascending sweep remained unresolved due to clipping and ambiguity.

[Current restart brief](../../tasks/1.24/RESTART.md) · Pre-restart review [29](../../archive/swarm/karla-reports/reviews/29.md) · blocked or inconclusive.

## Scoring

Compare absolute current disagreement between repeat scans on identical links. Track coverage and independently validate defect identity across voltages.

## Data and access

All four UC Merced sweeps, 328 native IBWs and 328 rendered references verified on Karla. The last 85 missing IBWs were recovered. Datasets 1 and 2 revisit the same two defects, and datasets 3 and 4 revisit a single defect.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-24) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.24 --details`. [Replay files and scope](reproduction/)

**Original run notes**

Use wave1/REPORT.md, results/per-sweep-iv.csv and provenance/replay.log in the Karla mos2-defect-tracking project. Frozen assignment achieved 0.090205 nA on the historical 45 paired readings, versus 0.091690 nA with automatic anchors.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.24 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The four-sweep package is ready for owner review. Preserve unsupported readings as gaps and flag exploratory fits on the small field.

## Delivery requirements

Private curves, drift and registration evidence, per-field uncertainty, all input checksums and a replay are available. Site C has no supported reverse-sweep curve.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
