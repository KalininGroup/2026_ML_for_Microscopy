# 2.6 · Learn symmetry-aware image features

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L522-L535) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P1 · medium effort · Preliminary

Learn compact features that distinguish Ising simulation regimes while remaining stable under rotation and translation.

[Baseline](../../tasks/2.6/baseline) · [Solutions](../../tasks/2.6/solutions) · [Research](../../tasks/2.6/research) · [physics-a notes](../../shared/physics-a/BASELINE.md)

**Local evidence** · On fresh seeds, temperature transfer under changed diagonal interactions produced 17 errors in 64 cases for the learned method versus 40 for the fixed baseline. The baseline had fewer errors on the nearest-neighbor fine grid (70 versus 85 of 136) and more correct joint temperature and interaction-sign predictions (79 versus 66 of 96).

On four fresh switching movies, event balanced accuracy increased from 0.711 to 0.773, channel alignment from 0.739 to 0.759, and mean defect-map R² from 0.115 to 0.561. Wall-motion recall fell from 0.812 to 0.674. Historical evidence: Historical work used a team 32 × 32 generator. On synthetic group C the learned linear rule made 466 errors versus 549 for radial and 368 for an older learned rule. Negative-interaction transfer and middle temperatures remained difficult. A later Slavica run used 24 starts and 80 minutes. None establishes performance on the organizer’s extension.

[Current restart brief](../../tasks/2.6/RESTART.md) · Pre-restart review [18](../../archive/swarm/karla-reports/reviews/18.md) · negative.

## Scoring

Check classification errors, prediction changes under symmetries and runtime. Compare ordinary cross-validation with transfer to a changed next-neighbor interaction.

## Data and access

Both organizer notebooks were recovered, including the spatiotemporal extension. The signed-diagonal interaction simulations used a local extension to the organizer generator. All reported evaluations were private replays.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-6) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 2.6 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the Karla physical-regime-descriptors project, follow run/README.md. The final report is run/REPORT.md and the matched-image review is run/results/FIRST_REVIEW.md. Independent implementations reproduced all 688 checked image decisions. Hillclimb returned identical scores on repeat runs.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.6 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The extractor, first review and frozen fresh-seed comparisons are ready for owner review.

## Delivery requirements

Deliver the image descriptor, per-regime comparisons and the separate status of the time extension.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
