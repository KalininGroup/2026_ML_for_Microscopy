# 2.1 · Ferroelectric domain motion

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L447-L460) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P1 · medium effort · Negative

Explain when domain walls move or stop in time-resolved piezoresponse microscopy movies.

[Baseline](../../tasks/2.1/baseline) · [Solutions](../../tasks/2.1/solutions) · [Results](../../tasks/2.1/results) · [Research](../../tasks/2.1/research) · [physics-a notes](../../shared/physics-a/BASELINE.md)

**Local evidence** · Signed displacement measured on 125 of 197 adjacent pairs across all 200 native frames. Prediction error was 30.58 nm versus 31.98 nm for persistence and 32.91 nm for simple warp.

In DD, surviving matched boundaries retracted by a median 164 nm in one interval and advanced 52 nm in another, with height-reference residuals of 2 and 22 nm. CC and DD showed partly recurring mobility patterns in the same field (spatial rank correlation 0.38). Pinning, strain and PFM contrast remain unresolved. HH gained just 0.21 nm over persistence. All rendered movies had prior exposure.

[Current restart brief](../../tasks/2.1/RESTART.md) · Pre-restart review [23](../../archive/swarm/karla-reports/reviews/23.md) · negative.

## Scoring

Quantify wall motion and its relationship to domain geometry, field history and drift. Measure out-of-series prediction and report limits on mechanistic interpretation.

## Data and access

The organizer supplies PZT time series CC, DD and HH, a PFM analysis notebook, renderings and acquisition information. Zenodo lists three downloadable archives of approximately 62, 61 and 176 MB. All three ZIP directories contain native IBW files. Verify their measured channels and timestamps on intake. The task Slack contained a participant’s phase-field work.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-1) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 2.1 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the Karla ferroelectric-domain-motion project, follow native-run/README.md. A clean CPU rebuild reproduced the scientific tables and figures. The first review and spatial comparison are under native-run/outputs.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.1 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The native report and per-series tracks are ready for owner review.

## Delivery requirements

Deliver per-series wall trajectories, physical relationships, uncertainty and diagnostic overlays.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
