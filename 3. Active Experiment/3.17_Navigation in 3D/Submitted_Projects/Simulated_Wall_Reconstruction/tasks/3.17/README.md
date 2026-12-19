# 3.17 · Navigate vertical AFM surfaces

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L850-L863) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Deferred** · [Frane](../../team/FRANE.md) · P2 · high effort · Preliminary

Visualize irregular sensor points and nominate the next measurement region in instrument coordinates.

[nanosurf notes](../../shared/nanosurf/BASELINE.md) · [Shared baseline](../../shared/nanosurf/t315_317_smoke.py)

**Local evidence** · One real wall scan: hidden patches filled with 1.22 nm error, against 1.44 nm for a spline.

The points show that the probe came from one side, so the other side of the block was never seen. The planner proposes the next scan there. It beat the spline by 15 percent, below its own limit of 20 percent.

No independent review in this snapshot.

## Scoring

The brief requires operator validation on real position-sensor data. No numeric acceptance threshold is specified.

## Data and access

One real point cloud with a steep wall and two top-view photos arrived by mail on 17 December. They are not in the repo. No operator has checked the plan.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-17) · [Submission checklist](../../SUBMISSION.md)

Compare the wall coordinates and chosen triangle in t315_317_smoke.py with the synthetic table in nanosurf/BASELINE.md.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.17 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Ask Nanosurf for permission to show the files, then package the viewer.

## Delivery requirements

Supply a 3D viewer, a proposed measurement region in instrument coordinates and evidence of operator validation.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
