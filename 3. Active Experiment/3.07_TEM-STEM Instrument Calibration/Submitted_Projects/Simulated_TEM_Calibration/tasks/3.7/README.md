# 3.7 · Calibrate a simulated TEM instrument

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L705-L716) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Lovro](../../team/LOVRO.md) · P2 · high effort · Baseline

Infer eleven instrument parameters from a focus series, diffraction and scanning transmission images.

[Baseline](../../tasks/3.7/baseline) · [Solutions](../../tasks/3.7/solutions) · [Results](../../tasks/3.7/results) · [Research](../../tasks/3.7/research) · [Lovro](../../tasks/3.7/solutions/lovro) · [temview notes](../../shared/temview/BASELINE.md)

**Local evidence** · Synthetic instruments only, starter 8.76 → 23.98 out of 100 on five cases.

A block-based fit beat the starter on synthetic data. A later midpoint refinement scored 28.60 against 28.61 on fresh synthetic cases. The mystery instrument has no accessible reference score.

Last review [21](../../archive/swarm/karla-reports/reviews/21.md) · blocked or inconclusive.

## Scoring

Each parameter earns 100 times the exponential of negative absolute error divided by tolerance. Average all eleven scores.

## Data and access

The TEM-view kit includes a 0.5 MB mystery dataset. The organizer holds the answer key. No independent experimental series is available for the real-data track.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-7) · [Submission checklist](../../SUBMISSION.md)

Review 21 lists synthetic cases and paired scores. The c1_local.py example documents the five self-generated instruments. A local score for the mystery instrument is unavailable.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.7 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Frane's agent builds a new fit on simulated instruments. It started on 17 December at 12:22.
2. Submit the estimated profile through the normal form. The organizers hold the answer key, so never claim a score for it.
3. Credit Lovro's earlier fit as the baseline.

## Delivery requirements

The estimated eleven-parameter profile needs organizer evaluation. The optional discrepancy track needs experimental evidence.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
