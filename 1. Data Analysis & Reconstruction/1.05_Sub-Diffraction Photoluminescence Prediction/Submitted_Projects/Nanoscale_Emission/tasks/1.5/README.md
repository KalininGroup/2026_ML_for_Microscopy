# 1.5 · Predict nanoscale light emission

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L83-L96) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · high effort · Preliminary

Register organizer optical and AFM measurements and predict photoluminescence brightness on the AFM grid. Analyze the six measured optical decays as secondary evidence.

[Baseline](../../tasks/1.5/baseline) · [Solutions](../../tasks/1.5/solutions) · [Results](../../tasks/1.5/results) · [Data](../../tasks/1.5/data) · [Research](../../tasks/1.5/research) · [registration notes](../../shared/registration/BASELINE.md)

**Local evidence** · On one organizer field the pooled held-out brightness RMSE was 99.79 optical counts for fixed height, 76.38 for registered height alone and 70.85 for the channel-selected procedure. On 264 additional pixels outside the crop, height alone scored 78.1 counts versus 121.2 for a constant.

One exposed field. An independent reviewer reproduced all reported scores and products. Larger spatial blocks preserved the direction of the height-only gain with wider uncertainty. The six decays reproduced numerically, but two documented peak/valley label conventions give differences of 0.25 and 1.4 ns. The physical basis of the registration and fine structure below about 2 µm remain unresolved. The model freeze followed evaluation. The published Hillclimb inputs expose the held-out key, although the frozen solutions did not use it.

[Current restart brief](../../tasks/1.5/RESTART.md) · Pre-restart review [26](../../archive/swarm/karla-reports/reviews/26.md) · negative.

## Scoring

Use root mean squared error on measured optical pixels after spatial separation. Register on training regions only. There is no independent nanoscale truth or official scalar score.

## Data and access

Karla holds all 15 organizer files from UW Zenodo 24968106. Use the UW helpers and account for each input. RESTART.md identifies the 13 smaller files, the cached processed frequency traces and the raw HDF5.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-5) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.5 --details`. [Replay files and scope](reproduction/)

**Original run notes**

Follow review_run.sh and FINDINGS.md in the Karla pl-brightness-review-20261217T1640Z run. From all 15 organizer files, run stages 01–07 followed by 11, 10, 08 and 09. The fresh run matched 167 arrays, seven JSON reports, 12 deliverables and seven figures. run_all.sh alone omits required stages.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.5 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The independent review is complete. Retain the single-field exposure, label ambiguity, calibration and interval limitations with any use of the results.

## Delivery requirements

Private brightness and six-decay package verified end to end. The nine reviewer objections are linked in the evidence record.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
