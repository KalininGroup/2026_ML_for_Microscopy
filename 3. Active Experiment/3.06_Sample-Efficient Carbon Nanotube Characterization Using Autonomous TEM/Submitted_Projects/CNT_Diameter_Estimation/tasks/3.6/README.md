# 3.6 · Estimate nanotube diameter distributions

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L688-L703) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P0 · medium effort · Replayed gain

Estimate the distribution of nanotube diameters with as little imaging time as possible.

[Baseline](../../tasks/3.6/baseline) · [Research](../../tasks/3.6/research) · [sem-agents notes](../../shared/sem-agents/BASELINE.md)

**Local evidence** · Public evaluation, zero images. Mean diameter error fell from 0.867207 to 0.566006 nm over all 25 syntheses.

A global median multiplier of 0.8 with log spread 0.22 won a 12-point search using only the 33 aggregate training cases. Independent recalculation matched all 25 public errors. Fifteen improved and ten worsened, by up to 0.294 nm. A shared training frame reproduced 24 of 25 detector outcomes in a prior experiment. Treat any claimed benefit from imaging with caution. Earlier comparisons are retained in research/history-1217.json.

Last review [11](../../archive/swarm/karla-reports/reviews/11.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

The scorer averages Wasserstein distance, the mean gap between matched diameter quantiles, in nanometers. Lower is better. Report time and length separately as requested in the brief.

## Data and access

The local TEM kit lists 33 training and 25 public evaluation recipes, plus 28 sealed tests. The estimator may use only the first reactor-log line and permitted observations.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-6) · [Submission checklist](../../SUBMISSION.md)

Run python3 research/reactor_1217.py KIT NEW_DIRECTORY --check-training inside this task with the local tem_cnt_data kit. The untouched score.py evaluates both archives. Only the reactor header enters prediction.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.6 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Compare a specimen-specific image method against the same shared image at matched time.
2. Inspect the four losses by tube type and diameter before choosing a new estimator.
3. Predefine a time budget and check integrated distance and length errors on separate permitted cases.

## Delivery requirements

Provide an acquisition policy, diameter and length estimates, and time-dependent errors. The reviewed gain covers diameter priors only.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
