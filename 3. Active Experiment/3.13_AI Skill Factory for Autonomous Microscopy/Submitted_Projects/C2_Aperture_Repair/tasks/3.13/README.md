# 3.13 · Reusable microscopy skills

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L795-L808) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P0 · medium effort · Replayed gain

Build a factory that produces five standalone Python skills for a simulated TEM.

[Solutions](../../tasks/3.13/solutions) · [Results](../../tasks/3.13/results) · [Research](../../tasks/3.13/research) · [Frane](../../tasks/3.13/solutions/frane) · [Lovro](../../tasks/3.13/solutions/lovro) · [mlm3-agents notes](../../shared/mlm3-agents/BASELINE.md)

**Local evidence** · Frane 0.934 on seeds 201–210 (48/50), 0.905 on 1–3. Earlier speed gain independently replayed.

All five logged skills reproduce 48/50 and 0.934219. On the same images, a post hoc raster threshold of 0.3 instead of 0.2 gives 49/50 and 0.953124 at the recorded times. Seed 201 clears the count tolerance by only 0.58 percentage points. Particle seed 203 still fails. Calibration reset and starting coordinates require a new twin replay. An independent speed comparison covered only the earlier autofocus method. One lost pass erased its time advantage. Earlier comparisons are retained in research/history-1217.json.

Last review [01](../../archive/swarm/karla-reports/reviews/01.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

The harness divides each skill’s pass rate by 1 + mean seconds / 300 and averages all five. Missing skills score zero. Runtime skills cannot use an LLM or hidden truth.

## Data and access

MLM3 TEM twin and the five factory313 skills. Development used seeds 101–104. Both evaluation logs are tracked.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-13) · [Submission checklist](../../SUBMISSION.md)

Run python3 research/replay_1217.py inside this task for the saved comparison against MLM3_Challenges 22869598. The script does not start the twin.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.13 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Freeze the two raster thresholds and replay all five skills on new specimens with the current calibration reset.
2. Investigate missed particles on seed 203 without selecting on the new specimens.
3. Report measured runtime and count errors for each skill.

## Delivery requirements

Bundle five runtime files, the generating loop, prompts, logs and manual label changes. Document contributions from P2 and Lovro.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
