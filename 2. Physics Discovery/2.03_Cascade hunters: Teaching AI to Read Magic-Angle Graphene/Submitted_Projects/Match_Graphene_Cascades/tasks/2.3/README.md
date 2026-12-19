# 2.3 · Match graphene cascades

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L478-L492) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P0 · medium effort · Replayed gain

**Submitted by Fabijan for team anpit on 18 December 2026** · Cascade Hunters Task 2. We matched 240 simulated tunnelling spectra to graphene theory templates. To regenerate the submitted CSV, follow `reproduction/README.md` and run `bash run.sh test`.

[Baseline](../../tasks/2.3/baseline) · [Solutions](../../tasks/2.3/solutions) · [Data](../../tasks/2.3/data) · [Research](../../tasks/2.3/research) · [llm-ml notes](../../shared/llm-ml/BASELINE.md)

**Local evidence** · Replacement public development set, all 60 cases previously exposed. Exact parameter triples: full matcher 60/60, fixed matcher 56/60, nearest template 43/60. Full and fixed tied at 120/120 weighted near hits. Blind predictions cover 240 cases and remain unscored.

In Wong, Oh and Choi, theory followed parts of the outer cascade but overpredicted spectral weight near zero bias around charge neutrality. Paired measurements from Wong and Oh did not identify one common parameter triple. The off-grid solver improved Wong and Choi slightly and worsened Oh. It converged at 16 of 17 fillings and the failed filling was excluded. Historical evidence: The mini and Karla reproduced 120/120 weighted and 60/60 exact on the original public development set for both the fixed and tuned approaches. The three experimental residuals lay beyond the simulated development range. Frozen old IDs and 12 starts in 60 minutes were internal limits.

[Current restart brief](../../tasks/2.3/RESTART.md) · Pre-restart review [25](../../archive/swarm/karla-reports/reviews/25.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Weight easy, medium and hard near hits by 1, 2 and 3. The pinned scorer accepts angle error up to 0.021°, screening error up to 1.0001 and coupling-ratio error below 0.000001.

## Data and access

Cascade Hunters supplies 86 theoretical templates, QMC references, an open IPT simulator, 60 public development cases, 240 unlabelled pseudo-experiments and three published experimental comparisons. Wong and Oh refer to the same device. The host confirmed the prize task includes both pseudo-experiments and real data.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-3) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 2.3 --details`. [Replay files and scope](reproduction/)

**Original run notes**

The offline check above covers the 60 development cases. For the submitted file, run `bash run.sh test` from the prepared reproduction directory. It fits the full matcher, writes `results/blind-predictions.csv` and checks all seven columns against the submitted file’s SHA-256 digest.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 2.3 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Await the organizer score for the 240 submitted predictions. The separate real-data analysis has no blind score.

## Delivery requirements

Both submissions are confirmed. Fabijan submitted the 240 predictions to Cascade Hunters Task 2. Tally separately confirmed the global MIC3 project entry on 18 December 2026.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
