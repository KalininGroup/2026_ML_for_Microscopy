# 3.19 · When to stop SEM imaging

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L881-L895) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P0 · medium effort · Preliminary

Estimate carbide area fraction and decide whether to accept, request a second view or abstain.

[Solutions](../../tasks/3.19/solutions) · [Research](../../tasks/3.19/research) · [Frane](../../tasks/3.19/solutions/frane) · [dl4em notes](../../shared/dl4em/BASELINE.md)

**Local evidence** · Frane’s rule accepted 10/12. Error 1.68 percentage points, zero wrong accepts, 3.91M cost per region.

Reweighting four predictors by consistency across zooms reduced saved single-view error from 2.397 to 2.168 percentage points at 0.419M cost, with 0 versus 1 wrong stop in 12. The worst error reached 4.933. Excluding AsCast Detail Nital reverses the mean gain. Treat this as a retrospective comparison on three exposed specimens. The high-dwell control scored 1.62 at 10.91M cost. The decision rule was selected after inspecting errors. Shared bias across predictors persists. Earlier comparisons are retained in research/history-1217.json.

Last review [02](../../archive/swarm/karla-reports/reviews/02.md) · blocked or inconclusive.

## Scoring

Measure absolute error on accepted regions within each specimen and average equally over specimens. Track coverage, wrong accepts above five percentage points and mean dwell cost over all regions. Compare with fixed acquisitions, random upgrades and the training mean.

## Data and access

The compact set has 48 views of 12 regions across three specimens, about 290 MiB. Frane’s stored predictions support a local policy replay. Karla’s staging check alone provides no score.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-19) · [Submission checklist](../../SUBMISSION.md)

Run python3 research/stability_1217.py inside this task for the single-view comparison. The archived sequential policy is a separate comparison with abstentions.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.19 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Freeze the single-view rule before any new specimen.
2. Test sensitivity to removal of an ensemble member and to shared bias.
3. Compare wrong stops at full coverage and matched acquisition cost.

## Delivery requirements

Add an executable notebook and per-region decision traces. Disclose rule selection, approximate masks and the limits of three specimens.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
