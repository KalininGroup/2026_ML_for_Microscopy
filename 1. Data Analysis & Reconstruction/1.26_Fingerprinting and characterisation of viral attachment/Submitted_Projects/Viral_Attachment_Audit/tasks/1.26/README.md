# 1.26 · Viral attachment

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L435-L443) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · low effort · Preliminary

Check the reported simulation scores and label agreement separately.

[Results](../../tasks/1.26/results) · [Archived comparison](../../archive/held/gyms-data/RESULTS-211-126.md)

**Local evidence** · All three published score changes retain their sign at printed precision. Two independent implementations passed Hillclimb verification on all three rows in both runs.

Subtracting the displayed scores gives +0.08374 on simulation labels, −0.00793 on transfer to software labels, and +0.10730 across blinded wells on software labels. The published transfer change of −0.00794 is compatible with rounding. Class denominators and independent replicate counts are unavailable, so sampling uncertainty remains unknown. Catalogue provenance used a cached revision after a live metadata timeout.

No independent review in this snapshot.

## Scoring

Descriptive only. No official scorer. Macro F1 averages the four class scores equally.

## Data and access

The organizer asks about differences in attachment behavior from tracking data. Zenodo lists SARS2_surface_dynamics_hackathon.zip, about 1.25 GB. The public descriptions disagree on cell-line naming and on the time basis of diffusivity. The task Slack discussion concerned team formation. The inventory establishes source availability, not biological validity.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-26) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.26 --details`. [Replay files and scope](results/score-check/)

**Original run notes**

On Karla, open reporting/REPORT.md in the aggregate-score-audit project for frozen inputs, rounding bounds, fixtures, checker output and replay commands. The earlier repository arithmetic check remains in results/score-check/.

## Next decision

1. The aggregate audit is ready for owner review. The organizer’s mechanistic question remains open.

## Delivery requirements

Deliver the published-score audit and its limitations. The organizer’s mechanistic question remains open.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
