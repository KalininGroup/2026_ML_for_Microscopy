# 2.11 · Single-bond kinetics

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L581-L591) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · low effort · Preliminary

Check the reported exact-match comparisons across three example movies.

[Results](../../tasks/2.11/results) · [Archived comparison](../../archive/held/gyms-data/RESULTS-211-126.md)

**Local evidence** · Independent replay confirmed all four printed pooled changes. Row 03 gained 9.299 percentage points over the refitted rolling control (reported as 9.30), or 9.095 points with equal movie weights.

Row 03 beats the rolling control on each of the three movies. With movie weights of 90%, 5% and 5%, row 02 leads row 03 by 0.60325 percentage points. Two integer allocations of the 1,109,999 positions reproduce every printed exact-match rate and change. The original per-movie counts and sampling uncertainty remain unresolved.

No independent review in this snapshot.

## Scoring

Exact match is the fraction of labelled positions with the correct count. Pooled scores weight movies by labelled positions.

## Data and access

The organizer’s scientific task concerns single-bond kinetics from particle diffusion. Its Zenodo record lists Phage_tracking_kinetics_hackaton.zip (636,623,776 bytes), a separate archive from task 1.26. The numbered Slack channel added no files. The prepared reporting task uses release metadata and the printed table of three example movies.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-2-11) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 2.11 --details`. [Replay files and scope](results/score-check/)

**Original run notes**

In the Karla pooled-arithmetic-audit project, see reporting/REPORT.md, reporting/replay_check.py and reporting/reviewer/REVIEW.md. The Karla snapshot lacked the historical checker. The new checker used the preserved printed table. Hillclimb verified four of four rows twice. The reviewer passed three replay runs and both implementations passed seven arithmetic fixtures. The earlier repository checker remains linked below.

## Next decision

1. The private aggregate audit is ready for owner review. The organizer’s mechanistic question remains open.

## Delivery requirements

Deliver reproducible aggregate checks and unresolved evidence gaps. The mechanistic question remains open.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
