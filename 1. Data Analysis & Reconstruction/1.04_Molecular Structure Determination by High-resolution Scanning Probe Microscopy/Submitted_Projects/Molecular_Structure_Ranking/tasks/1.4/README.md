# 1.4 · Molecular structure from AFM

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L60-L81) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**In progress** · [Frane](../../team/FRANE.md) · P2 · high effort · Baseline

Infer atoms, bonds and out-of-plane side groups from probe images with confidence estimates.

[Baseline](../../tasks/1.4/baseline) · [Results](../../tasks/1.4/results) · [Data](../../tasks/1.4/data) · [Research](../../tasks/1.4/research) · [data-access-a notes](../../shared/data-access-a/BASELINE.md)

**Local evidence** · Nearest slice identified the right stack for 56/57 queries vs 50/57. Molecular accuracy unknown.

The seven stacks share specimens between templates and queries. The raw-channel combination lost four hits against AFM alone. Captions and region polygons cannot uniquely assign a molecular graph to each region.

Last review [31](../../archive/swarm/karla-reports/reviews/31.md) · blocked or inconclusive.

## Scoring

The brief requires molecular identity and connectivity. Local stack retrieval measures whether a slice matches the right image stack. No independent molecular scorer is available.

## Data and access

The organizers shared raw scans with height, current and frequency channels. Four compounds come with a known structure, the meteorite samples have none. The data was downloaded on 17 December and stays outside the repo.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-4) · [Submission checklist](../../SUBMISSION.md)

With the experimental archive restored under data-access-a/d14/unz, run python3 structure14.py from data-access-a. Compare alternating-slice retrieval with the 50/57 reference in review 31.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.4 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Develop on PTCDA and TOAT, where the structure is known.
2. Freeze the method, then test it once on the two sealed compounds.
3. Give ranked candidates for the meteorite molecules with an honest option to abstain.

## Delivery requirements

Provide the structure workflow, candidate atom and bond assignments, side groups and uncertainty. Retrieval alone cannot establish molecular identity.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
