# 3.15 · Faster WaveMode imaging

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L822-L834) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Deferred** · [Frane](../../team/FRANE.md) · P2 · high effort · Preliminary

Shorten WaveMode scans while preserving image quality on a polymer blend.

[nanosurf notes](../../shared/nanosurf/BASELINE.md) · [Shared baseline](../../shared/nanosurf/t315_317_smoke.py)

**Local evidence** · Seven real maps: forward and backward scans differ by 5.69 nm at high drive angle and 2.07 nm at low angle (p = 0.11).

This is an association in a few maps, not proof of a faster setting. The simulation missed its agreement limit, so no speed claim is made.

No independent review in this snapshot.

## Scoring

Compare acquisition time subject to agreed limits for trace versus retrace disagreement, noise and drift. Thresholds remain unspecified.

## Data and access

Nanosurf opened nine real polymer maps on 17 December. A matched series at different speeds is still missing.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-15) · [Submission checklist](../../SUBMISSION.md)

Inspect the four speed rows in nanosurf/BASELINE.md against the tracker in t315_317_smoke.py. The model uses arbitrary units.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.15 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Present the comparison with its limits and the one-minute experiment that would settle it.

## Delivery requirements

Supply settings or an optimizer supported by real scans showing the speed improvement within quality limits.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
