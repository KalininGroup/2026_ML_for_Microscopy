# 3.16 · Locate the AFM tip

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L836-L848) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Deferred** · [Frane](../../team/FRANE.md) · P2 · high effort · Preliminary

Relocate an optically identified feature with minimal tip travel and sample contact.

[nanosurf notes](../../shared/nanosurf/BASELINE.md) · [Shared baseline](../../shared/nanosurf/t315_317_smoke.py)

**Local evidence** · Real repeated scans with simulated touches: 69 percent of places found within 30 nm, none of 81 confidently wrong.

The search used a median of 31 touches. A raster reached 54 percent. The touches were simulated from a later real scan with 0.10 nm noise. At 0.30 nm noise the method stays silent. Several of its own limits were missed.

No independent review in this snapshot.

## Scoring

Report localization error against distance traveled and contact count. Nanometer precision is a target requiring physical validation.

## Data and access

The test used 27 pairs of real silicon scans from Nanosurf at 12 places. Real touch records and paired optical images are still missing.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-3-16) · [Submission checklist](../../SUBMISSION.md)

Check the simulated bump and contact accounting in t315_317_smoke.py against the 100-trial summary in nanosurf/BASELINE.md.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 3.16 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Finish the second round with a better prior, then package the result.

## Delivery requirements

Document tip estimates and the physical accuracy versus contact and travel trade-off.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
