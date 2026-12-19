# 1.1 · Aspirin diffraction indexing

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L4-L14) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · high effort · Preliminary

Assign reflection indices consistently when two crystal axes differ by only 0.3%.

[Baseline](../../tasks/1.1/baseline) · [Data](../../tasks/1.1/data) · [Research](../../tasks/1.1/research) · [data-access-a notes](../../shared/data-access-a/BASELINE.md)

**Local evidence** · Karla indexed 507 of 664 real frames and merged 275 into 1,329 unique reflections. A blind solution recovered all 13 non-hydrogen atoms. Frozen models matched the reference at 0.10 to 0.13 Å RMS after comparing axis settings.

Two full raw-frame replays produced byte-identical tables and models. Completeness was 99.9% to 0.91 Å. The metric did not resolve the global a/c label. The exchanged export matches the reference setting after freeze. Absolute intensity uncertainties are underestimated, R1 was 0.37 and 232 indexed frames were excluded from merging. The earlier team calibration cutoff and synthetic targets describe historical work.

[Current restart brief](../../tasks/1.1/RESTART.md) · Pre-restart review [34](../../archive/swarm/karla-reports/reviews/34.md) · blocked or inconclusive.

## Scoring

The organizers attempt structure solution from submitted intensities. The local blind recovery and post-freeze reference comparison are complete. No organizer score has been returned.

## Data and access

Karla contains all 666 entries in the saved OneDrive inventory: 664 TIFFs, datainfo.txt and the reference CIF. Follow RESTART.md for provenance, geometry and the Slack cross-check.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-1) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.1 --details`. [Replay files and scope](reproduction/)

**Original run notes**

On Karla run ./replay.sh runs/NAME in the aspirin-recovery run directory. The frozen package includes both axis settings, per-frame status, merged intensities and the post-freeze reference comparison.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.1 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Fabijan can choose the export and disclosure of the post-freeze reference setting for any submission.

## Delivery requirements

Local recovery complete. Both global axis settings are packaged. The exchanged version matches P2₁/c after the reference comparison. No submission recorded.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
