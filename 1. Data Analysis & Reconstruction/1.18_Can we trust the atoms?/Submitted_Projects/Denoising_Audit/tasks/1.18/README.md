# 1.18 · Check atomic measurements after denoising

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L293-L307) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · medium effort · Preliminary

Measure which atomic columns enhancement loses, adds or shifts in scanning transmission electron microscopy images, and flag unreliable measurements.

[Solutions](../../tasks/1.18/solutions) · [Research](../../tasks/1.18/research) · [dl4em notes](../../shared/dl4em/BASELINE.md)

**Local evidence** · At about 25% acceptance, raw/Gaussian agreement reduced failures from 82 to 2 on 4,596 new synthetic variants and from 12 to 11 on 24 accepted corrected Wei views. Full-coverage Gaussian F1 on Wei was 0.5828.

At 42 alerts on ten exposed images the combined ranking flagged five of 51 extras versus one for the frozen warning, caught 19 of 28 new misses versus all 28, and flagged 17 genuine columns versus nine. Each extra already had an unmatched raw counterpart. All four additional extras lay within a pixel of an edge and have uncertain reference status. On 94 corrected Wei views, the combined ranking flagged 165 more extras but only one more smoothing-introduced extra on net, and caught 17 fewer new misses. On the 10-image experimental replay, smoothing increased misses from 25 to 51 while reducing matched-position error from 0.4103 to 0.2609 pixels. Warnings captured all 28 new misses and one of 51 Gaussian extras. At half coverage Wei pooled failures fell from 17 to 14, with tied failure rates within all 25 strata. The independent reviewer reproduced coordinates and confidence on 34 preselected views. The earlier separate-export rule, closed real-data evaluation, fixed run allowances and tenfold recovery target were internal.

[Current restart brief](../../tasks/1.18/RESTART.md) · Pre-restart review [05](../../archive/swarm/karla-reports/reviews/05.md) · blocked or inconclusive.

## Scoring

Use the same finder on raw and enhanced images. The organizer scorer matches coordinates one-to-one within two pixels. Report missing and extra columns, matched position error, full coverage, and failure rate and reliable yield at 25%, 50%, 75% and 100% requested image coverage. Image success is F1 of at least 0.8. Group variants by scene and freeze on development data before experimental evaluation.

## Data and access

All eight Zenodo files passed published size and MD5 checks. The Wei HDF5 matched the organizer-audited SHA-256, with ten corrected importer exclusions and 94 retained views in 64 groups. The MDF catalogue size and checksum still differ.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-18) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.18 --details`. [Replay files and scope](reproduction/)

**Original run notes**

In the private Karla followup-297bee64-denoising-false-columns directory see README.md, REPORT.md, FIRST_REVIEW.md and results/per-acquisition-replay.csv. Fresh inference reproduced coordinates, ranks and counts on all 6,104 images. A separate recount verified the matched-workload comparison. Earlier image-confidence results are in trustworthy-atoms.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.18 /absolute/new/folder`. External inputs are separate.

## Next decision

1. The matched-workload comparison and first-review crops are ready for owner review. The frozen warning retained better sensitivity to columns lost during smoothing.

## Delivery requirements

Runnable private notebook, annotated crop, paired counts, selective scores, verified inventory and independent replay complete. No external submission recorded.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
