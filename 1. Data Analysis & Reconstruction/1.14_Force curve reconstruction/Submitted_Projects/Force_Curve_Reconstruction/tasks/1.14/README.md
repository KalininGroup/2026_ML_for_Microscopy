# 1.14 · Reconstruct sparse force curves

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L234-L246) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md)

**Done** · [Frane](../../team/FRANE.md) · P0 · medium effort · Replayed gain

Recover full force curves from fewer samples while preserving peak force and adhesion.

[Baseline](../../tasks/1.14/baseline) · [Solutions](../../tasks/1.14/solutions) · [Research](../../tasks/1.14/research) · [nanosurf notes](../../shared/nanosurf/BASELINE.md)

**Local evidence** · Verified at 38 points, median error 2.678% → 2.613%. With extra calibration, 0.64% preliminary.

On 10,000 curves, averaging linear and shape-preserving cubic interpolation also cut 15-point median error from 5.809% to 5.696%, but the worst 5% got worse. The calibrated comparison used the full backward scan. Some learned variants also change sampling positions. Its 15-point peak error rose from 0.15% to 0.64%. Median and upper-tail error improved at both sample counts in all six blocks. Peak error regressed at 15 samples. At 38 samples the worst adhesion error rose from 10.466% to 12.786%. Independent local replay (synthetic diagnostic). Median error was 1.258% against 1.251% for the local fit on the 38-point mask. The 15-point mask remains separate. Independent synthetic check. At 15 samples the local method beat minimax on median error, 95th percentile and rare peaks. Independent synthetic check. The selector reduced median reconstruction error from 2.76014% to 2.75795% against local fitting. The 95th percentile tied at 4.83911%, so the tail improvement requirement failed. Independent synthetic check. The tail selector switched one of 600 curves, increasing its error. The 95th percentile tied local reconstruction at 4.53908% and the median rose from 2.81568% to 2.81869%. Independent synthetic replay. Median error tied local reconstruction at 2.764816%. The overall 95th percentile improved, but the 95th percentile for 47 rare peaks rose from 19.77% to 20.00%. Synthetic replay. Three switches left the median and 95th percentile unchanged at 2.783884% and 4.818651%. Review 119 confirmed shoulder on 600 synthetic curves. Median error fell from 2.74% to 2.30% and the 95th percentile from 4.54% to 4.11%. Four rare peaks worsened. The risk rule accepted every correction. Earlier tail uncertainty remains.

Last review [04](../../archive/swarm/karla-reports/reviews/04.md) · local gain. Credit applies only to the replayed comparison.

## Scoring

Compute root mean squared error over all 150 samples divided by each curve’s range. Compare medians, 95th percentiles, extrema and bytes at 15 and 38 samples.

## Data and access

The nanosurf 2.0.7 package includes one 14.8 MB SBS-PS polymer map. The original multi-probe collection requires access.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-14) · [Submission checklist](../../SUBMISSION.md)

From nanosurf with the package installed, run `python3 t114_reconstruct.py` for linear and cubic, then `python3 p13_t114_pod.py --xseg` for the calibrated comparison. Review 04 gives the fixed-grid blend and full table.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.14 /absolute/new/folder`. External inputs are separate.

## Next tests after restart

1. Compare the learned basis and interpolation at identical sample positions.
2. Include the calibration scan and model bytes in the storage comparison.
3. Test peak, adhesion and tail errors on a separate permitted probe or material.

## Delivery requirements

Package reconstructed curves, the sampling rule, total data cost and measurement errors on matched inputs.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
